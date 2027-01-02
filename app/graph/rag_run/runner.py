from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from app.clients.agent_llm import AgentModel, FakeAgentModel
from app.clients.llm import LLMProvider
from app.core.metrics import metrics as agent_metrics
from app.graph.rag_run.catalog import PostCatalog
from app.graph.rag_run.citations import (
    _CitationMarkerFilter,
    _clean_markers,
    build_citation,
    context_citations,
    validate_citations,
)
from app.graph.rag_run.codec import chunk_from_payload
from app.graph.rag_run.fallback import FallbackAgentModel
from app.graph.rag_run.retrieval import RetrievalPolicy
from app.graph.rag_run.rules import (
    _ROUTER_SYSTEM_PROMPT,
    _normalize_domain,
    detect_domain,
)
from app.graph.rag_run.state import GraphEvent, RAGState, RetrievalTrace
from app.graph.rag_run.suggestions import normalize_suggestions
from app.graph.rag_run.tools import (
    _DECLINE_TOOL_NAME,
    _LIST_TOOL_NAME,
    _RETRIEVE_TOOL_NAME,
    _RETRIEVAL_TOOL_NAMES,
    build_decline_tool,
    build_list_tool,
    build_retriever_tool,
    collect_contexts,
)
from app.repositories.blog_repository import BlogRepository
from app.repositories.vector_repository import VectorRepository
from app.schemas.chat import Citation, HistoryTurn
from app.schemas.documents import RetrievedChunk

logger = logging.getLogger("app.graph.rag_graph")


class RAGGraph:
    def __init__(
        self,
        vectors: VectorRepository,
        llm: LLMProvider,
        top_k: int = 6,
        max_context_chunks: int = 8,
        rewrite_enabled: bool = True,
        retrieval_min_score: float | None = None,
        grader_enabled: bool = False,
        category_filter_enabled: bool = False,
        short_query_rewrite_enabled: bool = False,
        max_rewrite_retries: int = 1,
        agent_model: AgentModel | None = None,
        blog_repository: BlogRepository | None = None,
        blog_catalog_ttl_seconds: float = 300.0,
    ) -> None:
        self.vectors = vectors
        self.llm = llm
        self.blog_repository = blog_repository
        self.post_catalog = PostCatalog(
            blog_repository,
            ttl_seconds=blog_catalog_ttl_seconds,
        )
        self.top_k = max(1, min(top_k, max_context_chunks))
        self.rewrite_enabled = rewrite_enabled
        self.retrieval_min_score = retrieval_min_score
        self.grader_enabled = grader_enabled
        self.category_filter_enabled = category_filter_enabled
        self.short_query_rewrite_enabled = short_query_rewrite_enabled
        self.max_rewrite_retries = max(0, int(max_rewrite_retries))
        base_model: AgentModel = agent_model or FakeAgentModel(llm)
        self.agent_model: AgentModel = (
            base_model
            if isinstance(base_model, FallbackAgentModel)
            else FallbackAgentModel(base_model)
        )
        self.retrieval_policy = RetrievalPolicy(
            vectors,
            top_k=self.top_k,
            retrieval_min_score=self.retrieval_min_score,
            category_filter_enabled=self.category_filter_enabled,
            short_query_rewrite_enabled=self.short_query_rewrite_enabled,
        )
        self.retriever_tool = self._build_retriever_tool()
        self.list_tool = self._build_list_tool()
        self.decline_tool = self._build_decline_tool()
        self.tools: list[BaseTool] = [
            self.retriever_tool,
            self.list_tool,
            self.decline_tool,
        ]
        self._retrieve_node = ToolNode(self.tools, name="retrieve")
        self.prepare_graph = self._build_prepare_graph()
        self.graph = self._build_graph()

    def _build_retriever_tool(self) -> BaseTool:
        return build_retriever_tool(self.retrieval_policy)

    def _build_list_tool(self) -> BaseTool:
        return build_list_tool(self.post_catalog)

    def _build_decline_tool(self) -> BaseTool:
        return build_decline_tool()

    def _build_initial_messages(
        self,
        question: str,
        history: list[HistoryTurn],
    ) -> list[AnyMessage]:
        messages: list[AnyMessage] = [SystemMessage(content=_ROUTER_SYSTEM_PROMPT)]
        for turn in history:
            if turn.role == "assistant":
                messages.append(AIMessage(content=turn.content))
            else:
                messages.append(HumanMessage(content=turn.content))
        messages.append(HumanMessage(content=question))
        return messages

    def _initial_state(
        self,
        question: str,
        history: list[HistoryTurn] | None = None,
    ) -> RAGState:
        normalized_history = history if isinstance(history, list) else []
        return {
            "question": question,
            "original_query": question,
            "search_query": question,
            "history": normalized_history,
            "messages": self._build_initial_messages(question, normalized_history),
            "retry_count": 0,
            "router_fallback": False,
        }

    def _retrieve_message_with_query(
        self,
        ai: AIMessage,
        query: str,
    ) -> AIMessage:
        calls: list[dict] = []
        for raw in ai.tool_calls or []:
            call = dict(raw)
            if call.get("name") == _RETRIEVE_TOOL_NAME:
                args = dict(call.get("args") or {})
                args["query"] = query
                call["args"] = args
            calls.append(call)
        return AIMessage(
            content=ai.content,
            tool_calls=calls,
            id=ai.id,
            additional_kwargs=dict(ai.additional_kwargs or {}),
        )

    def _route(self, state: RAGState) -> dict:
        started = time.perf_counter()
        question = str(state.get("question", "")).strip()
        existing_retry = int(state.get("retry_count", 0))
        history = state.get("history") or []
        messages = list(state.get("messages") or [])
        if not messages:
            messages = self._build_initial_messages(question, history)

        direct_answer = ""
        ai = self.agent_model.decide(messages, self.tools)
        router_fallback = bool(state.get("router_fallback")) or bool(
            ai.additional_kwargs.get("router_fallback", False)
        )
        tool_calls = list(ai.tool_calls or [])
        retrieve_call = next(
            (call for call in tool_calls if call.get("name") == _RETRIEVE_TOOL_NAME),
            None,
        )
        list_call = next(
            (call for call in tool_calls if call.get("name") == _LIST_TOOL_NAME),
            None,
        )
        decline_call = next(
            (call for call in tool_calls if call.get("name") == _DECLINE_TOOL_NAME),
            None,
        )
        if retrieve_call:
            args = retrieve_call.get("args") or {}
            query = str(args.get("query") or question).strip() or question
            raw_domain = _normalize_domain(args.get("domain"))
            domain = raw_domain or detect_domain(question) or "unknown"
            prepared_query = self.retrieval_policy.prepare_query(query)
            if prepared_query != query:
                search_query = prepared_query
                ai = self._retrieve_message_with_query(ai, search_query)
            else:
                search_query = query
            route = "rag"
        elif list_call:
            route = "rag"
            domain = "unknown"
            search_query = question
        elif decline_call:
            route = "refuse"
            domain = "unknown"
            search_query = question
        else:
            route = "direct"
            domain = (
                _normalize_domain(ai.additional_kwargs.get("domain"))
                or "unknown"
            )
            search_query = question
            direct_answer = str(ai.content or "").strip()

        return {
            "original_query": question,
            "search_query": search_query,
            "route": route,
            "domain": domain,
            "router_fallback": router_fallback,
            "skip_retrieval": route != "rag",
            "contexts": [],
            "graded_contexts": [],
            "grader_verdict": "skipped",
            "no_answer": route == "refuse",
            "retry_count": existing_retry,
            "direct_answer": direct_answer,
            "route_ms": int(state.get("route_ms", 0))
            + int((time.perf_counter() - started) * 1000),
            "messages": [ai],
        }

    def _route_next(self, state: RAGState) -> str:
        if state.get("route") == "rag":
            messages = state.get("messages") or []
            if messages:
                last = messages[-1]
                if isinstance(last, AIMessage) and any(
                    call.get("name") in _RETRIEVAL_TOOL_NAMES
                    for call in (last.tool_calls or [])
                ):
                    return "retrieve"
        return "generate"

    def _retrieve(self, state: RAGState) -> dict:
        started = time.perf_counter()
        result = self._retrieve_node.invoke(state)
        elapsed = int((time.perf_counter() - started) * 1000)
        if isinstance(result, dict):
            updated = dict(result)
            updated["retrieve_ms"] = int(state.get("retrieve_ms", 0)) + elapsed
            return updated
        return result

    def _chunk_from_payload(self, payload: dict) -> RetrievedChunk:
        return chunk_from_payload(payload)

    def _collect_contexts(self, state: RAGState) -> dict:
        started = time.perf_counter()
        contexts = collect_contexts(state.get("messages") or [])
        elapsed = int((time.perf_counter() - started) * 1000)
        return {
            "contexts": contexts,
            "graded_contexts": contexts,
            "retrieve_ms": int(state.get("retrieve_ms", 0)) + elapsed,
        }

    def _grade(self, state: RAGState) -> dict:
        started = time.perf_counter()
        route = state.get("route") or "rag"
        contexts = list(state.get("contexts") or [])
        retry_count = int(state.get("retry_count", 0))

        def finish(update: dict) -> dict:
            update["grade_ms"] = int(state.get("grade_ms", 0)) + int(
                (time.perf_counter() - started) * 1000
            )
            return update

        if route != "rag":
            return finish({
                "contexts": contexts,
                "graded_contexts": contexts,
                "grader_verdict": "skipped",
                "no_answer": route == "refuse",
            })
        if not contexts:
            return finish({
                "contexts": [],
                "graded_contexts": [],
                "grader_verdict": "skipped",
                "no_answer": True,
                "retry_count": retry_count,
            })

        verdict = "skipped"
        if self.grader_enabled:
            grade_failed = False
            try:
                flags = self.agent_model.grade(
                    str(state.get("question") or ""), contexts
                )
            except Exception as exc:
                logger.info("retrieval grader unavailable error=%s", type(exc).__name__)
                flags = None
                grade_failed = True
            if not isinstance(flags, list) or len(flags) != len(contexts):
                # Grading failure must not drop already threshold-approved context.
                flags = [True] * len(contexts)
                grade_failed = True
            kept = [chunk for chunk, flag in zip(contexts, flags) if flag]
            if kept:
                contexts = kept
                verdict = "skipped" if grade_failed else "pass"
            else:
                contexts = []
                verdict = "fail"

        no_answer = not bool(contexts)
        if no_answer and verdict == "fail":
            retry_count += 1
        return finish({
            "contexts": contexts,
            "graded_contexts": contexts,
            "grader_verdict": verdict,
            "no_answer": no_answer,
            "retry_count": retry_count,
        })

    def _grade_next(self, state: RAGState) -> str:
        if (
            state.get("no_answer")
            and state.get("grader_verdict") == "fail"
            and state.get("route") == "rag"
            and state.get("history")
            and self.rewrite_enabled
            and int(state.get("retry_count", 0)) <= self.max_rewrite_retries
        ):
            return "rewrite"
        return "generate"

    def _rewrite_question(self, state: RAGState) -> dict:
        started = time.perf_counter()
        question = str(state.get("search_query") or state.get("question") or "").strip()
        history = state.get("history") or []
        if state.get("route") != "rag" or not self.rewrite_enabled or not history:
            return {"search_query": question}
        try:
            rewritten = self.agent_model.rewrite(question, history)
        except Exception as exc:
            logger.info("query rewrite unavailable error=%s", type(exc).__name__)
            rewritten = ""
        new_query = str(rewritten or "").strip() or question
        return {
            "search_query": new_query,
            "messages": [HumanMessage(content=new_query)],
            "rewrite_ms": int(state.get("rewrite_ms", 0))
            + int((time.perf_counter() - started) * 1000),
            "rewrite_count": int(state.get("rewrite_count", 0)) + 1,
        }

    def _no_answer_text(self) -> str:
        return "这个问题在已发布文章中没有足够的信息，暂时无法回答。"

    def _generate(self, state: RAGState) -> dict:
        route = state.get("route") or "rag"
        if route == "refuse" or state.get("no_answer"):
            return {"answer": self._no_answer_text(), "citations": []}
        if route == "direct" and state.get("direct_answer"):
            return {"answer": str(state.get("direct_answer") or ""), "citations": []}
        contexts = list(state.get("contexts") or [])
        question = state.get("question") or ""
        # Direct/greeting/history branches reach generation without contexts;
        # the system prompt allows normal chat and history-only answers.
        return {"answer": self.llm.complete(question, contexts, state.get("history"))}

    def _build_citation(self, context: RetrievedChunk) -> Citation:
        return build_citation(context)

    def _context_citations(self, contexts: list[RetrievedChunk]) -> list[Citation]:
        return context_citations(contexts)

    def _validate_citations(self, state: RAGState) -> dict:
        cited = validate_citations(
            str(state.get("answer") or ""),
            list(state.get("contexts") or []),
            route=str(state.get("route") or ""),
        )
        return {"citations": cited}

    def _guardrail(self, state: RAGState) -> dict:
        contexts = state.get("contexts") or []
        answer = _clean_markers(str(state.get("answer") or "").strip(), len(contexts))
        if not answer:
            answer = "这个问题暂时无法回答，请换一种问法。"
        return {"answer": answer, "citations": state.get("citations") or []}

    def _add_prepare_nodes(self, graph: StateGraph) -> None:
        graph.add_node("route", self._route)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("collect_contexts", self._collect_contexts)
        graph.add_node("grade", self._grade)
        graph.add_node("rewrite", self._rewrite_question)

    def _build_prepare_graph(self):
        graph = StateGraph(RAGState)
        self._add_prepare_nodes(graph)
        graph.add_edge(START, "route")
        graph.add_conditional_edges(
            "route",
            self._route_next,
            {"retrieve": "retrieve", "generate": END},
        )
        graph.add_edge("retrieve", "collect_contexts")
        graph.add_edge("collect_contexts", "grade")
        graph.add_conditional_edges(
            "grade",
            self._grade_next,
            {"rewrite": "rewrite", "generate": END},
        )
        graph.add_edge("rewrite", "route")
        return graph.compile()

    def _build_graph(self):
        graph = StateGraph(RAGState)
        self._add_prepare_nodes(graph)
        graph.add_node("generate", self._generate)
        graph.add_node("validate_citations", self._validate_citations)
        graph.add_node("guardrail", self._guardrail)
        graph.add_edge(START, "route")
        graph.add_conditional_edges(
            "route",
            self._route_next,
            {"retrieve": "retrieve", "generate": "generate"},
        )
        graph.add_edge("retrieve", "collect_contexts")
        graph.add_edge("collect_contexts", "grade")
        graph.add_conditional_edges(
            "grade",
            self._grade_next,
            {"rewrite": "rewrite", "generate": "generate"},
        )
        graph.add_edge("rewrite", "route")
        graph.add_edge("generate", "validate_citations")
        graph.add_edge("validate_citations", "guardrail")
        graph.add_edge("guardrail", END)
        return graph.compile()

    def _prepare(
        self,
        question: str,
        history: list[HistoryTurn] | None = None,
    ) -> tuple[RAGState, RetrievalTrace]:
        """Run the shared compiled preparation graph (route/retrieve/grade/rewrite)."""
        started = time.perf_counter()
        state = self.prepare_graph.invoke(self._initial_state(question, history))
        trace = RetrievalTrace(
            search_query=str(state.get("search_query") or question),
            contexts=list(state.get("contexts") or []),
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            top_k=self.top_k,
            skipped=state.get("route") != "rag",
            route=str(state.get("route") or "direct"),
            domain=state.get("domain"),
            no_answer=bool(state.get("no_answer")),
            grader_verdict=str(state.get("grader_verdict") or "skipped"),
            router_fallback=bool(state.get("router_fallback")),
            route_ms=int(state.get("route_ms", 0)),
            retrieve_ms=int(state.get("retrieve_ms", 0)),
            grade_ms=int(state.get("grade_ms", 0)),
            rewrite_ms=int(state.get("rewrite_ms", 0)),
            retry_count=int(state.get("retry_count", 0)),
            rewrite_count=int(state.get("rewrite_count", 0)),
        )
        return state, trace

    def retrieve_with_trace(
        self,
        question: str,
        history: list[HistoryTurn] | None = None,
    ) -> RetrievalTrace:
        """Run route/retrieve/grade preparation and return timing plus contexts."""
        _state, trace = self._prepare(question, history)
        return trace

    def retrieve_contexts(self, question: str) -> list[RetrievedChunk]:
        """Run the route/retrieve/grade stages for the streaming path."""
        return self.retrieve_with_trace(question).contexts

    def _log_retrieval(self, request_id: str | None, trace: RetrievalTrace) -> None:
        """Emit one structured line; never include question/citation/chunk text."""
        payload = {
            "requestId": request_id,
            "hits": len(trace.contexts),
            "elapsedMs": trace.elapsed_ms,
            "results": [
                {
                    "post_id": chunk.post_id,
                    "score": round(float(chunk.score), 6),
                    "section": chunk.section,
                    "anchor": chunk.anchor,
                    "node_id": chunk.node_id,
                }
                for chunk in trace.contexts
            ],
        }
        logger.info("retrieval %s", json.dumps(payload, ensure_ascii=False))

    def _log_route(self, request_id: str | None, trace: RetrievalTrace) -> None:
        """Route metadata is enum-only; never log the question or chunks."""
        logger.info(
            "route requestId=%s route=%s domain=%s skipped=%s no_answer=%s grader=%s fallback=%s",
            request_id,
            trace.route,
            trace.domain or "unknown",
            trace.skipped,
            trace.no_answer,
            trace.grader_verdict,
            trace.router_fallback,
        )

    def citations_for(
        self,
        answer: str,
        contexts: list[RetrievedChunk],
        route: str = "",
    ) -> list[Citation]:
        state: RAGState = {"answer": answer, "contexts": contexts, "route": route}
        state.update(self._validate_citations(state))
        return state.get("citations") or []

    def finalize_answer(self, answer: str, contexts: list[RetrievedChunk]) -> str:
        state: RAGState = {"answer": answer, "contexts": contexts}
        state.update(self._guardrail(state))
        return state.get("answer") or ""

    def _suggestions_for(self, question: str, answer: str) -> list[str]:
        try:
            return normalize_suggestions(self.agent_model.suggest(question, answer))
        except Exception as exc:
            logger.info("agent suggestions unavailable error=%s", type(exc).__name__)
            return []

    def stream_answer(
        self,
        question: str,
        history: list[HistoryTurn] | None = None,
        request_id: str | None = None,
    ) -> Iterator[GraphEvent]:
        """Run the full pipeline for the streaming entry.

        The compiled preparation graph handles route/retrieve/grade/rewrite;
        generation is streamed through the existing provider so SSE token,
        reasoning, usage and citation-marker contracts stay unchanged.
        """
        started = time.perf_counter()
        first_token_ms: int | None = None
        trace: RetrievalTrace | None = None
        usage = None
        citation_count = 0
        succeeded = False
        error_type: str | None = None

        def mark_first_token() -> None:
            nonlocal first_token_ms
            if first_token_ms is None:
                first_token_ms = int((time.perf_counter() - started) * 1000)

        try:
            history = history if isinstance(history, list) else []
            if history:
                # Route/rewrite/retrieval happens before the first content token.
                yield GraphEvent("status", {"stage": "thinking"})
            state, trace = self._prepare(question, history)
            self._log_retrieval(request_id, trace)
            self._log_route(request_id, trace)
            contexts = list(state.get("contexts") or [])
            route = str(state.get("route") or "direct")
            no_answer = route == "refuse" or bool(state.get("no_answer"))

            if no_answer:
                fixed = self._no_answer_text()
                for start in range(0, len(fixed), 8):
                    mark_first_token()
                    yield GraphEvent("token", {"text": fixed[start:start + 8]})
                suggestions = self._suggestions_for(question, fixed)
                if suggestions:
                    yield GraphEvent("suggestion", {"suggestions": suggestions})
                succeeded = True
                return

            if route == "direct" and state.get("direct_answer"):
                direct = _clean_markers(str(state.get("direct_answer") or "").strip(), 0)
                for start in range(0, len(direct), 8):
                    mark_first_token()
                    yield GraphEvent("token", {"text": direct[start:start + 8]})
                suggestions = self._suggestions_for(question, direct)
                if suggestions:
                    yield GraphEvent("suggestion", {"suggestions": suggestions})
                succeeded = True
                return

            marker_filter = _CitationMarkerFilter(len(contexts))

            answer_parts: list[str] = []
            thinking = False
            stream_failed = False

            try:
                for delta in self.llm.stream_complete(question, contexts, history):
                    if delta.kind == "reasoning":
                        if not thinking:
                            thinking = True
                            yield GraphEvent("status", {"stage": "thinking"})
                        continue
                    if delta.kind == "usage":
                        usage = delta.usage
                        continue
                    if not delta.text:
                        continue
                    if thinking:
                        thinking = False
                    cleaned = marker_filter.feed(delta.text)
                    if not cleaned:
                        continue
                    answer_parts.append(cleaned)
                    mark_first_token()
                    yield GraphEvent("token", {"text": cleaned})
            except Exception as exc:
                stream_failed = True
                agent_metrics.record_llm_error(type(exc).__name__)
                logger.info(
                    "llm stream unavailable requestId=%s error=%s; falling back",
                    request_id,
                    type(exc).__name__,
                )

            tail = marker_filter.flush()
            if tail:
                answer_parts.append(tail)
                mark_first_token()
                yield GraphEvent("token", {"text": tail})

            answer = "".join(answer_parts).strip()
            used_fallback = False
            if not answer:
                used_fallback = True
                answer = self.llm.complete(question, contexts, history)

            # Keep SPEC F-09 order: validate before guardrail. The guardrail only
            # replaces an empty answer, so non-empty answers keep their citations.
            citations = self.citations_for(answer, contexts, route=route)
            citation_count = len(citations)
            final_answer = self.finalize_answer(answer, contexts)

            if used_fallback and final_answer:
                for start in range(0, len(final_answer), 8):
                    mark_first_token()
                    yield GraphEvent("token", {"text": final_answer[start:start + 8]})

            for citation in citations:
                yield GraphEvent("citation", citation.model_dump(exclude_none=True))

            # Never fabricate usage: only forward what the provider actually sent,
            # and only when the answer did not come from the non-stream fallback.
            if usage is not None and not stream_failed and not used_fallback:
                yield GraphEvent("usage", usage.model_dump())

            suggestions = self._suggestions_for(question, final_answer)
            if suggestions:
                yield GraphEvent("suggestion", {"suggestions": suggestions})
            succeeded = True
        except Exception as exc:
            error_type = type(exc).__name__
            agent_metrics.record_request_error(error_type)
            raise
        finally:
            if not succeeded and error_type is None:
                agent_metrics.record_request_error("GeneratorExit")
            total_ms = int((time.perf_counter() - started) * 1000)
            if trace is not None:
                logger.info(
                    "timing requestId=%s routeMs=%s retrieveMs=%s gradeMs=%s "
                    "rewriteMs=%s firstTokenMs=%s totalMs=%s",
                    request_id,
                    trace.route_ms,
                    trace.retrieve_ms,
                    trace.grade_ms,
                    trace.rewrite_ms,
                    first_token_ms if first_token_ms is not None else "-",
                    total_ms,
                )
                prompt_tokens = (
                    usage.promptTokens if usage is not None else None
                )
                completion_tokens = (
                    usage.completionTokens if usage is not None else None
                )
                agent_metrics.record_stream(
                    route=trace.route,
                    duration_ms=total_ms,
                    first_token_ms=first_token_ms,
                    stage_ms={
                        "route": trace.route_ms,
                        "retrieve": trace.retrieve_ms,
                        "grade": trace.grade_ms,
                        "rewrite": trace.rewrite_ms,
                    },
                    hits=len(trace.contexts),
                    fallback=trace.router_fallback,
                    no_answer=trace.no_answer or trace.route == "refuse",
                    grader_verdict=trace.grader_verdict,
                    rewrites=trace.rewrite_count,
                    citations=citation_count,
                    success=succeeded,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
            else:
                agent_metrics.record_stream(
                    route="unknown",
                    duration_ms=total_ms,
                    first_token_ms=first_token_ms,
                    stage_ms={},
                    hits=0,
                    fallback=False,
                    no_answer=False,
                    grader_verdict="skipped",
                    rewrites=0,
                    citations=0,
                    success=False,
                )

    def run(self, question: str, history: list[HistoryTurn] | None = None) -> RAGState:
        return self.graph.invoke(self._initial_state(question, history))
