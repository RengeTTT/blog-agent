from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.clients.llm import LLMProvider
from app.repositories.vector_repository import VectorRepository
from app.schemas.chat import Citation, HistoryTurn
from app.schemas.documents import RetrievedChunk

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[(\d+)\]")

# 只有明确指向对话历史的问题才跳过检索。时间词必须带“我/我们/你”的
# 主体，或使用“上一句/上一条/上一轮”这类只可能指对话轮次的说法；
# “之前文章里说的 X”属于博客事实，必须继续检索（SPEC F-22）。
_HISTORY_QUESTION_RE = re.compile(
    r"(?:"
    r"(?:我|我们|你)(?:刚才|刚刚|之前|前面|上文|上面|上一句|上一条|上一个问题|上一轮|前一句)"
    r"|(?:刚才|刚刚|之前|前面|上文)(?:我|我们|你)"
    r"|(?:上一句|上一条|上一个问题|上一轮|前一句)"
    r"|(?:刚才|刚刚)(?:说|问|讲|聊|提到|回答)"
    r")"
    r".{0,16}"
    r"(?:说|问|讲|聊|提到|回答|是什么|是啥|什么|哪)"
)

# 命中历史句式但同句提到文章/博客时，实际问的是文章内容，不能跳过检索。
_ARTICLE_CONTEXT_RE = re.compile(r"文章|博客|帖子|正文|文中|原文|网页")

_DOMAIN_KEYWORDS = {
    "mysql": (
        "mysql", "事务隔离", "acid", "innodb", "myisam", "mysqld", "sql",
    ),
    "redis": (
        "redis", "aof", "rdb", "zset", "redisson", "缓存穿透", "缓存雪崩",
        "缓存击穿", "分布式锁", "哨兵", "主从复制",
    ),
    "leetcode": (
        "leetcode", "力扣", "两数之和", "接雨水", "lru", "岛屿数量",
        "hot 100", "算法题",
    ),
}

_BLOG_KEYWORDS = ("博客", "文章", "笔记", "本篇", "正文", "原文", "站点", "作者", "这篇")
_GREETING_WORDS = {
    "hello", "helloworld", "hi", "hey", "你好", "您好", "谢谢", "thanks",
    "thankyou", "在吗", "早上好", "晚上好", "晚安", "你好吗", "👋", "🙂", "😊",
}
_GENERAL_RE = re.compile(
    r"(?:讲个笑话|讲笑话|你是谁|你能做什么|你会什么|帮我写|写一段|写一个|"
    r"解释一下|什么是|怎么理解|如何理解)"
)
_REFUSE_RE = re.compile(
    r"(?:天气|气温|新闻|股价|股票|汇率|比分|实时|现在几点|今天.{0,8}怎么样|"
    r"明天.{0,8}怎么样)"
)


def _clean_text(text: object) -> str:
    return str(text or "").strip()


def detect_domain(question: str) -> str | None:
    text = _clean_text(question).casefold()
    for domain, keywords in _DOMAIN_KEYWORDS.items():
        if any(keyword.casefold() in text for keyword in keywords):
            return domain
    return None


def _is_greeting(question: str) -> bool:
    text = _clean_text(question)
    compact = re.sub(r"[\s!！。,.，?？~～]+", "", text.casefold())
    if compact in _GREETING_WORDS:
        return True
    return bool(text) and all(not ch.isalnum() for ch in text)


def _is_short_query(question: str) -> bool:
    text = _clean_text(question)
    return 0 < len(text) <= 8


def rule_route(question: str) -> tuple[str, str | None]:
    """Cheap deterministic routing. Empty route means ambiguous."""
    text = _clean_text(question)
    if is_history_question(text):
        return "history", None
    domain = detect_domain(text)
    if domain:
        return "rag", domain
    if any(keyword in text for keyword in _BLOG_KEYWORDS):
        return "rag", None
    if _REFUSE_RE.search(text):
        return "refuse", None
    if _is_greeting(text):
        return "greeting", None
    if _GENERAL_RE.search(text):
        return "direct", None
    return "", None


def is_history_question(question: str) -> bool:
    match = _HISTORY_QUESTION_RE.search(str(question or ""))
    if not match:
        return False
    return not _ARTICLE_CONTEXT_RE.search(match.group(0))


def _snippet(text: str, limit: int = 300) -> str | None:
    compact = " ".join(str(text or "").split())
    return compact[:limit] or None


def _clean_markers(answer: str, max_index: int) -> str:
    """Drop citation markers that do not map to a retrieved context."""

    def replace(match: re.Match) -> str:
        index = int(match.group(1))
        return match.group(0) if 1 <= index <= max_index else ""

    return _CITATION_RE.sub(replace, answer)


class _CitationMarkerFilter:
    """Stream-safe filter that never emits an out-of-range [n] marker.

    Markers can be split across token deltas, so a trailing ``[`` or
    ``[123`` is held until the next delta or the final flush.
    """

    def __init__(self, max_index: int) -> None:
        self.max_index = max_index
        self._pending = ""

    def feed(self, text: str) -> str:
        self._pending += str(text or "")
        return self._drain(final=False)

    def flush(self) -> str:
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> str:
        out: list[str] = []
        buffer = self._pending
        while buffer:
            start = buffer.find("[")
            if start < 0:
                out.append(buffer)
                buffer = ""
                break
            if start:
                out.append(buffer[:start])
                buffer = buffer[start:]

            end = buffer.find("]")
            if end < 0:
                body = buffer[1:]
                if final or (body and not body.isdigit()):
                    out.append(buffer)
                    buffer = ""
                else:
                    break
                continue

            body = buffer[1:end]
            valid = (
                body.isdigit()
                and len(body) <= 4
                and 1 <= int(body) <= self.max_index
            )
            if valid:
                out.append(buffer[: end + 1])
            buffer = buffer[end + 1:]
        self._pending = buffer
        return "".join(out)


@dataclass(frozen=True)
class RetrievalTrace:
    """Result of the route/rewrite/retrieve/grade stages, safe for CLI output.

    Never includes the question or chunk text; AgentService emits the
    structured log fields (SPEC F-21).
    """

    search_query: str
    contexts: list[RetrievedChunk]
    elapsed_ms: int
    top_k: int
    skipped: bool = False
    route: str = "rag"
    domain: str | None = None
    no_answer: bool = False
    grader_verdict: str = "skipped"


@dataclass(frozen=True)
class GraphEvent:
    """One pipeline event for the SSE layer.

    The graph owns status/token/citation/usage; AgentService owns
    meta/done/error and the HTTP/SSE boundary.
    """

    kind: Literal["status", "token", "citation", "usage"]
    data: dict


class RAGState(TypedDict, total=False):
    question: str
    original_query: str
    search_query: str
    history: list[HistoryTurn]
    route: str
    domain: str
    skip_retrieval: bool
    contexts: list[RetrievedChunk]
    graded_contexts: list[RetrievedChunk]
    grader_verdict: str
    no_answer: bool
    retry_count: int
    answer: str
    citations: list[Citation]


_VALID_ROUTES = {"rag", "direct", "greeting", "history", "refuse", "clarify"}
_CANONICAL_DOMAINS = {"mysql", "redis", "leetcode"}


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
    ) -> None:
        self.vectors = vectors
        self.llm = llm
        self.top_k = max(1, min(top_k, max_context_chunks))
        self.rewrite_enabled = rewrite_enabled
        self.retrieval_min_score = retrieval_min_score
        self.grader_enabled = grader_enabled
        self.category_filter_enabled = category_filter_enabled
        self.short_query_rewrite_enabled = short_query_rewrite_enabled
        self.max_rewrite_retries = max(0, int(max_rewrite_retries))
        self.graph = self._build()

    def _build(self):
        graph = StateGraph(RAGState)
        graph.add_node("route", self._route)
        graph.add_node("rewrite", self._rewrite)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("grade", self._grade)
        graph.add_node("generate", self._generate)
        graph.add_node("validate_citations", self._validate_citations)
        graph.add_node("guardrail", self._guardrail)
        graph.add_edge(START, "route")
        graph.add_conditional_edges(
            "route",
            self._route_next,
            {"rewrite": "rewrite", "generate": "generate"},
        )
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges(
            "grade",
            self._grade_next,
            {"rewrite": "rewrite", "generate": "generate"},
        )
        graph.add_edge("generate", "validate_citations")
        graph.add_edge("validate_citations", "guardrail")
        graph.add_edge("guardrail", END)
        return graph.compile()

    def _route(self, state: RAGState) -> dict:
        question = str(state.get("question", "")).strip()
        route, domain = rule_route(question)
        if not route:
            llm_domain = ""
            try:
                classified = self.llm.classify(question)
                if isinstance(classified, (tuple, list)) and len(classified) == 2:
                    route = str(classified[0] or "").strip().lower()
                    llm_domain = str(classified[1] or "").strip().lower()
                else:
                    route = str(classified or "").strip().lower()
            except Exception as exc:
                logger.info("query classify unavailable error=%s", type(exc).__name__)
                route = "rag"
            if route not in _VALID_ROUTES:
                route = "rag"
            if llm_domain not in {"mysql", "redis", "leetcode", "other", "unknown"}:
                llm_domain = ""
            domain = domain or (llm_domain or None)
        resolved_domain = domain or detect_domain(question) or "unknown"
        return {
            "original_query": question,
            "search_query": question,
            "route": route,
            "domain": resolved_domain,
            "skip_retrieval": route != "rag",
            "contexts": [],
            "graded_contexts": [],
            "grader_verdict": "skipped",
            "no_answer": route == "refuse",
            "retry_count": 0,
        }

    def _route_next(self, state: RAGState) -> str:
        return "rewrite" if state.get("route") == "rag" else "generate"

    def _rewrite(self, state: RAGState) -> dict:
        question = str(state.get("question", "")).strip()
        if state.get("route") != "rag":
            return {"search_query": question}
        history = state.get("history") or []
        if is_history_question(question):
            return {"search_query": question, "skip_retrieval": True}
        if history and self.rewrite_enabled:
            try:
                query = self.llm.rewrite(question, history)
            except Exception as exc:
                logger.info("query rewrite unavailable error=%s", type(exc).__name__)
                query = ""
            return {"search_query": str(query or "").strip() or question}
        if self.short_query_rewrite_enabled and _is_short_query(question):
            return {
                "search_query": f"用户搜索关键词：{question}。请根据技术文档知识库回答。"
            }
        return {"search_query": question}

    def _category_for(self, state: RAGState) -> str | None:
        if not self.category_filter_enabled:
            return None
        domain = str(state.get("domain") or "")
        return domain if domain in _CANONICAL_DOMAINS else None

    def _retrieve(self, state: RAGState) -> dict:
        if state.get("route") != "rag" or state.get("skip_retrieval"):
            return {"contexts": []}
        query = state.get("search_query") or state.get("question") or ""
        category = self._category_for(state)
        if category:
            contexts = self.vectors.retrieve(query, self.top_k, category=category)
        else:
            contexts = self.vectors.retrieve(query, self.top_k)
        if self.retrieval_min_score is not None:
            contexts = [
                chunk
                for chunk in contexts
                if float(chunk.score) >= float(self.retrieval_min_score)
            ]
        return {"contexts": contexts}

    def _grade(self, state: RAGState) -> dict:
        route = state.get("route") or "rag"
        contexts = list(state.get("contexts") or [])
        retry_count = int(state.get("retry_count", 0))
        if route != "rag":
            return {
                "contexts": contexts,
                "graded_contexts": contexts,
                "grader_verdict": "skipped",
                "no_answer": route == "refuse",
            }
        if not contexts:
            return {
                "contexts": [],
                "graded_contexts": [],
                "grader_verdict": "skipped",
                "no_answer": True,
                "retry_count": retry_count,
            }

        verdict = "skipped"
        if self.grader_enabled:
            grade_failed = False
            try:
                flags = self.llm.grade(str(state.get("question") or ""), contexts)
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
        return {
            "contexts": contexts,
            "graded_contexts": contexts,
            "grader_verdict": verdict,
            "no_answer": no_answer,
            "retry_count": retry_count,
        }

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

    def _no_answer_text(self) -> str:
        return "这个问题在已发布文章中没有足够的信息，暂时无法回答。"

    def _generate(self, state: RAGState) -> dict:
        route = state.get("route") or "rag"
        if route == "refuse" or state.get("no_answer"):
            return {"answer": self._no_answer_text(), "citations": []}
        contexts = list(state.get("contexts") or [])
        question = state.get("question") or ""
        # Direct/greeting/history branches reach generation without contexts;
        # the system prompt allows normal chat and history-only answers.
        return {"answer": self.llm.complete(question, contexts, state.get("history"))}

    def _validate_citations(self, state: RAGState) -> dict:
        contexts = state.get("contexts") or []
        answer = state.get("answer") or ""
        cited: list[Citation] = []
        seen: set[str] = set()
        for raw in _CITATION_RE.findall(answer):
            index = int(raw) - 1
            if index < 0 or index >= len(contexts):
                continue
            context = contexts[index]
            if context.post_id in seen:
                continue
            seen.add(context.post_id)
            cited.append(
                Citation(
                    postId=context.post_id,
                    title=context.title,
                    url=context.url,
                    section=context.section or None,
                    anchor=context.anchor,
                    snippet=_snippet(context.text),
                )
            )
        return {"citations": cited}

    def _guardrail(self, state: RAGState) -> dict:
        contexts = state.get("contexts") or []
        answer = _clean_markers(str(state.get("answer") or "").strip(), len(contexts))
        if not answer:
            answer = "这个问题暂时无法回答，请换一种问法。"
        return {"answer": answer, "citations": state.get("citations") or []}

    def _prepare(
        self,
        question: str,
        history: list[HistoryTurn] | None = None,
    ) -> tuple[RAGState, RetrievalTrace]:
        """Shared route/rewrite/retrieve/grade preparation for both entries.

        `run()` executes the same node functions through the compiled graph.
        `stream_answer()` calls this helper and then streams generation, so
        route decisions, thresholds, category filters and grader retries cannot
        drift between the two paths.
        """
        started = time.perf_counter()
        state: RAGState = {
            "question": question,
            "history": history or [],
            "retry_count": 0,
        }
        state.update(self._route(state))
        if state.get("route") == "rag":
            state.update(self._rewrite(state))
            while True:
                state.update(self._retrieve(state))
                state.update(self._grade(state))
                if not state.get("no_answer"):
                    break
                if (
                    state.get("grader_verdict") == "fail"
                    and state.get("history")
                    and self.rewrite_enabled
                    and int(state.get("retry_count", 0)) <= self.max_rewrite_retries
                ):
                    state.update(self._rewrite(state))
                    continue
                break
        else:
            state.update(
                {
                    "contexts": [],
                    "graded_contexts": [],
                    "grader_verdict": "skipped",
                    "no_answer": state.get("route") == "refuse",
                }
            )
        trace = RetrievalTrace(
            search_query=str(state.get("search_query") or question),
            contexts=list(state.get("contexts") or []),
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            top_k=self.top_k,
            skipped=state.get("route") != "rag",
            route=str(state.get("route") or "rag"),
            domain=state.get("domain"),
            no_answer=bool(state.get("no_answer")),
            grader_verdict=str(state.get("grader_verdict") or "skipped"),
        )
        return state, trace

    def retrieve_with_trace(
        self,
        question: str,
        history: list[HistoryTurn] | None = None,
    ) -> RetrievalTrace:
        """Run route/rewrite/retrieve/grade and return timing plus contexts."""
        _state, trace = self._prepare(question, history)
        return trace

    def retrieve_contexts(self, question: str) -> list[RetrievedChunk]:
        """Run the route/rewrite/retrieve/grade stages for the streaming path."""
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
            "route requestId=%s route=%s domain=%s skipped=%s no_answer=%s grader=%s",
            request_id,
            trace.route,
            trace.domain or "unknown",
            trace.skipped,
            trace.no_answer,
            trace.grader_verdict,
        )

    def citations_for(self, answer: str, contexts: list[RetrievedChunk]) -> list[Citation]:
        state: RAGState = {"answer": answer, "contexts": contexts}
        state.update(self._validate_citations(state))
        return state.get("citations") or []

    def finalize_answer(self, answer: str, contexts: list[RetrievedChunk]) -> str:
        state: RAGState = {"answer": answer, "contexts": contexts}
        state.update(self._guardrail(state))
        return state.get("answer") or ""

    def stream_answer(
        self,
        question: str,
        history: list[HistoryTurn] | None = None,
        request_id: str | None = None,
    ) -> Iterator[GraphEvent]:
        """Run the full pipeline for the streaming entry.

        route -> rewrite -> retrieve -> grade -> generate (stream) ->
        validate_citations -> guardrail. The SSE layer only wraps these events
        with meta/done/error.
        """
        history = history or []
        if history:
            # Route/rewrite/retrieval happens before the first content token.
            yield GraphEvent("status", {"stage": "thinking"})
        state, trace = self._prepare(question, history)
        self._log_retrieval(request_id, trace)
        self._log_route(request_id, trace)
        contexts = list(state.get("contexts") or [])
        route = str(state.get("route") or "rag")
        no_answer = route == "refuse" or bool(state.get("no_answer"))

        if no_answer:
            fixed = self._no_answer_text()
            for start in range(0, len(fixed), 8):
                yield GraphEvent("token", {"text": fixed[start:start + 8]})
            return

        marker_filter = _CitationMarkerFilter(len(contexts))

        answer_parts: list[str] = []
        thinking = False
        stream_failed = False
        usage = None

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
                yield GraphEvent("token", {"text": cleaned})
        except Exception as exc:
            stream_failed = True
            logger.info(
                "llm stream unavailable requestId=%s error=%s; falling back",
                request_id,
                type(exc).__name__,
            )

        tail = marker_filter.flush()
        if tail:
            answer_parts.append(tail)
            yield GraphEvent("token", {"text": tail})

        answer = "".join(answer_parts).strip()
        used_fallback = False
        if not answer:
            used_fallback = True
            answer = self.llm.complete(question, contexts, history)

        # Keep SPEC F-09 order: validate before guardrail. The guardrail only
        # replaces an empty answer, so non-empty answers keep their citations.
        citations = self.citations_for(answer, contexts)
        final_answer = self.finalize_answer(answer, contexts)

        if used_fallback and final_answer:
            for start in range(0, len(final_answer), 8):
                yield GraphEvent("token", {"text": final_answer[start:start + 8]})

        for citation in citations:
            yield GraphEvent("citation", citation.model_dump(exclude_none=True))

        # Never fabricate usage: only forward what the provider actually sent,
        # and only when the answer did not come from the non-stream fallback.
        if usage is not None and not stream_failed and not used_fallback:
            yield GraphEvent("usage", usage.model_dump())

    def run(self, question: str, history: list[HistoryTurn] | None = None) -> RAGState:
        return self.graph.invoke({"question": question, "history": history or []})