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
    """Result of the rewrite/retrieve stages, safe for local CLI output.

    Never includes the question or chunk text; AgentService emits the
    structured log fields (SPEC F-21).
    """

    search_query: str
    contexts: list[RetrievedChunk]
    elapsed_ms: int
    top_k: int
    skipped: bool = False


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
    search_query: str
    history: list[HistoryTurn]
    skip_retrieval: bool
    contexts: list[RetrievedChunk]
    answer: str
    citations: list[Citation]


class RAGGraph:
    def __init__(
        self,
        vectors: VectorRepository,
        llm: LLMProvider,
        top_k: int = 6,
        max_context_chunks: int = 8,
        rewrite_enabled: bool = True,
    ) -> None:
        self.vectors = vectors
        self.llm = llm
        self.top_k = max(1, min(top_k, max_context_chunks))
        self.rewrite_enabled = rewrite_enabled
        self.graph = self._build()

    def _build(self):
        graph = StateGraph(RAGState)
        graph.add_node("rewrite", self._rewrite)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("generate", self._generate)
        graph.add_node("validate_citations", self._validate_citations)
        graph.add_node("guardrail", self._guardrail)
        graph.add_edge(START, "rewrite")
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", "validate_citations")
        graph.add_edge("validate_citations", "guardrail")
        graph.add_edge("guardrail", END)
        return graph.compile()

    def _rewrite(self, state: RAGState) -> dict:
        question = str(state.get("question", "")).strip()
        history = state.get("history") or []
        if is_history_question(question):
            return {"search_query": question, "skip_retrieval": True}
        if not history or not self.rewrite_enabled:
            return {"search_query": question}
        try:
            query = self.llm.rewrite(question, history)
        except Exception as exc:
            logger.info("query rewrite unavailable error=%s", type(exc).__name__)
            query = ""
        return {"search_query": str(query or "").strip() or question}

    def _retrieve(self, state: RAGState) -> dict:
        if state.get("skip_retrieval"):
            return {"contexts": []}
        question = state.get("search_query") or state.get("question") or ""
        return {"contexts": self.vectors.retrieve(question, self.top_k)}

    def _generate(self, state: RAGState) -> dict:
        contexts = state.get("contexts") or []
        question = state.get("question") or ""
        # Let the model answer greetings/identity/general capability questions
        # even when retrieval is empty. The prompt still forbids inventing blog
        # facts when there is no supporting context.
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

    def retrieve_with_trace(
        self,
        question: str,
        history: list[HistoryTurn] | None = None,
    ) -> RetrievalTrace:
        """Run rewrite/retrieve and return timing plus ranked contexts."""
        started = time.perf_counter()
        state: RAGState = {"question": question, "history": history or []}
        state.update(self._rewrite(state))
        skipped = bool(state.get("skip_retrieval"))
        contexts = [] if skipped else self._retrieve(state).get("contexts") or []
        return RetrievalTrace(
            search_query=str(state.get("search_query") or question),
            contexts=contexts,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            top_k=self.top_k,
            skipped=skipped,
        )

    def retrieve_contexts(self, question: str) -> list[RetrievedChunk]:
        """Run the rewrite/retrieve stages for the streaming path."""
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

        rewrite -> retrieve -> generate (stream) -> validate_citations ->
        guardrail. The SSE layer only wraps these events with meta/done/error.
        """
        history = history or []
        if history:
            # The rewrite/retrieval happens before the first content token.
            yield GraphEvent("status", {"stage": "thinking"})
        trace = self.retrieve_with_trace(question, history)
        self._log_retrieval(request_id, trace)
        contexts = trace.contexts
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