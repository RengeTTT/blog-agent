from __future__ import annotations

import logging
import re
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
        if not history or not self.rewrite_enabled:
            return {"search_query": question}
        try:
            query = self.llm.rewrite(question, history)
        except Exception as exc:
            logger.info("query rewrite unavailable error=%s", type(exc).__name__)
            query = ""
        return {"search_query": str(query or "").strip() or question}

    def _retrieve(self, state: RAGState) -> dict:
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
                    anchor=context.anchor,
                    snippet=context.text.strip()[:200],
                )
            )
        return {"citations": cited}

    def _guardrail(self, state: RAGState) -> dict:
        answer = str(state.get("answer") or "").strip()
        contexts = state.get("contexts") or []
        if not answer:
            answer = "这个问题暂时无法回答，请换一种问法。"
        return {"answer": answer, "citations": state.get("citations") or []}

    def retrieve_contexts(self, question: str) -> list[RetrievedChunk]:
        """Run the rewrite/retrieve stages for the streaming path."""
        state: RAGState = {"question": question}
        state.update(self._rewrite(state))
        state.update(self._retrieve(state))
        return state.get("contexts") or []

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
        state: RAGState = {"question": question, "history": history}
        if history:
            # The rewrite/retrieval happens before the first content token.
            yield GraphEvent("status", {"stage": "thinking"})
        state.update(self._rewrite(state))
        contexts = self._retrieve(state).get("contexts") or []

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
                answer_parts.append(delta.text)
                yield GraphEvent("token", {"text": delta.text})
        except Exception as exc:
            stream_failed = True
            logger.info(
                "llm stream unavailable requestId=%s error=%s; falling back",
                request_id,
                type(exc).__name__,
            )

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