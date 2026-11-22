from __future__ import annotations

import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.clients.llm import LLMProvider
from app.repositories.vector_repository import VectorRepository
from app.schemas.chat import Citation
from app.schemas.documents import RetrievedChunk

_CITATION_RE = re.compile(r"\[(\d+)\]")


class RAGState(TypedDict, total=False):
    question: str
    search_query: str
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
    ) -> None:
        self.vectors = vectors
        self.llm = llm
        self.top_k = max(1, min(top_k, max_context_chunks))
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
        return {"search_query": str(state.get("question", "")).strip()}

    def _retrieve(self, state: RAGState) -> dict:
        question = state.get("search_query") or state.get("question") or ""
        return {"contexts": self.vectors.retrieve(question, self.top_k)}

    def _generate(self, state: RAGState) -> dict:
        contexts = state.get("contexts") or []
        question = state.get("question") or ""
        # Let the model answer greetings/identity/general capability questions
        # even when retrieval is empty. The prompt still forbids inventing blog
        # facts when there is no supporting context.
        return {"answer": self.llm.complete(question, contexts)}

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

    def run(self, question: str) -> RAGState:
        return self.graph.invoke({"question": question})