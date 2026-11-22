from __future__ import annotations

import uuid
from collections.abc import Iterator

from app.clients.llm import LLMProvider
from app.core.config import Settings
from app.graph.rag_graph import RAGGraph
from app.repositories.vector_repository import VectorRepository
from app.utils.sse import sse


class AgentService:
    def __init__(
        self,
        settings: Settings,
        vectors: VectorRepository,
        llm: LLMProvider,
    ) -> None:
        self.settings = settings
        self.vectors = vectors
        self.llm = llm
        self.graph = RAGGraph(
            vectors=vectors,
            llm=llm,
            top_k=settings.top_k,
            max_context_chunks=settings.max_context_chunks,
        )

    def ready(self) -> bool:
        return self.vectors.ready() and self.llm.ready()

    def stream_sse(self, question: str, request_id: str | None = None) -> Iterator[str]:
        request_id = request_id or str(uuid.uuid4())
        yield sse("meta", {"requestId": request_id, "model": self.llm.model})
        try:
            state = self.graph.run(question)
            answer = str(state.get("answer") or "").strip()
            for start in range(0, len(answer), 8):
                yield sse("token", {"text": answer[start:start + 8]})
            for citation in state.get("citations") or []:
                yield sse("citation", citation.model_dump(exclude_none=True))
            yield sse("done", {})
        except Exception:
            yield sse("error", {"message": "回答生成失败，请稍后重试。"})