from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator

from app.clients.llm import LLMProvider
from app.core.config import Settings
from app.graph.rag_graph import RAGGraph
from app.repositories.vector_repository import VectorRepository
from app.schemas.chat import HistoryTurn
from app.utils.sse import sse

logger = logging.getLogger(__name__)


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
            rewrite_enabled=settings.rewrite_enabled,
        )

    def ready(self) -> bool:
        return self.readiness_reason() is None

    def readiness_reason(self) -> str | None:
        """Stable /readyz reason; never expose connection details."""
        if not self.vectors.ready():
            return "redis_vector_unavailable"
        if not self.llm.ready():
            return "llm_unavailable"
        return None

    def stream_sse(
        self,
        question: str,
        request_id: str | None = None,
        history: list[HistoryTurn] | None = None,
    ) -> Iterator[str]:
        request_id = request_id or str(uuid.uuid4())
        yield sse("meta", {"requestId": request_id, "model": self.llm.model})
        try:
            for event in self.graph.stream_answer(question, history, request_id):
                yield sse(event.kind, event.data)
            yield sse("done", {})
        except Exception as exc:
            # Do not log the user's question or answer; the class/message is
            # enough to distinguish LLM, Redis retrieval and graph failures.
            logger.warning(
                "agent stream failed requestId=%s error=%s: %s",
                request_id,
                type(exc).__name__,
                str(exc)[:500],
                exc_info=True,
            )
            yield sse("error", {"message": "回答生成失败，请稍后重试。"})