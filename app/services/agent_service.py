from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator

from app.clients.agent_llm import AgentModel, build_agent_model
from app.clients.llm import LLMProvider
from app.core.config import Settings
from app.graph.rag_graph import RAGGraph
from app.repositories.blog_repository import BlogRepository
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
        agent_model: AgentModel | None = None,
    ) -> None:
        self.settings = settings
        self.vectors = vectors
        self.llm = llm
        self.blog = BlogRepository(
            settings.blog_api_base,
            timeout=settings.blog_timeout_seconds,
            page_size=settings.blog_page_size,
        )
        self.agent_model = agent_model or build_agent_model(settings, llm)
        self.graph = RAGGraph(
            vectors=vectors,
            llm=llm,
            top_k=settings.top_k,
            max_context_chunks=settings.max_context_chunks,
            rewrite_enabled=settings.rewrite_enabled,
            retrieval_min_score=settings.retrieval_min_score,
            grader_enabled=settings.grader_enabled,
            category_filter_enabled=settings.category_filter_enabled,
            short_query_rewrite_enabled=settings.short_query_rewrite_enabled,
            max_rewrite_retries=settings.max_rewrite_retries,
            agent_model=self.agent_model,
            blog_repository=self.blog,
            blog_catalog_ttl_seconds=settings.blog_catalog_ttl_seconds,
        )

    def ready(self) -> bool:
        return self.readiness_reason() is None

    def close(self) -> None:
        for dependency in (self.llm, self.blog, self.agent_model):
            close = getattr(dependency, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except Exception:
                pass

    def readiness_reason(self) -> str | None:
        """Stable /readyz reason; never expose connection details."""
        if not self.vectors.ready():
            return "redis_vector_unavailable"
        if not self.llm.ready() or not self.agent_model.ready():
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
            # Only the class is safe: provider exception messages can embed
            # prompts or user content (SPEC S-06).
            logger.warning(
                "agent stream failed requestId=%s error=%s",
                request_id,
                type(exc).__name__,
            )
            yield sse("error", {"message": "回答生成失败，请稍后重试。"})