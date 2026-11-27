from __future__ import annotations

import logging

from app.clients.embeddings import FakeEmbeddingProvider
from app.clients.llm import FakeLLM
from app.core.config import Settings
from app.repositories.vector_repository import InMemoryVectorRepository
from app.services.agent_service import AgentService


class _BoomGraph:
    def stream_answer(self, question, history=None, request_id=None):
        raise RuntimeError("provider leaked secret user text and prompt")
        yield  # pragma: no cover


def _agent() -> AgentService:
    settings = Settings(
        app_env="testing",
        vector_backend="memory",
        embedding_provider="fake",
        embedding_dim=16,
        llm_provider="fake",
        internal_token="test-token",
    )
    vectors = InMemoryVectorRepository(FakeEmbeddingProvider(16))
    agent = AgentService(settings, vectors, FakeLLM())
    agent.graph = _BoomGraph()
    return agent


def test_agent_stream_error_logs_class_only(caplog):
    caplog.set_level(logging.WARNING)
    agent = _agent()

    frames = list(agent.stream_sse("hi", request_id="r-boom"))

    assert any("event: error" in frame for frame in frames)
    assert "RuntimeError" in caplog.text
    assert "secret user text" not in caplog.text
    assert "Traceback" not in caplog.text