from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

# app.main builds a module-level app for uvicorn; keep unit tests off Redis and
# real providers even when the developer's local .env points at redis-vector.
os.environ["VECTOR_BACKEND"] = "memory"
os.environ["LLM_PROVIDER"] = "fake"
os.environ["EMBEDDING_PROVIDER"] = "fake"
# Local stub servers bind to 127.0.0.1; keep Windows/system proxy settings from
# intercepting loopback HTTP in tests.
os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
os.environ["no_proxy"] = "127.0.0.1,localhost,::1"

from app.clients.embeddings import FakeEmbeddingProvider  # noqa: E402
from app.clients.llm import FakeLLM  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.repositories.vector_repository import InMemoryVectorRepository  # noqa: E402
from app.schemas.documents import ChunkRecord  # noqa: E402
from app.services.agent_service import AgentService  # noqa: E402

TOKEN = "test-internal-token"


def make_settings() -> Settings:
    return Settings(
        app_env="testing",
        blog_api_base="http://127.0.0.1:3000/api/v1",
        vector_backend="memory",
        embedding_provider="fake",
        embedding_dim=64,
        llm_provider="fake",
        internal_token=TOKEN,
        retrieval_min_score=None,
        grader_enabled=False,
        category_filter_enabled=False,
        short_query_rewrite_enabled=False,
        max_rewrite_retries=1,
    )


def seed(vectors: InMemoryVectorRepository, embeddings: FakeEmbeddingProvider) -> None:
    text = "这个博客记录代码、阅读与生活。站长使用 Nginx 部署静态页面，并计划接入 RAG 助手。"
    vector = embeddings.embed([text])[0]
    vectors.upsert([
        ChunkRecord(
            node_id="1969000000000000006:0",
            doc_id="1969000000000000006",
            text=text,
            post_id="1969000000000000006",
            title="周末咖啡馆漫游记",
            url="/post.html?id=1969000000000000006",
            section="关于本站",
            updated_at="2026-09-04T10:00:00",
            content_hash="hash-1",
            vector=vector,
        )
    ])


@pytest.fixture()
def app():
    settings = make_settings()
    embeddings = FakeEmbeddingProvider(settings.embedding_dim)
    vectors = InMemoryVectorRepository(embeddings)
    seed(vectors, embeddings)
    llm = FakeLLM()
    agent = AgentService(settings, vectors, llm)
    return create_app(settings, embeddings=embeddings, vectors=vectors, llm=llm, agent=agent)


@pytest.fixture()
def client(app):
    with TestClient(app) as instance:
        yield instance