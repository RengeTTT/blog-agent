from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.clients.embeddings import FakeEmbeddingProvider
from app.clients.llm import FakeLLM
from app.core.config import Settings
from app.repositories.blog_repository import BlogRepository
from app.repositories.vector_repository import InMemoryVectorRepository
from app.services.agent_service import AgentService
from app.services.ingestion_service import IngestionService


def main() -> None:
    settings = Settings(
        blog_api_base="http://127.0.0.1:3000/api/v1",
        vector_backend="memory",
        embedding_provider="fake",
        embedding_dim=64,
        llm_provider="fake",
    )
    embeddings = FakeEmbeddingProvider(settings.embedding_dim)
    vectors = InMemoryVectorRepository(embeddings)
    blog = BlogRepository(settings.blog_api_base)
    stats = IngestionService(blog, vectors, embeddings).run()
    print(f"ingestion: {stats}")
    agent = AgentService(settings, vectors, FakeLLM())
    for frame in agent.stream_sse("这个博客主要写什么？", request_id="local-demo"):
        print(frame, end="")


if __name__ == "__main__":
    main()