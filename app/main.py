from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from app.api.errors import register_error_handlers
from app.api.v1.health import router as health_router
from app.api.v1.router import router as v1_router
from app.clients.embeddings import EmbeddingProvider, build_embedding_provider
from app.clients.llm import LLMProvider, build_llm
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.repositories.vector_repository import VectorRepository, build_vector_repository
from app.services.agent_service import AgentService


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Clients are deliberately lazy: import/startup must not load models or block
    # on Redis. /readyz is the explicit readiness gate.
    yield
    agent = getattr(app.state, "agent", None)
    close = getattr(agent, "close", None)
    if callable(close):
        close()


def create_app(
    settings: Settings | None = None,
    *,
    embeddings: EmbeddingProvider | None = None,
    vectors: VectorRepository | None = None,
    llm: LLMProvider | None = None,
    agent: AgentService | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    embeddings = embeddings or build_embedding_provider(settings)
    vectors = vectors or build_vector_repository(settings, embeddings)
    llm = llm or build_llm(settings)
    agent = agent or AgentService(settings, vectors, llm)

    app = FastAPI(
        title="blog-agent",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.embeddings = embeddings
    app.state.vectors = vectors
    app.state.llm = llm
    app.state.agent = agent

    app.include_router(health_router)
    app.include_router(v1_router)
    register_error_handlers(app)
    return app


app = create_app()