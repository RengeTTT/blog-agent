from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = "blog-agent"
    app_env: str = "development"
    log_level: str = "INFO"

    blog_api_base: str = "http://127.0.0.1:3000/api/v1"
    blog_timeout_seconds: float = 10.0
    blog_page_size: int = 50
    blog_max_pages: int = 1000
    blog_catalog_ttl_seconds: float = 300.0

    vector_backend: Literal["memory", "redis"] = "memory"
    redis_vector_url: str = "redis://localhost:6379/0"
    index_name: str = "blog_rag"

    embedding_provider: Literal["fake", "local", "openai", "dashscope"] = "fake"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dim: int = 512
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_batch_size: int = 10
    embedding_timeout_seconds: float = 30.0

    llm_provider: Literal["fake", "openai"] = "fake"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_timeout_seconds: float = 60.0
    llm_stream_include_usage: bool = True
    rewrite_enabled: bool = True
    # Optional dedicated router model; empty values reuse LLM_* settings.
    router_model: str = ""
    router_base_url: str = ""
    router_api_key: str = ""
    router_timeout_seconds: float | None = None

    internal_token: str = Field(default="dev-internal-token", alias="X_INTERNAL_TOKEN")
    max_message_chars: int = 500
    top_k: int = 6
    max_context_chunks: int = 8
    retrieval_min_score: float | None = None
    grader_enabled: bool = False
    category_filter_enabled: bool = False
    short_query_rewrite_enabled: bool = False
    max_rewrite_retries: int = 1


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()