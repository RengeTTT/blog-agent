from __future__ import annotations

from app.graph.rag_run.rules import _CANONICAL_DOMAINS, _is_short_query
from app.repositories.vector_repository import VectorRepository
from app.schemas.documents import RetrievedChunk

_SHORT_QUERY_PREFIX = "用户搜索关键词：{query}。请根据技术文档知识库回答。"


def prepare_query(query: str, *, short_query_rewrite_enabled: bool = False) -> str:
    search_query = query
    if search_query.startswith("用户搜索关键词："):
        return search_query
    if short_query_rewrite_enabled and _is_short_query(search_query):
        return _SHORT_QUERY_PREFIX.format(query=search_query)
    return search_query


def resolve_category(
    domain: str | None,
    *,
    category_filter_enabled: bool = False,
) -> str | None:
    if category_filter_enabled and domain in _CANONICAL_DOMAINS:
        return domain
    return None


def passes_score_threshold(score: float, min_score: float | None) -> bool:
    if min_score is None:
        return True
    return float(score) >= float(min_score)


def filter_chunks_by_score(
    chunks: list[RetrievedChunk],
    min_score: float | None,
) -> list[RetrievedChunk]:
    if min_score is None:
        return list(chunks)
    return [
        chunk
        for chunk in chunks
        if passes_score_threshold(chunk.score, min_score)
    ]


class RetrievalPolicy:
    """Owns query preparation, category filtering, retrieval and score threshold."""

    def __init__(
        self,
        vectors: VectorRepository,
        *,
        top_k: int,
        retrieval_min_score: float | None = None,
        category_filter_enabled: bool = False,
        short_query_rewrite_enabled: bool = False,
    ) -> None:
        self.vectors = vectors
        self.top_k = max(1, int(top_k))
        self.retrieval_min_score = retrieval_min_score
        self.category_filter_enabled = category_filter_enabled
        self.short_query_rewrite_enabled = short_query_rewrite_enabled

    def prepare_query(self, query: str) -> str:
        return prepare_query(
            query,
            short_query_rewrite_enabled=self.short_query_rewrite_enabled,
        )

    def category_for_domain(self, domain: str | None) -> str | None:
        return resolve_category(
            domain,
            category_filter_enabled=self.category_filter_enabled,
        )

    def filter_chunks(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        return filter_chunks_by_score(chunks, self.retrieval_min_score)

    def retrieve(
        self,
        query: str,
        domain: str | None = None,
    ) -> list[RetrievedChunk]:
        search_query = self.prepare_query(query)
        category = self.category_for_domain(domain)
        if category:
            chunks = self.vectors.retrieve(
                search_query, self.top_k, category=category
            )
        else:
            chunks = self.vectors.retrieve(search_query, self.top_k)
        return self.filter_chunks(chunks)
