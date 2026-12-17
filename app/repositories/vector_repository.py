from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Protocol

from app.clients.embeddings import EmbeddingProvider
from app.core.config import Settings
from app.schemas.documents import ChunkRecord, ChunkRef, RetrievedChunk


class VectorRepository(Protocol):
    def ready(self) -> bool:
        ...

    def upsert(self, chunks: list[ChunkRecord]) -> None:
        ...

    def delete_doc(self, doc_id: str) -> None:
        ...

    def list_doc_ids(self) -> set[str]:
        ...

    def get_doc_hashes(self) -> dict[str, str]:
        ...

    def iter_chunk_refs(self) -> Iterator[ChunkRef]:
        ...

    def retrieve(
        self,
        query: str,
        top_k: int,
        category: str | None = None,
    ) -> list[RetrievedChunk]:
        ...


def _index_prefix(index_name: str) -> str:
    """Keep the legacy prefix for blog_rag; give every new index its own keys.

    Both indices share one Redis database. RediSearch treats `prefix` as a raw
    string prefix, so a new prefix like `rag:chunk_blog_rag_v2` would still be
    swallowed by the old `rag:chunk` index. The new namespace therefore starts
    with `rag_v2:`, while the legacy name keeps the original prefix so rollback
    stays readable.
    """
    if index_name == "blog_rag":
        return "rag:chunk"
    return f"rag_v2:{index_name}:chunk"


def _as_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _as_int(value: object) -> int | None:
    text = _as_text(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class InMemoryVectorRepository:
    def __init__(self, embeddings: EmbeddingProvider) -> None:
        self.embeddings = embeddings
        self._chunks: dict[str, ChunkRecord] = {}
        self._doc_hashes: dict[str, str] = {}

    def ready(self) -> bool:
        return self.embeddings.ready()

    def upsert(self, chunks: list[ChunkRecord]) -> None:
        for chunk in chunks:
            self._chunks[chunk.node_id] = chunk
            self._doc_hashes[chunk.doc_id] = chunk.content_hash

    def delete_doc(self, doc_id: str) -> None:
        for node_id in [key for key, chunk in self._chunks.items() if chunk.doc_id == doc_id]:
            self._chunks.pop(node_id, None)
        self._doc_hashes.pop(doc_id, None)

    def list_doc_ids(self) -> set[str]:
        return set(self._doc_hashes)

    def get_doc_hashes(self) -> dict[str, str]:
        return dict(self._doc_hashes)

    def iter_chunk_refs(self) -> Iterator[ChunkRef]:
        for chunk in self._chunks.values():
            yield ChunkRef(
                node_id=chunk.node_id,
                doc_id=chunk.doc_id,
                post_id=chunk.post_id,
                content_hash=chunk.content_hash,
                section=chunk.section,
                anchor=chunk.anchor,
                published="true" if chunk.published else "false",
                published_at=chunk.published_at,
                category=chunk.category,
            )

    def retrieve(
        self,
        query: str,
        top_k: int,
        category: str | None = None,
    ) -> list[RetrievedChunk]:
        if not self._chunks:
            return []
        query_vector = self.embeddings.embed([query])[0]
        candidates = [
            chunk
            for chunk in self._chunks.values()
            if not category or chunk.category == category
        ]
        ranked = sorted(
            candidates,
            key=lambda chunk: _cosine(query_vector, chunk.vector),
            reverse=True,
        )[: max(1, top_k)]
        return [
            RetrievedChunk(
                node_id=chunk.node_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                score=_cosine(query_vector, chunk.vector),
                post_id=chunk.post_id,
                title=chunk.title,
                url=chunk.url,
                section=chunk.section,
                anchor=chunk.anchor,
                metadata=chunk.to_metadata(),
            )
            for chunk in ranked
        ]


class RedisVectorRepository:
    """LlamaIndex RedisVectorStore adapter. Imports are lazy so fake tests stay light."""

    def __init__(self, settings: Settings, embeddings: EmbeddingProvider) -> None:
        from llama_index.core.schema import (
            NodeRelationship,
            RelatedNodeInfo,
            TextNode,
        )
        from llama_index.core import VectorStoreIndex
        from llama_index.vector_stores.redis import RedisVectorStore
        from redis import Redis
        from redisvl.schema import IndexSchema

        self._TextNode = TextNode
        self._NodeRelationship = NodeRelationship
        self._RelatedNodeInfo = RelatedNodeInfo
        self.settings = settings
        self.embeddings = embeddings
        self.redis = Redis.from_url(settings.redis_vector_url, decode_responses=True)
        self.schema = IndexSchema.from_dict(
            {
                "index": {
                    "name": settings.index_name,
                    "prefix": _index_prefix(settings.index_name),
                    "key_separator": ":",
                },
                "fields": [
                    {"name": "id", "type": "tag"},
                    {"name": "doc_id", "type": "tag"},
                    {"name": "text", "type": "text"},
                    {"name": "post_id", "type": "tag"},
                    {"name": "category", "type": "tag"},
                    {"name": "title", "type": "text"},
                    {"name": "section", "type": "tag"},
                    {"name": "anchor", "type": "tag"},
                    {"name": "url", "type": "tag"},
                    {"name": "published", "type": "tag"},
                    {"name": "published_at", "type": "numeric"},
                    {"name": "updated_at", "type": "tag"},
                    {"name": "vector", "type": "vector", "attrs": {
                        "dims": settings.embedding_dim,
                        "algorithm": "hnsw",
                        "distance_metric": "cosine",
                    }},
                ],
            }
        )
        self.vector_store = RedisVectorStore(
            redis_url=settings.redis_vector_url,
            schema=self.schema,
            overwrite=False,
        )
        self.index = VectorStoreIndex.from_vector_store(
            vector_store=self.vector_store,
            embed_model=self._embed_model(),
        )
        self._doc_hash_key = f"{settings.index_name}:doc_hashes"
        self._doc_set_key = f"{settings.index_name}:docs"

    def _embed_model(self):
        direct = getattr(self.embeddings, "llama_index_model", None)
        if direct is not None:
            return direct

        from llama_index.core.embeddings import BaseEmbedding

        provider = self.embeddings

        class ProviderEmbedding(BaseEmbedding):
            def _get_text_embedding(self, text: str) -> list[float]:
                return provider.embed([text])[0]

            def _get_query_embedding(self, query: str) -> list[float]:
                return provider.embed([query])[0]

            async def _aget_query_embedding(self, query: str) -> list[float]:
                return self._get_query_embedding(query)

        return ProviderEmbedding()

    def ready(self) -> bool:
        try:
            self.redis.ping()
            self.redis.execute_command("FT._LIST")
            return self.embeddings.ready()
        except Exception:
            return False

    def upsert(self, chunks: list[ChunkRecord]) -> None:
        nodes = []
        for chunk in chunks:
            node = self._TextNode(
                id_=chunk.node_id,
                text=chunk.text,
                metadata=chunk.to_metadata(),
                embedding=chunk.vector,
            )
            # RedisVectorStore writes, filters and deletes by ref_doc_id; without
            # this the top-level doc_id is the string "None" and updates leave
            # stale chunks behind.
            node.relationships[self._NodeRelationship.SOURCE] = self._RelatedNodeInfo(
                node_id=chunk.doc_id
            )
            nodes.append(node)
        if nodes:
            self.vector_store.add(nodes)
        for chunk in chunks:
            self.redis.sadd(self._doc_set_key, chunk.doc_id)
            self.redis.hset(self._doc_hash_key, chunk.doc_id, chunk.content_hash)

    def delete_doc(self, doc_id: str) -> None:
        self.vector_store.delete(ref_doc_id=doc_id)
        self.redis.srem(self._doc_set_key, doc_id)
        self.redis.hdel(self._doc_hash_key, doc_id)

    def list_doc_ids(self) -> set[str]:
        return set(self.redis.smembers(self._doc_set_key))

    def get_doc_hashes(self) -> dict[str, str]:
        return dict(self.redis.hgetall(self._doc_hash_key))

    def iter_chunk_refs(self) -> Iterator[ChunkRef]:
        prefix = f"{self.schema.index.prefix}{self.schema.index.key_separator}"
        cursor = 0
        while True:
            cursor, keys = self.redis.scan(
                cursor=cursor,
                match=f"{prefix}*",
                count=500,
            )
            for key in keys:
                key_text = _as_text(key)
                values = self.redis.hmget(
                    key,
                    [
                        "id",
                        "doc_id",
                        "post_id",
                        "content_hash",
                        "section",
                        "anchor",
                        "published",
                        "published_at",
                        "category",
                    ],
                )
                values = list(values) + [None] * (9 - len(values))
                node_id = _as_text(values[0]) or key_text[len(prefix):]
                yield ChunkRef(
                    node_id=node_id,
                    doc_id=_as_text(values[1]),
                    post_id=_as_text(values[2]),
                    content_hash=_as_text(values[3]),
                    section=_as_text(values[4]),
                    anchor=_as_text(values[5]) or None,
                    published=_as_text(values[6]),
                    published_at=_as_int(values[7]),
                    category=_as_text(values[8]),
                )
            if cursor == 0:
                break

    def retrieve(
        self,
        query: str,
        top_k: int,
        category: str | None = None,
    ) -> list[RetrievedChunk]:
        filters = None
        if category:
            from llama_index.core.vector_stores import MetadataFilter, MetadataFilters

            filters = MetadataFilters(
                filters=[MetadataFilter(key="category", value=category)]
            )
        retriever = self.index.as_retriever(
            similarity_top_k=max(1, top_k),
            filters=filters,
        )
        nodes = retriever.retrieve(query)
        result = []
        for node in nodes:
            meta = dict(node.metadata or {})
            result.append(
                RetrievedChunk(
                    node_id=node.node_id,
                    doc_id=str(meta.get("doc_id", "")),
                    text=node.get_content(),
                    score=float(node.score or 0.0),
                    post_id=str(meta.get("post_id", "")),
                    title=str(meta.get("title", "")),
                    url=str(meta.get("url", "")),
                    section=str(meta.get("section", "")),
                    anchor=meta.get("anchor"),
                    metadata=meta,
                )
            )
        return result


def build_vector_repository(settings: Settings, embeddings: EmbeddingProvider) -> VectorRepository:
    if settings.vector_backend == "memory":
        return InMemoryVectorRepository(embeddings)
    if settings.vector_backend == "redis":
        return RedisVectorRepository(settings, embeddings)
    raise ValueError(f"unsupported vector backend: {settings.vector_backend}")