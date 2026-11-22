from __future__ import annotations

import math
from typing import Protocol

from app.clients.embeddings import EmbeddingProvider
from app.core.config import Settings
from app.schemas.documents import ChunkRecord, RetrievedChunk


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

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        ...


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

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if not self._chunks:
            return []
        query_vector = self.embeddings.embed([query])[0]
        ranked = sorted(
            self._chunks.values(),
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
        from llama_index.core.schema import TextNode
        from llama_index.core import VectorStoreIndex
        from llama_index.vector_stores.redis import RedisVectorStore
        from redis import Redis
        from redisvl.schema import IndexSchema

        self._TextNode = TextNode
        self.settings = settings
        self.embeddings = embeddings
        self.redis = Redis.from_url(settings.redis_vector_url, decode_responses=True)
        self.schema = IndexSchema.from_dict(
            {
                "index": {
                    "name": settings.index_name,
                    "prefix": "rag:chunk",
                    "key_separator": ":",
                },
                "fields": [
                    {"name": "id", "type": "tag"},
                    {"name": "doc_id", "type": "tag"},
                    {"name": "text", "type": "text"},
                    {"name": "post_id", "type": "tag"},
                    {"name": "title", "type": "text"},
                    {"name": "section", "type": "tag"},
                    {"name": "url", "type": "tag"},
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

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        retriever = self.index.as_retriever(similarity_top_k=max(1, top_k))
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