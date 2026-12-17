from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone

from app.clients.embeddings import EmbeddingProvider
from app.rag.chunking import chunk_markdown
from app.repositories.blog_repository import BlogRepository
from app.repositories.vector_repository import VectorRepository
from app.schemas.documents import ChunkRecord


@dataclass
class IngestionStats:
    scanned: int = 0
    indexed: int = 0
    skipped: int = 0
    deleted: int = 0
    chunks: int = 0


def normalize_category(value: object) -> str:
    raw = str(value or "").strip().lower()
    if raw in ("mysql", "redis", "leetcode"):
        return raw
    if raw in ("力扣", "力扣hot100", "leetcode hot 100"):
        return "leetcode"
    return "other"


def _content_hash(post: dict) -> str:
    material = "\n".join(
        [
            str(post.get("title") or ""),
            str(post.get("updatedAt") or post.get("createdAt") or ""),
            str(post.get("content") or ""),
            normalize_category(post.get("category")),
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _published_at(post: dict) -> int | None:
    for key in ("createdAt", "updatedAt"):
        raw = str(post.get(key) or "").strip()
        if not raw:
            continue
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            continue
        if parsed.tzinfo is None:
            # Blog timestamps have no offset; treat them as UTC for a stable
            # numeric ordering value. Only relative order matters here.
            parsed = parsed.replace(tzinfo=timezone.utc)
        return int(parsed.timestamp())
    return None


class IngestionService:
    def __init__(
        self,
        blog: BlogRepository,
        vectors: VectorRepository,
        embeddings: EmbeddingProvider,
    ) -> None:
        self.blog = blog
        self.vectors = vectors
        self.embeddings = embeddings

    def run(self, full: bool = False) -> IngestionStats:
        stats = IngestionStats()
        known_hashes = self.vectors.get_doc_hashes()
        if full:
            for doc_id in self.vectors.list_doc_ids():
                self.vectors.delete_doc(doc_id)
                stats.deleted += 1
            known_hashes = {}
        seen_ids: set[str] = set()

        for post in self.blog.iter_published_posts():
            stats.scanned += 1
            post_id = str(post.get("id") or "")
            if not post_id or post.get("published") is False:
                stats.skipped += 1
                continue
            seen_ids.add(post_id)
            content = str(post.get("content") or "").strip()
            if not content:
                stats.skipped += 1
                continue
            digest = _content_hash(post)
            if not full and known_hashes.get(post_id) == digest:
                stats.skipped += 1
                continue

            chunks = chunk_markdown(content)
            if not chunks:
                stats.skipped += 1
                continue

            # Rebuild the document atomically at chunk level: remove old chunks,
            # then write the new set so stale metadata cannot survive.
            self.vectors.delete_doc(post_id)
            texts = [chunk.text for chunk in chunks]
            vectors = self.embeddings.embed(texts)
            title = str(post.get("title") or "未命名文章")
            url = f"/post.html?id={post_id}"
            published_at = _published_at(post)
            category = normalize_category(post.get("category"))
            records = [
                ChunkRecord(
                    node_id=f"{post_id}:{chunk.index}",
                    doc_id=post_id,
                    text=chunk.text,
                    post_id=post_id,
                    title=title,
                    url=url,
                    section=chunk.section,
                    updated_at=str(post.get("updatedAt") or post.get("createdAt") or ""),
                    content_hash=digest,
                    vector=vector,
                    anchor=chunk.anchor,
                    published=True,
                    published_at=published_at,
                    category=category,
                )
                for chunk, vector in zip(chunks, vectors)
            ]
            self.vectors.upsert(records)
            stats.indexed += 1
            stats.chunks += len(records)

        for doc_id in self.vectors.list_doc_ids() - seen_ids:
            self.vectors.delete_doc(doc_id)
            stats.deleted += 1

        return stats