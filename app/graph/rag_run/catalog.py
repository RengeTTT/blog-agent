from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from app.repositories.blog_repository import BlogRepository
from app.schemas.documents import RetrievedChunk

logger = logging.getLogger("app.graph.rag_graph")

_MAX_CATALOG_ITEMS = 50


class PostCatalog:
    """TTL cache for list_blog_posts, with stale fallback on upstream failure."""

    def __init__(
        self,
        blog_repository: BlogRepository | None,
        *,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.blog_repository = blog_repository
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.clock = clock
        self._lock = threading.Lock()
        self._chunks: list[RetrievedChunk] | None = None
        self._expires_at = 0.0

    def get(self, limit: int = 20) -> list[RetrievedChunk]:
        capped = max(1, min(int(limit), _MAX_CATALOG_ITEMS))
        with self._lock:
            now = self.clock()
            if self._chunks is not None and now < self._expires_at:
                return list(self._chunks[:capped])
            chunks = self._fetch()
            now = self.clock()
            if chunks is not None:
                self._chunks = chunks
                self._expires_at = now + self.ttl_seconds
                return list(chunks[:capped])
            # Upstream failed: keep the last successful catalog while it exists.
            if self._chunks is not None:
                backoff = min(max(self.ttl_seconds * 0.2, 1.0), 60.0)
                self._expires_at = now + backoff
                return list(self._chunks[:capped])
            return []

    def _fetch(self) -> list[RetrievedChunk] | None:
        if self.blog_repository is None:
            return []
        chunks: list[RetrievedChunk] = []
        try:
            for post in self.blog_repository.iter_published_posts():
                post_id = str(post.get("id") or "")
                if not post_id:
                    continue
                title = str(post.get("title") or "未命名文章")
                content = str(post.get("content") or "")
                excerpt = " ".join(content.split())[:300]
                category = str(post.get("category") or "")
                metadata = {"category": category} if category else {}
                chunks.append(
                    RetrievedChunk(
                        node_id=f"list:{post_id}",
                        doc_id=post_id,
                        text=excerpt,
                        score=1.0,
                        post_id=post_id,
                        title=title,
                        url=f"/post.html?id={post_id}",
                        section="",
                        anchor=None,
                        metadata=metadata,
                    )
                )
                if len(chunks) >= _MAX_CATALOG_ITEMS:
                    break
            return chunks
        except Exception as exc:
            logger.info("blog list tool unavailable error=%s", type(exc).__name__)
            return None
