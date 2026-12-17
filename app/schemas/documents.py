from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievedChunk:
    node_id: str
    doc_id: str
    text: str
    score: float
    post_id: str
    title: str
    url: str
    section: str = ""
    anchor: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkRef:
    """Read-only chunk identity for index audits; never carries chunk text."""

    node_id: str
    doc_id: str
    post_id: str
    content_hash: str = ""
    section: str = ""
    anchor: str | None = None
    published: str = ""
    published_at: int | None = None
    category: str = ""


@dataclass
class ChunkRecord:
    node_id: str
    doc_id: str
    text: str
    post_id: str
    title: str
    url: str
    section: str
    updated_at: str
    content_hash: str
    vector: list[float]
    anchor: str | None = None
    published: bool = True
    published_at: int | None = None
    category: str = ""

    def to_metadata(self) -> dict[str, Any]:
        metadata = {
            "doc_id": self.doc_id,
            "post_id": self.post_id,
            "title": self.title,
            "url": self.url,
            "section": self.section,
            "updated_at": self.updated_at,
            "content_hash": self.content_hash,
            "published": "true" if self.published else "false",
        }
        # RedisVL rejects None values in Redis Hash writes; omit empty anchors.
        if self.anchor is not None:
            metadata["anchor"] = self.anchor
        if self.published_at is not None:
            metadata["published_at"] = self.published_at
        if self.category:
            metadata["category"] = self.category
        return metadata