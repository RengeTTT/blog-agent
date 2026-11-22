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

    def to_metadata(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "post_id": self.post_id,
            "title": self.title,
            "url": self.url,
            "section": self.section,
            "updated_at": self.updated_at,
            "content_hash": self.content_hash,
            "anchor": self.anchor,
        }