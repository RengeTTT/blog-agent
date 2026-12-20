from __future__ import annotations

import json

from app.schemas.documents import RetrievedChunk


def chunk_to_payload(chunk: RetrievedChunk) -> dict:
    return {
        "node_id": chunk.node_id,
        "doc_id": chunk.doc_id,
        "text": chunk.text,
        "score": float(chunk.score),
        "post_id": chunk.post_id,
        "title": chunk.title,
        "url": chunk.url,
        "section": chunk.section,
        "anchor": chunk.anchor,
        "metadata": chunk.metadata if isinstance(chunk.metadata, dict) else {},
    }


def encode_chunks(chunks: list[RetrievedChunk]) -> str:
    return json.dumps([chunk_to_payload(chunk) for chunk in chunks], ensure_ascii=False)


def chunk_from_payload(payload: dict) -> RetrievedChunk:
    metadata = payload.get("metadata")
    return RetrievedChunk(
        node_id=str(payload.get("node_id") or ""),
        doc_id=str(payload.get("doc_id") or ""),
        text=str(payload.get("text") or ""),
        score=float(payload.get("score") or 0.0),
        post_id=str(payload.get("post_id") or ""),
        title=str(payload.get("title") or ""),
        url=str(payload.get("url") or ""),
        section=str(payload.get("section") or ""),
        anchor=payload.get("anchor"),
        metadata=dict(metadata) if isinstance(metadata, dict) else {},
    )


def decode_chunks(content: str) -> list[RetrievedChunk]:
    try:
        payload = json.loads(str(content or "[]"))
    except Exception:
        payload = []
    if not isinstance(payload, list):
        return []
    return [
        chunk_from_payload(item)
        for item in payload
        if isinstance(item, dict)
    ]
