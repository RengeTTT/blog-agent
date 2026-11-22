from __future__ import annotations

from app.schemas.documents import ChunkRecord


def _chunk(anchor: str | None) -> ChunkRecord:
    return ChunkRecord(
        node_id="post:0",
        doc_id="post",
        text="hello",
        post_id="post",
        title="title",
        url="/post.html?id=post",
        section="",
        updated_at="2026-11-22T00:00:00",
        content_hash="hash",
        vector=[0.0, 1.0],
        anchor=anchor,
    )


def test_metadata_omits_none_anchor() -> None:
    assert "anchor" not in _chunk(None).to_metadata()


def test_metadata_keeps_present_anchor() -> None:
    assert _chunk("section-1").to_metadata()["anchor"] == "section-1"