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
        published=True,
        published_at=1700000000,
    )


def test_metadata_omits_none_anchor() -> None:
    assert "anchor" not in _chunk(None).to_metadata()


def test_metadata_keeps_present_anchor() -> None:
    assert _chunk("section-1").to_metadata()["anchor"] == "section-1"


def test_metadata_includes_published_fields() -> None:
    metadata = _chunk("section-1").to_metadata()
    assert metadata["published"] == "true"
    assert metadata["published_at"] == 1700000000


def test_metadata_omits_unknown_published_at() -> None:
    chunk = _chunk(None)
    chunk.published_at = None
    assert "published_at" not in chunk.to_metadata()

def test_metadata_omits_empty_category_and_keeps_present_category() -> None:
    assert "category" not in _chunk(None).to_metadata()
    chunk = _chunk(None)
    chunk.category = "redis"
    assert chunk.to_metadata()["category"] == "redis"
