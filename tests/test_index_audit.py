from __future__ import annotations

from types import SimpleNamespace

from app.clients.embeddings import FakeEmbeddingProvider
from app.rag.index_audit import audit_index
from app.repositories.vector_repository import (
    InMemoryVectorRepository,
    RedisVectorRepository,
    _index_prefix,
)
from app.schemas.documents import ChunkRecord, ChunkRef


def _memory_repo() -> InMemoryVectorRepository:
    embeddings = FakeEmbeddingProvider(16)
    repo = InMemoryVectorRepository(embeddings)
    text = "hello"
    repo.upsert(
        [
            ChunkRecord(
                node_id="p1:0",
                doc_id="p1",
                text=text,
                post_id="p1",
                title="T",
                url="/post.html?id=p1",
                section="S",
                updated_at="",
                content_hash="h1",
                vector=embeddings.embed([text])[0],
            )
        ]
    )
    return repo


class _AuditRepo:
    def __init__(self, refs, docs, hashes) -> None:
        self.refs = refs
        self.docs = docs
        self.hashes = hashes

    def iter_chunk_refs(self):
        return iter(self.refs)

    def list_doc_ids(self):
        return set(self.docs)

    def get_doc_hashes(self):
        return dict(self.hashes)


def test_memory_chunks_and_audit_are_consistent():
    repo = _memory_repo()

    refs = list(repo.iter_chunk_refs())
    assert refs[0].node_id == "p1:0"
    assert refs[0].doc_id == "p1"
    assert refs[0].post_id == "p1"

    report = audit_index(repo, backend="memory", index_name="test")

    assert report.ok is True
    assert report.chunks == 1
    assert report.tracked_docs == 1
    assert report.hashed_docs == 1
    assert report.chunks_without_anchor == 1


def test_audit_detects_stale_orphan_and_metadata_regressions():
    repo = _AuditRepo(
        refs=[
            ChunkRef("p1:0", "None", "p1", "old", "S1", None),
            ChunkRef("p1:1", "p1", "p1", "new", "S1", "anchor-1"),
            ChunkRef("p1:1", "p1", "p1", "new", "S1", "anchor-1"),
            ChunkRef("p2:0", "p2", "p2", "h2", "S2", None),
            ChunkRef("p3:0", "p3", "p3", "h3", "S3", None),
        ],
        docs={"p1", "p3", "p4"},
        hashes={"p1": "new", "p4": "h4"},
    )

    report = audit_index(repo, backend="redis", index_name="test")

    assert report.ok is False
    assert report.chunks == 5
    assert report.orphan_chunks == ("p2:0",)
    assert report.dangling_docs == ("p4",)
    assert report.docs_without_hash == ("p3",)
    assert report.hashes_without_doc == ()
    assert report.stale_chunks == ("p1:0",)
    assert report.chunks_missing_hash == ()
    assert report.broken_doc_id_chunks == ("p1:0",)
    assert report.duplicate_node_ids == ("p1:1",)
    assert report.chunks_without_anchor == 3

    payload = report.as_dict()
    assert payload["ok"] is False
    assert payload["staleChunks"] == 1
    assert payload["brokenDocIdChunks"] == 1
    assert payload["samples"]["staleChunks"] == ["p1:0"]


class _FakeRedis:
    def scan(self, cursor, match, count):
        return 0, ["rag:chunk:p1:0", "rag:chunk:missing-id"]

    def hmget(self, key, fields):
        if key == "rag:chunk:p1:0":
            return ["p1:0", "None", "p1", "h1", "S1", None, "true", "1700000000", "redis"]
        return [None, None, "p2", "h2", "", None, "", None, ""]


def test_redis_chunk_refs_are_read_without_text():
    repo = RedisVectorRepository.__new__(RedisVectorRepository)
    repo.schema = SimpleNamespace(
        index=SimpleNamespace(prefix="rag:chunk", key_separator=":")
    )
    repo.redis = _FakeRedis()

    refs = list(repo.iter_chunk_refs())

    assert refs[0].node_id == "p1:0"
    assert refs[0].doc_id == "None"
    assert refs[0].post_id == "p1"
    assert refs[0].anchor is None
    assert refs[0].published == "true"
    assert refs[0].published_at == 1700000000
    assert refs[0].category == "redis"
    assert refs[1].node_id == "missing-id"
    assert refs[1].post_id == "p2"
    assert refs[1].content_hash == "h2"
    assert refs[1].published_at is None
    assert refs[1].category == ""

def test_new_index_uses_separate_key_prefix():
    assert _index_prefix("blog_rag") == "rag:chunk"
    assert _index_prefix("blog_rag_v2") == "rag_v2:blog_rag_v2:chunk"
    assert _index_prefix("blog_rag_v2") != _index_prefix("blog_rag")
    assert not _index_prefix("blog_rag_v2").startswith(_index_prefix("blog_rag"))
