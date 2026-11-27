from __future__ import annotations

from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

from app.repositories.vector_repository import RedisVectorRepository
from app.schemas.documents import ChunkRecord


class _FakeStore:
    def __init__(self) -> None:
        self.nodes = []
        self.deleted = []

    def add(self, nodes):
        self.nodes.extend(nodes)

    def delete(self, ref_doc_id):
        self.deleted.append(ref_doc_id)


class _FakeRedis:
    def __init__(self) -> None:
        self.sets: dict[str, set[str]] = {}
        self.hashes: dict[str, dict[str, str]] = {}

    def sadd(self, key, value):
        self.sets.setdefault(key, set()).add(value)

    def srem(self, key, value):
        self.sets.setdefault(key, set()).discard(value)

    def hset(self, key, field, value):
        self.hashes.setdefault(key, {})[field] = value

    def hdel(self, key, field):
        self.hashes.setdefault(key, {}).pop(field, None)


def _chunk() -> ChunkRecord:
    return ChunkRecord(
        node_id="p1:0",
        doc_id="p1",
        text="hello",
        post_id="p1",
        title="Title",
        url="/post.html?id=p1",
        section="S",
        updated_at="2026-09-01T10:00:00",
        content_hash="h1",
        vector=[0.0, 1.0],
        anchor="s",
        published=True,
        published_at=1700000000,
    )


def _repo() -> tuple[RedisVectorRepository, _FakeStore, _FakeRedis]:
    repo = RedisVectorRepository.__new__(RedisVectorRepository)
    repo._TextNode = TextNode
    repo._NodeRelationship = NodeRelationship
    repo._RelatedNodeInfo = RelatedNodeInfo
    repo.vector_store = _FakeStore()
    repo.redis = _FakeRedis()
    repo._doc_set_key = "test:docs"
    repo._doc_hash_key = "test:doc_hashes"
    return repo, repo.vector_store, repo.redis


def test_upsert_sets_ref_doc_id_and_metadata():
    repo, store, redis = _repo()

    repo.upsert([_chunk()])

    node = store.nodes[0]
    assert node.ref_doc_id == "p1"
    assert node.metadata["doc_id"] == "p1"
    assert node.metadata["published"] == "true"
    assert node.metadata["published_at"] == 1700000000
    assert redis.sets["test:docs"] == {"p1"}
    assert redis.hashes["test:doc_hashes"] == {"p1": "h1"}


def test_delete_doc_uses_real_ref_doc_id():
    repo, store, redis = _repo()
    repo.upsert([_chunk()])

    repo.delete_doc("p1")

    assert store.deleted == ["p1"]
    assert redis.sets["test:docs"] == set()
    assert redis.hashes["test:doc_hashes"] == {}