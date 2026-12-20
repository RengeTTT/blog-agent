from __future__ import annotations

from app.graph.rag_run.codec import decode_chunks, encode_chunks
from app.graph.rag_run.retrieval import (
    RetrievalPolicy,
    filter_chunks_by_score,
    passes_score_threshold,
    prepare_query,
    resolve_category,
)
from app.schemas.documents import RetrievedChunk


class _Vectors:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.calls = []

    def retrieve(self, query, top_k, category=None):
        self.calls.append((query, top_k, category))
        return list(self.chunks)[:top_k]


def _chunk(node_id: str, score: float, post_id: str = "p1") -> RetrievedChunk:
    return RetrievedChunk(
        node_id=node_id,
        doc_id=post_id,
        text="context text",
        score=score,
        post_id=post_id,
        title="Title",
        url=f"/post.html?id={post_id}",
        section="S",
        anchor="s",
        metadata={"category": "redis"},
    )


def test_prepare_query_applies_short_prefix_only_when_enabled():
    assert prepare_query("AOF") == "AOF"
    prefixed = prepare_query("AOF", short_query_rewrite_enabled=True)
    assert prefixed.startswith("用户搜索关键词：AOF")
    assert prepare_query(prefixed, short_query_rewrite_enabled=True) == prefixed


def test_resolve_category_and_threshold_helpers():
    assert resolve_category("redis", category_filter_enabled=True) == "redis"
    assert resolve_category("unknown", category_filter_enabled=True) is None
    assert resolve_category("redis", category_filter_enabled=False) is None
    assert passes_score_threshold(0.5, 0.5) is True
    assert passes_score_threshold(0.49, 0.5) is False
    assert passes_score_threshold(0.1, None) is True
    chunks = [_chunk("a", 0.4), _chunk("b", 0.5), _chunk("c", 0.8)]
    assert [chunk.node_id for chunk in filter_chunks_by_score(chunks, 0.5)] == ["b", "c"]


def test_policy_applies_query_category_and_threshold_once():
    vectors = _Vectors([_chunk("a", 0.4), _chunk("b", 0.8)])
    policy = RetrievalPolicy(
        vectors,
        top_k=4,
        retrieval_min_score=0.5,
        category_filter_enabled=True,
        short_query_rewrite_enabled=True,
    )

    chunks = policy.retrieve("AOF", "redis")

    assert vectors.calls == [
        (
            "用户搜索关键词：AOF。请根据技术文档知识库回答。",
            4,
            "redis",
        )
    ]
    assert [chunk.node_id for chunk in chunks] == ["b"]


def test_codec_round_trip_preserves_chunk_fields():
    original = [_chunk("p1:0", 0.75)]
    encoded = encode_chunks(original)

    decoded = decode_chunks(encoded)

    assert len(decoded) == 1
    assert decoded[0] == original[0]
    assert decode_chunks("{not json") == []
