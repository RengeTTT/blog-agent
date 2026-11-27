from __future__ import annotations

from pathlib import Path

import pytest

from app.rag.retrieval_eval import GoldenItem, evaluate, load_golden
from app.schemas.documents import RetrievedChunk


def _chunk(
    post_id: str,
    *,
    section: str = "",
    score: float = 0.5,
    node_id: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        node_id=node_id or f"{post_id}:0",
        doc_id=post_id,
        text="chunk text must stay out of reports",
        score=score,
        post_id=post_id,
        title=f"title-{post_id}",
        url=f"/post.html?id={post_id}",
        section=section,
    )


class _Vectors:
    def __init__(self, mapping: dict[str, list[RetrievedChunk]]) -> None:
        self.mapping = mapping

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        return list(self.mapping.get(query, []))[:top_k]


def test_evaluate_computes_hit_recall_mrr_and_section():
    items = [
        GoldenItem(
            id="a",
            question="qa",
            expected_post_ids=("p1",),
            expected_sections=("S1",),
        ),
        GoldenItem(id="b", question="qb", expected_post_ids=("p3",)),
        GoldenItem(id="c", question="qc", answerable=False),
    ]
    vectors = _Vectors(
        {
            "qa": [_chunk("p2", score=0.9), _chunk("p1", section="S1", score=0.8)],
            "qb": [_chunk("p1", score=0.7)],
            "qc": [_chunk("p2", score=0.6)],
        }
    )

    report = evaluate(vectors, items, top_k=4)
    summary = report.summary()

    assert summary["items"] == 3
    assert summary["answerable"] == 2
    assert summary["unanswerable"] == 1
    assert summary["hit@1"] == 0.0
    assert summary["hit@4"] == 0.5
    assert summary["recall@4"] == 0.5
    assert summary["mrr"] == 0.25
    assert summary["section_hit"] == 1.0
    assert summary["section_items"] == 1
    assert summary["score_answerable"] == {
        "n": 2,
        "mean": 0.8,
        "min": 0.7,
        "max": 0.9,
    }
    assert summary["score_unanswerable"] == {
        "n": 1,
        "mean": 0.6,
        "min": 0.6,
        "max": 0.6,
    }
    assert summary["top1_top2_gap"]["n"] == 1
    assert summary["top1_top2_gap"]["mean"] == 0.1

    payload = report.as_dict()
    assert payload["items"][0]["retrieved"][0]["rank"] == 1
    assert all(
        "text" not in row
        for item in payload["items"]
        for row in item["retrieved"]
    )


def test_evaluate_reports_section_miss():
    vectors = _Vectors({"q": [_chunk("p1", section="S1")]})
    report = evaluate(
        vectors,
        [
            GoldenItem(
                id="section-miss",
                question="q",
                expected_post_ids=("p1",),
                expected_sections=("S9",),
            )
        ],
        top_k=4,
    )

    assert report.results[0].hit is True
    assert report.results[0].section_hit is False


def test_load_golden_parses_and_validates(tmp_path: Path):
    path = tmp_path / "golden.jsonl"
    path.write_text(
        "\n".join(
            [
                '{"id":"a","question":"q1","expected_post_ids":["p1"]}',
                "# ignored comment",
                '{"id":"b","question":"q2","answerable":false}',
            ]
        ),
        encoding="utf-8",
    )

    items = load_golden(path)

    assert [item.id for item in items] == ["a", "b"]
    assert items[0].answerable is True
    assert items[1].answerable is False


@pytest.mark.parametrize(
    "line",
    [
        '{"id":"a","question":"q"}',
        '{"id":"a","question":"q","answerable":false,"expected_post_ids":["p1"]}',
        '{"id":"a","question":""}',
        "[]",
        "{not json}",
    ],
)
def test_load_golden_rejects_invalid_items(tmp_path: Path, line: str):
    path = tmp_path / "golden.jsonl"
    path.write_text(line, encoding="utf-8")

    with pytest.raises(ValueError):
        load_golden(path)


def test_load_golden_rejects_duplicate_ids(tmp_path: Path):
    path = tmp_path / "golden.jsonl"
    path.write_text(
        '{"id":"a","question":"q","expected_post_ids":["p1"]}\n'
        '{"id":"a","question":"q2","expected_post_ids":["p2"]}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate id"):
        load_golden(path)


def test_project_golden_set_is_valid():
    path = (
        Path(__file__).resolve().parents[1]
        / "evals"
        / "retrieval_golden.jsonl"
    )
    items = load_golden(path)

    assert 12 <= len(items) <= 20
    assert any(item.answerable for item in items)
    assert any(not item.answerable for item in items)
    assert any(item.expected_sections for item in items)
    assert len({item.id for item in items}) == len(items)