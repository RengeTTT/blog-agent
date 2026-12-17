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
        "p50": 0.8,
        "p90": 0.88,
    }
    assert summary["score_unanswerable"] == {
        "n": 1,
        "mean": 0.6,
        "min": 0.6,
        "max": 0.6,
        "p50": 0.6,
        "p90": 0.6,
    }
    assert summary["top1_top2_gap"]["n"] == 1
    assert summary["top1_top2_gap"]["mean"] == 0.1
    assert summary["route_counts"] == {"rag": 2, "direct": 0, "refuse": 1}
    assert summary["score_by_route"]["rag"]["n"] == 2

    payload = report.as_dict()
    assert payload["items"][0]["retrieved"][0]["rank"] == 1
    assert payload["items"][0]["expectedRoute"] == "rag"
    assert all(
        "text" not in row
        for item in payload["items"]
        for row in item["retrieved"]
    )
    assert all(
        "snippet" not in row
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
    by_id = {item.id: item for item in items}

    assert 30 <= len(items) <= 60
    assert any(item.answerable for item in items)
    assert any(not item.answerable for item in items)
    assert any(item.expected_sections for item in items)
    assert len({item.id for item in items}) == len(items)
    assert {"greeting", "boundary", "out_of_scope"} <= {
        item.category for item in items
    }
    assert by_id["greeting-hello"].expected_route == "direct"
    assert by_id["greeting-hello"].expected_citation is False
    assert by_id["boundary-hello-world-mysql"].expected_route == "rag"
    assert by_id["boundary-hello-world-mysql"].expected_post_ids == (
        "2124743642715107328",
    )
    assert by_id["out-of-scope-weather"].expected_route == "refuse"


def test_expected_route_derives_from_answerable_and_category():
    assert GoldenItem(id="a", question="q", expected_post_ids=("p",)).expected_route == "rag"
    assert GoldenItem(
        id="b", question="q", answerable=False, category="general"
    ).expected_route == "direct"
    assert GoldenItem(
        id="c", question="q", answerable=False, category="unanswerable"
    ).expected_route == "refuse"
    assert GoldenItem(
        id="d", question="q", answerable=False, expected_route="rag"
    ).expected_route == "rag"


def test_load_golden_rejects_invalid_route_and_citation(tmp_path: Path):
    path = tmp_path / "golden.jsonl"
    path.write_text(
        '{"id":"a","question":"q","expected_post_ids":["p"],'
        '"expected_route":"search","expected_citation":"yes"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid expected_route"):
        load_golden(path)


def test_as_dict_can_include_truncated_snippet():
    chunk = _chunk("p1", score=0.9)
    chunk.text = "a" * 300
    report = evaluate(
        _Vectors({"q": [chunk]}),
        [GoldenItem(id="a", question="q", expected_post_ids=("p1",))],
    )

    seeded = report.as_dict()
    with_snippet = report.as_dict(include_snippets=True)

    assert "snippet" not in seeded["items"][0]["retrieved"][0]
    assert len(with_snippet["items"][0]["retrieved"][0]["snippet"]) == 160

def test_project_golden_set_has_expected_domains():
    path = (
        Path(__file__).resolve().parents[1]
        / "evals"
        / "retrieval_golden.jsonl"
    )
    by_id = {item.id: item for item in load_golden(path)}

    assert by_id["redis-aof"].expected_domain == "redis"
    assert by_id["mysql-acid"].expected_domain == "mysql"
    assert by_id["leetcode-lru"].expected_domain == "leetcode"
    assert by_id["first-post"].expected_domain == "other"
    assert by_id["greeting-hello"].expected_domain == "none"
    assert by_id["boundary-hello-world-mysql"].expected_domain == "mysql"
    assert by_id["boundary-redis-hello"].expected_domain == "redis"
    assert by_id["out-of-scope-weather"].expected_domain == "none"


def test_load_golden_rejects_invalid_domain(tmp_path: Path):
    path = tmp_path / "golden.jsonl"
    path.write_text(
        '{"id":"a","question":"q","expected_post_ids":["p"],'
        '"expected_domain":"sqlite"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid expected_domain"):
        load_golden(path)


def test_summary_and_threshold_scan_include_route_and_domain_metrics():
    chunk = _chunk("p1", score=0.8)
    chunk.metadata = {"category": "mysql"}
    items = [
        GoldenItem(
            id="mysql",
            question="MySQL 事务隔离级别",
            expected_post_ids=("p1",),
            category="section",
            expected_domain="mysql",
        ),
        GoldenItem(
            id="hello",
            question="hello",
            answerable=False,
            category="greeting",
            expected_route="direct",
            expected_domain="none",
        ),
        GoldenItem(
            id="weather",
            question="今天北京天气怎么样？",
            answerable=False,
            category="out_of_scope",
            expected_route="refuse",
            expected_domain="none",
        ),
    ]
    report = evaluate(
        _Vectors({"MySQL 事务隔离级别": [chunk]}),
        items,
        top_k=4,
    )

    summary = report.summary()
    assert summary["route_accuracy"] == 1.0
    assert summary["domain_accuracy"] == 1.0
    assert summary["domain_items"] == 1
    assert summary["cross_domain_leakage"] == 0.0
    assert summary["greeting_bypass_rate"] == 1.0
    assert summary["false_refusal_rate"] == 0.0
    assert summary["false_answer_rate"] == 0.0
    assert summary["no_answer_accuracy"] == 1.0

    scan = report.threshold_scan([0.5, 0.9])
    assert scan[0]["rag_recall@4"] == 1.0
    assert scan[0]["rag_false_refusal_rate"] == 0.0
    assert scan[1]["rag_recall@4"] == 0.0
    assert scan[1]["rag_false_refusal_rate"] == 1.0

    payload = report.as_dict(retrieval_min_score=0.9)
    assert payload["items"][0]["expectedDomain"] == "mysql"
    assert payload["items"][0]["predictedRoute"] == "rag"
    assert payload["items"][0]["predictedDomain"] == "mysql"
    assert payload["metrics"]["retrieval_min_score"] == 0.9


def test_cross_domain_leakage_counts_mismatched_categorized_chunks():
    wrong = _chunk("p2", score=0.8)
    wrong.metadata = {"category": "redis"}
    right = _chunk("p1", score=0.7)
    right.metadata = {"category": "mysql"}
    report = evaluate(
        _Vectors({"MySQL 事务": [wrong, right]}),
        [
            GoldenItem(
                id="mysql",
                question="MySQL 事务",
                expected_post_ids=("p1",),
                expected_domain="mysql",
            )
        ],
        top_k=4,
    )

    assert report.summary()["cross_domain_leakage"] == 0.5
