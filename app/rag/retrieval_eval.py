from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from app.repositories.vector_repository import VectorRepository
from app.schemas.documents import RetrievedChunk


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    answerable: bool = True
    expected_post_ids: tuple[str, ...] = ()
    expected_sections: tuple[str, ...] = ()
    category: str = ""
    note: str = ""
    expected_route: str = ""
    expected_citation: bool | None = None
    tier: str = ""

    def __post_init__(self) -> None:
        route = (self.expected_route or "").strip().lower()
        if not route:
            route = _default_route(self.answerable, self.category)
        if route not in ROUTES:
            raise ValueError(f"invalid expected_route: {route}")
        object.__setattr__(self, "expected_route", route)


ROUTES = ("rag", "direct", "refuse")


def _default_route(answerable: bool, category: str) -> str:
    if answerable:
        return "rag"
    if (category or "").strip().lower() in ("general", "greeting"):
        return "direct"
    return "refuse"


@dataclass(frozen=True)
class ItemResult:
    item: GoldenItem
    chunks: tuple[RetrievedChunk, ...]
    rank: int | None
    section_hit: bool | None
    top1_score: float | None
    top2_score: float | None

    @property
    def hit(self) -> bool:
        return self.rank is not None


def load_golden(path: str | Path) -> list[GoldenItem]:
    source = Path(path)
    items: list[GoldenItem] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{lineno}: invalid JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{source}:{lineno}: expected a JSON object")

        item_id = str(payload.get("id") or "").strip()
        question = str(payload.get("question") or "").strip()
        if not item_id or not question:
            raise ValueError(f"{source}:{lineno}: id and question are required")
        if item_id in seen:
            raise ValueError(f"{source}:{lineno}: duplicate id {item_id}")
        seen.add(item_id)

        expected_posts = tuple(
            str(value).strip()
            for value in payload.get("expected_post_ids") or []
            if str(value).strip()
        )
        expected_sections = tuple(
            str(value).strip()
            for value in payload.get("expected_sections") or []
            if str(value).strip()
        )
        answerable = bool(payload.get("answerable", True))
        if answerable and not expected_posts:
            raise ValueError(
                f"{source}:{lineno}: answerable item needs expected_post_ids"
            )
        if not answerable and expected_posts:
            raise ValueError(
                f"{source}:{lineno}: unanswerable item cannot set expected_post_ids"
            )
        if expected_sections and not expected_posts:
            raise ValueError(
                f"{source}:{lineno}: expected_sections needs expected_post_ids"
            )

        category = str(payload.get("category") or "")
        route = str(payload.get("expected_route") or "").strip().lower()
        if route and route not in ROUTES:
            raise ValueError(
                f"{source}:{lineno}: invalid expected_route {route!r}; "
                f"expected one of {ROUTES}"
            )
        citation = payload.get("expected_citation")
        if citation is not None and not isinstance(citation, bool):
            raise ValueError(
                f"{source}:{lineno}: expected_citation must be boolean"
            )

        items.append(
            GoldenItem(
                id=item_id,
                question=question,
                answerable=answerable,
                expected_post_ids=expected_posts,
                expected_sections=expected_sections,
                category=category,
                note=str(payload.get("note") or ""),
                expected_route=route,
                expected_citation=citation,
                tier=str(payload.get("tier") or ""),
            )
        )
    if not items:
        raise ValueError(f"{source}: golden set is empty")
    return items


def _rank(chunks: tuple[RetrievedChunk, ...], expected_post_ids: set[str]) -> int | None:
    for rank, chunk in enumerate(chunks, 1):
        if chunk.post_id in expected_post_ids:
            return rank
    return None


def _section_hit(
    chunks: tuple[RetrievedChunk, ...],
    expected_post_ids: set[str],
    expected_sections: set[str],
) -> bool | None:
    if not expected_sections:
        return None
    folded = {section.strip().casefold() for section in expected_sections}
    return any(
        chunk.post_id in expected_post_ids
        and chunk.section.strip().casefold() in folded
        for chunk in chunks
    )


def evaluate(
    vectors: VectorRepository,
    items: list[GoldenItem],
    top_k: int = 6,
) -> "EvalReport":
    results: list[ItemResult] = []
    for item in items:
        chunks = tuple(vectors.retrieve(item.question, top_k))
        expected_posts = set(item.expected_post_ids)
        results.append(
            ItemResult(
                item=item,
                chunks=chunks,
                rank=_rank(chunks, expected_posts),
                section_hit=_section_hit(
                    chunks,
                    expected_posts,
                    set(item.expected_sections),
                ),
                top1_score=chunks[0].score if chunks else None,
                top2_score=chunks[1].score if len(chunks) > 1 else None,
            )
        )
    return EvalReport(top_k=max(1, top_k), results=tuple(results))


def _percentile(sorted_values: list[float], p: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * p
    lower = int(pos)
    upper = min(lower + 1, len(sorted_values) - 1)
    if lower == upper:
        return sorted_values[lower]
    weight = pos - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight


def _score_stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "min": None, "max": None, "p50": None, "p90": None}
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": round(mean(values), 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
        "p50": round(_percentile(ordered, 0.5) or 0.0, 4),
        "p90": round(_percentile(ordered, 0.9) or 0.0, 4),
    }


@dataclass(frozen=True)
class EvalReport:
    top_k: int
    results: tuple[ItemResult, ...]

    def summary(self) -> dict:
        answerable = [result for result in self.results if result.item.answerable]
        unanswerable = [result for result in self.results if not result.item.answerable]
        section_results = [
            result for result in answerable if result.section_hit is not None
        ]

        def rate(values: list[float]) -> float | None:
            return round(mean(values), 4) if values else None

        hit1 = rate([1.0 if result.rank == 1 else 0.0 for result in answerable])
        hitk = rate([1.0 if result.hit else 0.0 for result in answerable])
        recall = rate(
            [
                len(
                    {chunk.post_id for chunk in result.chunks if chunk.post_id}
                    & set(result.item.expected_post_ids)
                )
                / len(set(result.item.expected_post_ids))
                for result in answerable
            ]
        )
        mrr = rate(
            [1.0 / result.rank if result.rank else 0.0 for result in answerable]
        )
        section_hit = rate(
            [1.0 if result.section_hit else 0.0 for result in section_results]
        )
        answerable_scores = [
            result.top1_score
            for result in answerable
            if result.top1_score is not None
        ]
        unanswerable_scores = [
            result.top1_score
            for result in unanswerable
            if result.top1_score is not None
        ]
        gaps = [
            result.top1_score - result.top2_score
            for result in answerable
            if result.top1_score is not None and result.top2_score is not None
        ]
        route_counts = {
            route: sum(1 for result in self.results if result.item.expected_route == route)
            for route in ROUTES
        }
        score_by_route = {
            route: _score_stats(
                [
                    result.top1_score
                    for result in self.results
                    if result.item.expected_route == route
                    and result.top1_score is not None
                ]
            )
            for route in ROUTES
        }
        category_names = sorted(
            {result.item.category or "uncategorized" for result in self.results}
        )
        score_by_category = {
            category: _score_stats(
                [
                    result.top1_score
                    for result in self.results
                    if (result.item.category or "uncategorized") == category
                    and result.top1_score is not None
                ]
            )
            for category in category_names
        }

        return {
            "items": len(self.results),
            "answerable": len(answerable),
            "unanswerable": len(unanswerable),
            "hit@1": hit1,
            f"hit@{self.top_k}": hitk,
            f"recall@{self.top_k}": recall,
            "mrr": mrr,
            "section_hit": section_hit,
            "section_items": len(section_results),
            "score_answerable": _score_stats(answerable_scores),
            "score_unanswerable": _score_stats(unanswerable_scores),
            "top1_top2_gap": _score_stats(gaps),
            "route_counts": route_counts,
            "score_by_route": score_by_route,
            "score_by_category": score_by_category,
        }

    def as_dict(self, include_snippets: bool = False) -> dict:
        results = []
        for result in self.results:
            top = result.chunks[0] if result.chunks else None
            row = {
                "id": result.item.id,
                "question": result.item.question,
                "answerable": result.item.answerable,
                "category": result.item.category,
                "expectedRoute": result.item.expected_route,
                "expectedCitation": result.item.expected_citation,
                "tier": result.item.tier,
                "expectedPostIds": list(result.item.expected_post_ids),
                "expectedSections": list(result.item.expected_sections),
                "rank": result.rank,
                "hit": result.hit,
                "sectionHit": result.section_hit,
                "top1Score": result.top1_score,
                "top1PostId": top.post_id if top else None,
                "top1Title": top.title if top else None,
                "top2Score": result.top2_score,
                "retrieved": [],
            }
            for rank, chunk in enumerate(result.chunks, 1):
                meta = chunk.metadata if isinstance(chunk.metadata, dict) else {}
                entry = {
                    "rank": rank,
                    "postId": chunk.post_id,
                    "title": chunk.title,
                    "category": meta.get("category") or "",
                    "score": round(float(chunk.score), 6),
                    "section": chunk.section,
                    "anchor": chunk.anchor,
                    "nodeId": chunk.node_id,
                }
                if include_snippets:
                    entry["snippet"] = " ".join(str(chunk.text or "").split())[:160]
                row["retrieved"].append(entry)
            results.append(row)
        return {
            "topK": self.top_k,
            "metrics": self.summary(),
            "items": results,
        }