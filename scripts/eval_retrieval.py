from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.clients.embeddings import build_embedding_provider
from app.core.config import get_settings
from app.rag.retrieval_eval import EvalReport, evaluate, load_golden
from app.repositories.blog_repository import BlogRepository
from app.repositories.vector_repository import build_vector_repository
from app.services.ingestion_service import IngestionService

DEFAULT_GOLDEN = Path(__file__).resolve().parents[1] / "evals" / "retrieval_golden.jsonl"


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _print_summary(report: EvalReport) -> None:
    metrics = report.summary()
    hit_at_k = metrics[f"hit@{report.top_k}"]
    recall_at_k = metrics[f"recall@{report.top_k}"]
    print(
        f"items={metrics['items']} answerable={metrics['answerable']} "
        f"unanswerable={metrics['unanswerable']}"
    )
    print(
        f"hit@1={_fmt(metrics['hit@1'])} hit@{report.top_k}={_fmt(hit_at_k)} "
        f"recall@{report.top_k}={_fmt(recall_at_k)} "
        f"mrr={_fmt(metrics['mrr'])} section_hit={_fmt(metrics['section_hit'])} "
        f"(n={metrics['section_items']})"
    )
    for key, label in (
        ("score_answerable", "score(answerable)"),
        ("score_unanswerable", "score(unanswerable)"),
        ("top1_top2_gap", "top1_top2_gap(answerable)"),
    ):
        stats = metrics[key]
        print(
            f"{label}: n={stats['n']} mean={_fmt(stats['mean'])} "
            f"min={_fmt(stats['min'])} max={_fmt(stats['max'])}"
        )


def _print_items(report: EvalReport) -> None:
    for result in report.results:
        if not result.item.answerable:
            status = "n/a "
        else:
            status = "hit " if result.hit else "miss"
        rank = "-" if result.rank is None else str(result.rank)
        section = "-"
        if result.item.expected_sections:
            section = "hit" if result.section_hit else "miss"
        print(
            f"[{status}] id={result.item.id} rank={rank} "
            f"top1={_fmt(result.top1_score)} section={section} "
            f"expected={'|'.join(result.item.expected_post_ids) or '-'} "
            f"q={result.item.question}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only golden-set retrieval evaluation (no HTTP, no writes)."
    )
    parser.add_argument("--backend", choices=["memory", "redis"], default=None)
    parser.add_argument("--index-name", default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--golden", default=str(DEFAULT_GOLDEN))
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--summary", action="store_true", help="omit per-item rows")
    parser.add_argument(
        "--generate",
        action="store_true",
        help="citation precision/recall (requires Phase 2 citation fields)",
    )
    args = parser.parse_args()

    if args.generate:
        print(
            "--generate needs citation precision/recall, which depends on the "
            "Phase 2 citation section/snippet work; not available in Phase 1",
            file=sys.stderr,
        )
        return 2

    try:
        items = load_golden(args.golden)
    except (OSError, ValueError) as exc:
        print(f"golden set error: {exc}", file=sys.stderr)
        return 2

    settings = get_settings()
    updates: dict = {}
    if args.backend:
        updates["vector_backend"] = args.backend
    if args.index_name:
        updates["index_name"] = args.index_name
    if args.top_k:
        updates["top_k"] = args.top_k
    if updates:
        settings = settings.model_copy(update=updates)

    try:
        embeddings = build_embedding_provider(settings)
        vectors = build_vector_repository(settings, embeddings)
        if settings.vector_backend == "redis" and not vectors.ready():
            print(
                "redis backend is not ready (check REDIS_VECTOR_URL, FT._LIST "
                "and embedding configuration)",
                file=sys.stderr,
            )
            return 2
        if settings.vector_backend == "memory":
            if settings.embedding_provider == "fake":
                print(
                    "warning: EMBEDDING_PROVIDER=fake; scores are not meaningful",
                    file=sys.stderr,
                )
            blog = BlogRepository(
                settings.blog_api_base,
                timeout=settings.blog_timeout_seconds,
                page_size=settings.blog_page_size,
            )
            stats = IngestionService(blog, vectors, embeddings).run(full=False)
            print(
                f"memory ingest: scanned={stats.scanned} indexed={stats.indexed} "
                f"skipped={stats.skipped} chunks={stats.chunks}",
                file=sys.stderr,
            )
        report = evaluate(vectors, items, top_k=settings.top_k)
    except Exception as exc:
        print(f"evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        payload = {
            "backend": settings.vector_backend,
            "index": settings.index_name,
            "golden": str(Path(args.golden).resolve()),
            **report.as_dict(),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(
        f"golden={Path(args.golden).resolve()} backend={settings.vector_backend} "
        f"index={settings.index_name} top_k={report.top_k}"
    )
    _print_summary(report)
    if not args.summary:
        _print_items(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())