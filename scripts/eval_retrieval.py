from __future__ import annotations

import argparse
import inspect
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.clients.embeddings import build_embedding_provider
from app.core.config import get_settings
from app.rag.chunking import chunk_markdown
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


def _print_summary(report: EvalReport, retrieval_min_score: float | None = None) -> None:
    metrics = report.summary(retrieval_min_score=retrieval_min_score)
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
    print(
        f"route_accuracy={_fmt(metrics['route_accuracy'])} "
        f"domain_accuracy={_fmt(metrics['domain_accuracy'])} (n={metrics['domain_items']}) "
        f"cross_domain_leakage={_fmt(metrics['cross_domain_leakage'])} "
        f"(chunks={metrics['categorized_chunks']})"
    )
    print(
        f"greeting_bypass_rate={_fmt(metrics['greeting_bypass_rate'])} "
        f"(n={metrics['greeting_items']}) "
        f"false_refusal_rate={_fmt(metrics['false_refusal_rate'])} "
        f"false_answer_rate={_fmt(metrics['false_answer_rate'])} "
        f"no_answer_accuracy={_fmt(metrics['no_answer_accuracy'])} "
        f"threshold={_fmt(retrieval_min_score)}"
    )
    for key, label in (
        ("score_answerable", "score(answerable)"),
        ("score_unanswerable", "score(unanswerable)"),
        ("top1_top2_gap", "top1_top2_gap(answerable)"),
    ):
        stats = metrics[key]
        print(
            f"{label}: n={stats['n']} mean={_fmt(stats['mean'])} "
            f"p50={_fmt(stats.get('p50'))} p90={_fmt(stats.get('p90'))} "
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
        top1 = result.chunks[0] if result.chunks else None
        top1_post = top1.post_id if top1 else "-"
        print(
            f"[{status}] id={result.item.id} route={result.item.expected_route} "
            f"pred_route={result.predicted_route} domain={result.item.expected_domain} "
            f"pred_domain={result.predicted_domain} "
            f"category={result.item.category or '-'} rank={rank} "
            f"top1={_fmt(result.top1_score)} top1_post={top1_post} section={section} "
            f"expected={'|'.join(result.item.expected_post_ids) or '-'} "
            f"q={result.item.question}"
        )


def _md(value: object) -> str:
    if value is None:
        return "-"
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _stat_text(stats: dict) -> str:
    return (
        f"n={stats.get('n')} mean={_fmt(stats.get('mean'))} "
        f"p50={_fmt(stats.get('p50'))} p90={_fmt(stats.get('p90'))} "
        f"min={_fmt(stats.get('min'))} max={_fmt(stats.get('max'))}"
    )


def _build_config(settings, report: EvalReport, golden_path: str) -> dict:
    try:
        chunk_params = inspect.signature(chunk_markdown).parameters
        chunk_defaults = {
            name: param.default
            for name, param in chunk_params.items()
            if param.default is not inspect.Parameter.empty
        }
    except (TypeError, ValueError):
        chunk_defaults = {}
    metadata_keys = sorted(
        {
            key
            for result in report.results
            for chunk in result.chunks
            for key in ((chunk.metadata or {}) if isinstance(chunk.metadata, dict) else {})
        }
    )
    return {
        "golden": str(Path(golden_path).resolve()),
        "vector_backend": settings.vector_backend,
        "index_name": settings.index_name,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "embedding_dim": settings.embedding_dim,
        "top_k": settings.top_k,
        "max_context_chunks": settings.max_context_chunks,
        "rewrite_enabled": settings.rewrite_enabled,
        "retrieval_min_score": settings.retrieval_min_score,
        "grader_enabled": settings.grader_enabled,
        "category_filter_enabled": settings.category_filter_enabled,
        "short_query_rewrite_enabled": settings.short_query_rewrite_enabled,
        "max_rewrite_retries": settings.max_rewrite_retries,
        "threshold": (
            settings.retrieval_min_score
            if settings.retrieval_min_score is not None
            else "未配置（无过滤）"
        ),
        "score_semantics": "cosine similarity（越大越相关；Redis distance = 1 - score）",
        "chunk_defaults": chunk_defaults,
        "metadata_keys_observed": metadata_keys,
    }


def _render_markdown(
    report: EvalReport,
    payload: dict,
    config: dict,
    include_snippets: bool,
) -> str:
    metrics = payload["metrics"]
    lines: list[str] = [
        "# RAG T0 Baseline Report",
        "",
        f"- generatedAt: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- golden: `{_md(config['golden'])}`",
        "",
        "## Configuration",
        "",
        "| key | value |",
        "| --- | --- |",
    ]
    for key, value in config.items():
        if key == "chunk_defaults":
            text = ", ".join(f"{k}={v}" for k, v in value.items())
        elif key == "metadata_keys_observed":
            text = ", ".join(value) if value else "(none)"
        else:
            text = value
        lines.append(f"| {_md(key)} | {_md(text)} |")

    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"- items: {metrics['items']} "
            f"(answerable={metrics['answerable']}, unanswerable={metrics['unanswerable']})",
            f"- hit@1: {_fmt(metrics['hit@1'])}",
            f"- hit@{report.top_k}: {_fmt(metrics.get(f'hit@{report.top_k}'))}",
            f"- recall@{report.top_k}: {_fmt(metrics.get(f'recall@{report.top_k}'))}",
            f"- mrr: {_fmt(metrics['mrr'])}",
            f"- section_hit: {_fmt(metrics['section_hit'])} (n={metrics['section_items']})",
            f"- score(answerable): {_stat_text(metrics['score_answerable'])}",
            f"- score(unanswerable): {_stat_text(metrics['score_unanswerable'])}",
            f"- top1-top2 gap: {_stat_text(metrics['top1_top2_gap'])}",
            f"- route accuracy: {_fmt(metrics.get('route_accuracy'))}",
            f"- domain accuracy: {_fmt(metrics.get('domain_accuracy'))} "
            f"(n={metrics.get('domain_items', 0)})",
            f"- cross-domain leakage: {_fmt(metrics.get('cross_domain_leakage'))} "
            f"(categorized chunks={metrics.get('categorized_chunks', 0)})",
            f"- greeting bypass rate: {_fmt(metrics.get('greeting_bypass_rate'))} "
            f"(n={metrics.get('greeting_items', 0)})",
            f"- false refusal rate: {_fmt(metrics.get('false_refusal_rate'))}",
            f"- false answer rate: {_fmt(metrics.get('false_answer_rate'))}",
            f"- no-answer accuracy: {_fmt(metrics.get('no_answer_accuracy'))}",
            "",
            "### By expected route",
            "",
            "| route | items | score top1 |",
            "| --- | ---: | --- |",
        ]
    )
    for route in ("rag", "direct", "refuse"):
        lines.append(
            f"| {route} | {metrics['route_counts'].get(route, 0)} | "
            f"{_stat_text(metrics['score_by_route'].get(route, {}))} |"
        )

    lines.extend(
        [
            "",
            "### By category",
            "",
            "| category | score top1 |",
            "| --- | --- |",
        ]
    )
    for category, stats in metrics.get("score_by_category", {}).items():
        lines.append(f"| {_md(category)} | {_stat_text(stats)} |")

    scan = payload.get("thresholdScan") or []
    if scan:
        lines.extend(
            [
                "",
                "### Threshold scan",
                "",
                "| threshold | rag hit@1 | rag hit@k | rag recall@k | rag false refusal | refuse false answer | no-answer accuracy |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in scan:
            lines.append(
                f"| {_fmt(row.get('threshold'))} | "
                f"{_fmt(row.get('rag_hit@1'))} | "
                f"{_fmt(row.get(f'rag_hit@{report.top_k}'))} | "
                f"{_fmt(row.get(f'rag_recall@{report.top_k}'))} | "
                f"{_fmt(row.get('rag_false_refusal_rate'))} | "
                f"{_fmt(row.get('refuse_false_answer_rate'))} | "
                f"{_fmt(row.get('no_answer_accuracy'))} |"
            )

    focus_categories = {"greeting", "boundary", "out_of_scope", "unanswerable", "general"}
    focus = [item for item in payload["items"] if item["category"] in focus_categories]
    if focus:
        lines.extend(
            [
                "",
                "## Greeting / boundary / unanswerable top1",
                "",
                "| id | category | question | expectedRoute | predictedRoute | expectedDomain | predictedDomain | top1PostId | top1Title | score |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: |",
            ]
        )
        for item in focus:
            lines.append(
                f"| {_md(item['id'])} | {_md(item['category'])} | "
                f"{_md(item['question'])} | {_md(item['expectedRoute'])} | "
                f"{_md(item.get('predictedRoute'))} | {_md(item.get('expectedDomain'))} | "
                f"{_md(item.get('predictedDomain'))} | "
                f"{_md(item.get('top1PostId'))} | {_md(item.get('top1Title'))} | "
                f"{_fmt(item.get('top1Score'))} |"
            )

    lines.extend(["", "## Per-query detail", ""])
    for item in payload["items"]:
        lines.extend(
            [
                f"### {_md(item['id'])} — {_md(item['question'])}",
                "",
                f"- expectedRoute: `{_md(item.get('expectedRoute'))}` "
                f"| predictedRoute: `{_md(item.get('predictedRoute'))}` "
                f"| expectedDomain: `{_md(item.get('expectedDomain'))}` "
                f"| predictedDomain: `{_md(item.get('predictedDomain'))}` "
                f"| category: `{_md(item.get('category'))}` "
                f"| answerable: `{item['answerable']}` "
                f"| expectedCitation: `{_md(item.get('expectedCitation'))}`",
                f"- expectedPostIds: `{_md(','.join(item.get('expectedPostIds') or []))}` "
                f"| expectedSections: `{_md(','.join(item.get('expectedSections') or []))}`",
                f"- rank: `{_md(item.get('rank'))}` "
                f"| hit: `{item.get('hit')}` "
                f"| sectionHit: `{_md(item.get('sectionHit'))}` "
                f"| top1: `{_fmt(item.get('top1Score'))}`",
                "",
            ]
        )
        rows = item.get("retrieved") or []
        if not rows:
            lines.extend(["_（没有召回结果）_", ""])
            continue
        if include_snippets:
            lines.extend(
                [
                    "| rank | score | postId | title | category | section | anchor | snippet |",
                    "| ---: | ---: | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for chunk in rows:
                lines.append(
                    f"| {chunk['rank']} | {_fmt(chunk['score'])} | "
                    f"{_md(chunk.get('postId'))} | {_md(chunk.get('title'))} | "
                    f"{_md(chunk.get('category'))} | {_md(chunk.get('section'))} | "
                    f"{_md(chunk.get('anchor'))} | {_md(chunk.get('snippet'))} |"
                )
        else:
            lines.extend(
                [
                    "| rank | score | postId | title | category | section | anchor |",
                    "| ---: | ---: | --- | --- | --- | --- | --- |",
                ]
            )
            for chunk in rows:
                lines.append(
                    f"| {chunk['rank']} | {_fmt(chunk['score'])} | "
                    f"{_md(chunk.get('postId'))} | {_md(chunk.get('title'))} | "
                    f"{_md(chunk.get('category'))} | {_md(chunk.get('section'))} | "
                    f"{_md(chunk.get('anchor'))} |"
                )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _write_report(
    path: str,
    report: EvalReport,
    payload: dict,
    config: dict,
    include_snippets: bool,
) -> bool:
    try:
        report_path = Path(path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            _render_markdown(report, payload, config, include_snippets),
            encoding="utf-8",
        )
        return True
    except OSError as exc:
        print(
            f"report write failed: {type(exc).__name__}: {exc} "
            "(use --user 0 with docker compose run or write to a writable path)",
            file=sys.stderr,
        )
        return False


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
        "--include-snippets",
        action="store_true",
        help="include truncated chunk text in local reports (never service logs)",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="write a local markdown baseline report to this path",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="citation precision/recall (requires Phase 2 citation fields)",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="override RETRIEVAL_MIN_SCORE for threshold-aware metrics",
    )
    parser.add_argument(
        "--scan-thresholds",
        default=None,
        help="comma-separated cosine thresholds to scan, e.g. 0.45,0.50,0.55",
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
    if args.min_score is not None:
        updates["retrieval_min_score"] = args.min_score
    scan_values: list[float] = []
    if args.scan_thresholds:
        try:
            scan_values = [
                float(part.strip())
                for part in args.scan_thresholds.split(",")
                if part.strip()
            ]
        except ValueError:
            print("invalid --scan-thresholds; expected comma-separated floats", file=sys.stderr)
            return 2
        if not scan_values:
            print("--scan-thresholds is empty", file=sys.stderr)
            return 2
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

    threshold_scan = report.threshold_scan(scan_values) if scan_values else []
    if args.json:
        payload = {
            "backend": settings.vector_backend,
            "index": settings.index_name,
            "golden": str(Path(args.golden).resolve()),
            **report.as_dict(
                include_snippets=args.include_snippets,
                retrieval_min_score=settings.retrieval_min_score,
            ),
            "thresholdScan": threshold_scan,
        }
        if args.report:
            config = _build_config(settings, report, args.golden)
            if not _write_report(
                args.report, report, payload, config, args.include_snippets
            ):
                return 2
            print(f"report written: {args.report}", file=sys.stderr)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(
        f"golden={Path(args.golden).resolve()} backend={settings.vector_backend} "
        f"index={settings.index_name} top_k={report.top_k} "
        f"min_score={_fmt(settings.retrieval_min_score)}"
    )
    _print_summary(report, settings.retrieval_min_score)
    if threshold_scan:
        print("threshold_scan:")
        for row in threshold_scan:
            print(
                f"  t={_fmt(row['threshold'])} "
                f"rag_hit@1={_fmt(row['rag_hit@1'])} "
                f"rag_hit@{report.top_k}={_fmt(row[f'rag_hit@{report.top_k}'])} "
                f"rag_recall@{report.top_k}={_fmt(row[f'rag_recall@{report.top_k}'])} "
                f"rag_false_refusal={_fmt(row['rag_false_refusal_rate'])} "
                f"refuse_false_answer={_fmt(row['refuse_false_answer_rate'])} "
                f"no_answer_acc={_fmt(row['no_answer_accuracy'])}"
            )
    if not args.summary:
        _print_items(report)
    if args.report:
        payload = {
            "backend": settings.vector_backend,
            "index": settings.index_name,
            "golden": str(Path(args.golden).resolve()),
            **report.as_dict(
                include_snippets=args.include_snippets,
                retrieval_min_score=settings.retrieval_min_score,
            ),
            "thresholdScan": threshold_scan,
        }
        config = _build_config(settings, report, args.golden)
        if not _write_report(
            args.report, report, payload, config, args.include_snippets
        ):
            return 2
        print(f"report written: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())