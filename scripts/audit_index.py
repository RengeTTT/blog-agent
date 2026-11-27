from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.clients.embeddings import build_embedding_provider
from app.core.config import get_settings
from app.rag.index_audit import audit_index
from app.repositories.vector_repository import build_vector_repository


def _print_list(label: str, values: tuple[str, ...], limit: int = 5) -> None:
    if not values:
        return
    sample = ", ".join(values[:limit])
    suffix = " ..." if len(values) > limit else ""
    print(f"  {label}: {sample}{suffix}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only Redis Vector index audit (stale/orphan/metadata)."
    )
    parser.add_argument("--backend", choices=["memory", "redis"], default=None)
    parser.add_argument("--index-name", default=None)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

    settings = get_settings()
    updates: dict = {}
    if args.backend:
        updates["vector_backend"] = args.backend
    if args.index_name:
        updates["index_name"] = args.index_name
    if updates:
        settings = settings.model_copy(update=updates)

    try:
        embeddings = build_embedding_provider(settings)
        vectors = build_vector_repository(settings, embeddings)
        if settings.vector_backend == "redis" and not vectors.ready():
            print(
                "redis backend is not ready (check REDIS_VECTOR_URL and FT._LIST)",
                file=sys.stderr,
            )
            return 2
        report = audit_index(
            vectors,
            backend=settings.vector_backend,
            index_name=settings.index_name,
        )
    except Exception as exc:
        print(f"audit failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
        return 0 if report.ok else 1

    print(
        f"index={report.index_name} backend={report.backend} chunks={report.chunks} "
        f"tracked_docs={report.tracked_docs} hashed_docs={report.hashed_docs}"
    )
    print(
        f"orphan_chunks={len(report.orphan_chunks)} "
        f"dangling_docs={len(report.dangling_docs)} "
        f"docs_without_hash={len(report.docs_without_hash)} "
        f"hashes_without_doc={len(report.hashes_without_doc)}"
    )
    print(
        f"stale_chunks={len(report.stale_chunks)} "
        f"chunks_missing_hash={len(report.chunks_missing_hash)} "
        f"broken_doc_id_chunks={len(report.broken_doc_id_chunks)} "
        f"empty_post_id_chunks={len(report.empty_post_id_chunks)} "
        f"duplicate_node_ids={len(report.duplicate_node_ids)}"
    )
    print(
        f"chunks_without_anchor={report.chunks_without_anchor} "
        "(informational until Phase 2)"
    )
    _print_list("orphan_chunks", report.orphan_chunks)
    _print_list("dangling_docs", report.dangling_docs)
    _print_list("docs_without_hash", report.docs_without_hash)
    _print_list("hashes_without_doc", report.hashes_without_doc)
    _print_list("stale_chunks", report.stale_chunks)
    _print_list("chunks_missing_hash", report.chunks_missing_hash)
    _print_list("broken_doc_id_chunks", report.broken_doc_id_chunks)
    _print_list("empty_post_id_chunks", report.empty_post_id_chunks)
    _print_list("duplicate_node_ids", report.duplicate_node_ids)
    print("OK" if report.ok else "WARN")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())