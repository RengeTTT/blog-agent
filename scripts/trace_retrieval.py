from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.clients.embeddings import build_embedding_provider
from app.clients.llm import FakeLLM
from app.core.config import get_settings
from app.graph.rag_graph import RAGGraph
from app.repositories.vector_repository import build_vector_repository


def _truncate(text: str, limit: int = 120) -> str:
    compact = " ".join(str(text or "").split())
    return compact if len(compact) <= limit else compact[:limit] + "…"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only retrieval trace for one question (no HTTP, no writes)."
    )
    parser.add_argument("question", help="question to retrieve for")
    parser.add_argument("--backend", choices=["memory", "redis"], default=None)
    parser.add_argument("--index-name", default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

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
        graph = RAGGraph(
            vectors,
            FakeLLM(),
            top_k=settings.top_k,
            max_context_chunks=settings.max_context_chunks,
            rewrite_enabled=settings.rewrite_enabled,
            retrieval_min_score=settings.retrieval_min_score,
            grader_enabled=settings.grader_enabled,
            category_filter_enabled=settings.category_filter_enabled,
            short_query_rewrite_enabled=settings.short_query_rewrite_enabled,
            max_rewrite_retries=settings.max_rewrite_retries,
        )
        trace = graph.retrieve_with_trace(args.question)
    except Exception as exc:
        print(f"trace failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if settings.vector_backend == "memory" and not trace.contexts:
        print(
            "warning: memory backend is empty; use --backend redis for the real index",
            file=sys.stderr,
        )

    rows = [
        {
            "rank": rank,
            "score": round(float(chunk.score), 6),
            "post_id": chunk.post_id,
            "title": chunk.title,
            "section": chunk.section,
            "anchor": chunk.anchor,
            "node_id": chunk.node_id,
            "url": chunk.url,
            "snippet": _truncate(chunk.text),
        }
        for rank, chunk in enumerate(trace.contexts, 1)
    ]
    payload = {
        "backend": settings.vector_backend,
        "index": settings.index_name,
        "topK": trace.top_k,
        "elapsedMs": trace.elapsed_ms,
        "skipped": trace.skipped,
        "route": trace.route,
        "domain": trace.domain or "unknown",
        "noAnswer": trace.no_answer,
        "graderVerdict": trace.grader_verdict,
        "routerFallback": trace.router_fallback,
        "offlineRouter": "fallback-rule",
        "query": trace.search_query,
        "hits": rows,
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(
        f"backend={settings.vector_backend} index={settings.index_name} "
        f"top_k={trace.top_k} elapsed_ms={trace.elapsed_ms} "
        f"skipped={str(trace.skipped).lower()} hits={len(rows)}"
    )
    print(
        f"route={trace.route} domain={trace.domain or 'unknown'} "
        f"no_answer={str(trace.no_answer).lower()} "
        f"grader={trace.grader_verdict} fallback={str(trace.router_fallback).lower()} "
        "router=offline-fallback"
    )
    print(f"query={trace.search_query}")
    if not rows:
        print("no hits")
        return 0
    for row in rows:
        print(
            f"#{row['rank']} score={row['score']:.6f} post={row['post_id']} "
            f"section={row['section'] or '-'} anchor={row['anchor'] or '-'} "
            f"node={row['node_id']}"
        )
        print(f"   title={row['title']}")
        url = row["url"] + (f"#{row['anchor']}" if row["anchor"] else "")
        print(f"   url={url}")
        print(f"   snippet={row['snippet']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())