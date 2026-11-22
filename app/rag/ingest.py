from __future__ import annotations

import argparse

from app.clients.embeddings import build_embedding_provider
from app.core.config import get_settings
from app.repositories.blog_repository import BlogRepository
from app.repositories.vector_repository import build_vector_repository
from app.services.ingestion_service import IngestionService


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest published blog posts into Redis Vector")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_true", help="delete known docs and rebuild")
    group.add_argument("--incremental", action="store_true", help="only changed posts (default)")
    args = parser.parse_args()

    settings = get_settings()
    embeddings = build_embedding_provider(settings)
    vectors = build_vector_repository(settings, embeddings)
    blog = BlogRepository(
        settings.blog_api_base,
        timeout=settings.blog_timeout_seconds,
        page_size=settings.blog_page_size,
    )
    stats = IngestionService(blog, vectors, embeddings).run(full=args.full)
    print(
        f"scanned={stats.scanned} indexed={stats.indexed} skipped={stats.skipped} "
        f"deleted={stats.deleted} chunks={stats.chunks}"
    )


if __name__ == "__main__":
    main()