from app.clients.embeddings import FakeEmbeddingProvider
from app.repositories.vector_repository import InMemoryVectorRepository
from app.services.ingestion_service import IngestionService


class FakeBlog:
    def __init__(self, posts):
        self.posts = posts

    def iter_published_posts(self):
        for post in self.posts:
            if post.get("published") is not False:
                yield post

    def get_post(self, post_id):
        return None


def make_post(post_id="1", title="文章", content="内容" * 200, published=True):
    return {
        "id": post_id,
        "title": title,
        "content": content,
        "createdAt": "2026-09-01T10:00:00",
        "updatedAt": "2026-09-01T10:00:00",
        "published": published,
    }


def test_ingestion_indexes_published_and_skips_unchanged():
    embeddings = FakeEmbeddingProvider(64)
    vectors = InMemoryVectorRepository(embeddings)
    post = make_post("1", "已发布", "正文" * 200)
    service = IngestionService(FakeBlog([post]), vectors, embeddings)

    first = service.run()
    assert first.indexed == 1
    assert "1" in vectors.list_doc_ids()

    second = service.run()
    assert second.indexed == 0
    assert second.skipped == 1


def test_ingestion_deletes_stale_docs():
    embeddings = FakeEmbeddingProvider(64)
    vectors = InMemoryVectorRepository(embeddings)
    service = IngestionService(FakeBlog([make_post("1")]), vectors, embeddings)
    service.run()
    assert "1" in vectors.list_doc_ids()

    service = IngestionService(FakeBlog([]), vectors, embeddings)
    stats = service.run()
    assert stats.deleted == 1
    assert vectors.list_doc_ids() == set()


def test_ingestion_full_rebuilds():
    embeddings = FakeEmbeddingProvider(64)
    vectors = InMemoryVectorRepository(embeddings)
    service = IngestionService(FakeBlog([make_post("1")]), vectors, embeddings)
    service.run()
    stats = service.run(full=True)
    assert stats.indexed == 1
    assert "1" in vectors.list_doc_ids()