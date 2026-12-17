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

def test_ingestion_stores_anchor_section_and_published_fields():
    from datetime import datetime, timezone

    embeddings = FakeEmbeddingProvider(64)
    vectors = InMemoryVectorRepository(embeddings)
    content = "# 标题\n\n## 第一节\n\n正文\n\n## 第一节\n\n第二段"
    service = IngestionService(FakeBlog([make_post("1", "文章", content)]), vectors, embeddings)

    service.run()

    refs = list(vectors.iter_chunk_refs())
    assert [ref.section for ref in refs] == ["第一节", "第一节"]
    assert [ref.anchor for ref in refs] == ["第一节", "第一节-2"]
    assert all(ref.published == "true" for ref in refs)
    expected = int(datetime(2026, 9, 1, 10, tzinfo=timezone.utc).timestamp())
    assert all(ref.published_at == expected for ref in refs)


def test_ingestion_indexes_heading_only_post():
    embeddings = FakeEmbeddingProvider(64)
    vectors = InMemoryVectorRepository(embeddings)
    service = IngestionService(
        FakeBlog([make_post("2", "短文", "# hello,world")]),
        vectors,
        embeddings,
    )

    service.run()

    assert "2" in vectors.list_doc_ids()
    chunks = vectors.retrieve("hello", 5)
    assert chunks
    assert chunks[0].section == "hello,world"
    assert chunks[0].anchor == "helloworld"
    assert chunks[0].text == "hello,world"


def test_normalize_category_maps_blog_categories():
    from app.services.ingestion_service import normalize_category

    assert normalize_category("MySQL") == "mysql"
    assert normalize_category("Redis") == "redis"
    assert normalize_category("LeetCode") == "leetcode"
    assert normalize_category("力扣") == "leetcode"
    assert normalize_category("Hello,World~") == "other"
    assert normalize_category(None) == "other"


def test_ingestion_stores_category_and_reindexes_when_category_changes():
    embeddings = FakeEmbeddingProvider(64)
    vectors = InMemoryVectorRepository(embeddings)
    post = make_post("1", "文章", "正文" * 200)
    post["category"] = "MySQL"
    service = IngestionService(FakeBlog([post]), vectors, embeddings)

    first = service.run()
    refs = list(vectors.iter_chunk_refs())
    chunks = vectors.retrieve("正文", 5)

    assert first.indexed == 1
    assert refs and all(ref.category == "mysql" for ref in refs)
    assert chunks and all(chunk.metadata.get("category") == "mysql" for chunk in chunks)

    post["category"] = "Redis"
    second = service.run()
    refs = list(vectors.iter_chunk_refs())
    chunks = vectors.retrieve("正文", 5)

    assert second.indexed == 1
    assert second.skipped == 0
    assert refs and all(ref.category == "redis" for ref in refs)
    assert chunks and all(chunk.metadata.get("category") == "redis" for chunk in chunks)
