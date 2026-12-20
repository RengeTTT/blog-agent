from __future__ import annotations

from app.graph.rag_run.catalog import PostCatalog


class _Blog:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def iter_published_posts(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError("blog api down")
        yield {
            "id": "p1",
            "title": "Redis 学习笔记",
            "category": "Redis",
            "content": "Redis 持久化与缓存",
        }
        yield {
            "id": "p2",
            "title": "MySQL 学习笔记",
            "category": "MySQL",
            "content": "MySQL 事务与索引",
        }


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_post_catalog_caches_until_ttl_and_respects_limit():
    blog = _Blog()
    clock = _Clock()
    catalog = PostCatalog(blog, ttl_seconds=300, clock=clock)

    first = catalog.get(1)
    second = catalog.get(5)

    assert blog.calls == 1
    assert [chunk.post_id for chunk in first] == ["p1"]
    assert [chunk.post_id for chunk in second] == ["p1", "p2"]

    clock.now = 301
    catalog.get(5)
    assert blog.calls == 2


def test_post_catalog_falls_back_to_stale_catalog_on_upstream_failure():
    blog = _Blog()
    clock = _Clock()
    catalog = PostCatalog(blog, ttl_seconds=10, clock=clock)
    assert len(catalog.get(5)) == 2

    blog.fail = True
    clock.now = 11
    stale = catalog.get(5)

    assert blog.calls == 2
    assert [chunk.post_id for chunk in stale] == ["p1", "p2"]


def test_post_catalog_returns_empty_when_no_cache_and_upstream_fails():
    blog = _Blog(fail=True)
    catalog = PostCatalog(blog, ttl_seconds=10)
    assert catalog.get(5) == []


def test_blog_repository_reuses_persistent_http_client():
    from app.repositories.blog_repository import BlogRepository

    repo = BlogRepository("http://127.0.0.1:1/api/v1")
    first = repo._client()
    second = repo._client()
    assert first is second
    repo.close()
    assert repo._http_client is None


def test_post_catalog_ttl_zero_refetches_every_call():
    from app.graph.rag_run.catalog import PostCatalog

    blog = _Blog()
    catalog = PostCatalog(blog, ttl_seconds=0)
    catalog.get(5)
    catalog.get(5)
    assert blog.calls == 2


def test_post_catalog_stale_fallback_uses_retry_backoff():
    from app.graph.rag_run.catalog import PostCatalog

    blog = _Blog()
    clock = _Clock()
    catalog = PostCatalog(blog, ttl_seconds=10, clock=clock)
    assert len(catalog.get(5)) == 2

    blog.fail = True
    clock.now = 11
    assert len(catalog.get(5)) == 2
    assert blog.calls == 2

    clock.now = 12
    assert len(catalog.get(5)) == 2
    assert blog.calls == 2

    clock.now = 72
    catalog.get(5)
    assert blog.calls == 3


def test_post_catalog_single_flight_under_concurrent_expiry():
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from app.graph.rag_run.catalog import PostCatalog

    class _SlowBlog(_Blog):
        def iter_published_posts(self):
            self.calls += 1
            time.sleep(0.05)
            yield {"id": "p1", "title": "T", "content": "C"}

    blog = _SlowBlog()
    catalog = PostCatalog(blog, ttl_seconds=300)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: catalog.get(5), range(8)))

    assert blog.calls == 1
    assert all(len(result) == 1 for result in results)


def test_blog_repository_concurrent_client_creation_is_singleton():
    from concurrent.futures import ThreadPoolExecutor

    from app.repositories.blog_repository import BlogRepository

    repo = BlogRepository("http://127.0.0.1:1/api/v1")
    with ThreadPoolExecutor(max_workers=8) as pool:
        clients = list(pool.map(lambda _: repo._client(), range(16)))
    assert len({id(client) for client in clients}) == 1
    repo.close()
