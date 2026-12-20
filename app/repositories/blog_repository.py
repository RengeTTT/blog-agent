from __future__ import annotations

import threading
from typing import Iterator

import httpx


class BlogApiError(RuntimeError):
    pass


class BlogRepository:
    def __init__(self, base_url: str, timeout: float = 10.0, page_size: int = 50) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.page_size = max(1, min(50, page_size))
        self._http_client: httpx.Client | None = None
        self._http_lock = threading.Lock()

    def _client(self) -> httpx.Client:
        if self._http_client is None or self._http_client.is_closed:
            with self._http_lock:
                if self._http_client is None or self._http_client.is_closed:
                    self._http_client = httpx.Client(
                        base_url=self.base_url,
                        timeout=self.timeout,
                        headers={"Accept": "application/json"},
                    )
        return self._http_client

    def close(self) -> None:
        with self._http_lock:
            if self._http_client is not None:
                self._http_client.close()
                self._http_client = None

    def _data(self, response: httpx.Response):
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise BlogApiError("invalid API payload")
        if payload.get("code") not in (0, 200):
            raise BlogApiError(str(payload.get("message") or f"API code {payload.get('code')}"))
        return payload.get("data")

    def get_post(self, post_id: str) -> dict | None:
        client = self._client()
        response = client.get(f"/posts/{post_id}")
        data = self._data(response)
        return data if isinstance(data, dict) else None

    def iter_published_posts(self) -> Iterator[dict]:
        max_value = None
        offset_value = None
        seen_pages: set[tuple[str, str]] = set()
        client = self._client()

        for _ in range(1000):
            params: dict[str, str | int] = {"limit": self.page_size}
            if max_value is not None:
                params["max"] = max_value
            if offset_value is not None:
                params["offset"] = offset_value

            response = client.get("/posts", params=params)
            data = self._data(response) or {}
            items = data.get("list") or []
            if not items:
                return

            for raw in items:
                if not isinstance(raw, dict):
                    continue
                post_id = str(raw.get("id") or "")
                if not post_id:
                    continue
                if raw.get("published") is False:
                    continue
                post = raw
                if not post.get("content"):
                    detail = self.get_post(post_id)
                    if not detail or detail.get("published") is False:
                        continue
                    post = detail
                if post.get("published") is False:
                    continue
                yield post

            next_max = data.get("max")
            next_offset = data.get("offset")
            if next_max is None:
                return
            marker = (str(next_max), str(next_offset))
            if marker in seen_pages:
                return
            seen_pages.add(marker)
            max_value = next_max
            offset_value = next_offset