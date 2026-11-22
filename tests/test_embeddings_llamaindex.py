from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.clients.embeddings import OpenAIEmbeddingProvider


class _Handler(BaseHTTPRequestHandler):
    requests: list[tuple[str, dict, str | None]] = []
    dim = 2

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        self.__class__.requests.append(
            (self.path, body, self.headers.get("Authorization"))
        )
        inputs = body["input"]
        if isinstance(inputs, str):
            inputs = [inputs]
        payload = {
            "object": "list",
            "data": [
                {
                    "object": "embedding",
                    "index": i,
                    "embedding": [1.0] + [0.0] * (self.__class__.dim - 1),
                }
                for i in range(len(inputs))
            ],
            "model": body["model"],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture()
def embedding_stub():
    _Handler.requests = []
    _Handler.dim = 2
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/compatible-mode/v1", _Handler.requests
    finally:
        server.shutdown()
        thread.join(timeout=2)


def test_llamaindex_openai_compatible_embedding(embedding_stub) -> None:
    base_url, requests = embedding_stub
    provider = OpenAIEmbeddingProvider(
        base_url,
        "sk-test",
        "text-embedding-v4",
        2,
        batch_size=2,
    )

    vectors = provider.embed(["a", "b", "c"])

    assert vectors == [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    assert len(requests) == 2
    assert all(path == "/compatible-mode/v1/embeddings" for path, _, _ in requests)
    assert all(body["model"] == "text-embedding-v4" for _, body, _ in requests)
    assert all(body["dimensions"] == 2 for _, body, _ in requests)
    assert [len(body["input"]) for _, body, _ in requests] == [2, 1]
    assert all(auth == "Bearer sk-test" for _, _, auth in requests)


def test_dimension_mismatch_is_rejected(embedding_stub) -> None:
    base_url, _ = embedding_stub
    _Handler.dim = 3
    provider = OpenAIEmbeddingProvider(
        base_url,
        "sk-test",
        "text-embedding-v4",
        2,
    )

    with pytest.raises(ValueError, match="embedding dim mismatch"):
        provider.embed(["a"])