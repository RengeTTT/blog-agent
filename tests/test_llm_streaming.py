from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.clients.llm import OpenAICompatibleLLM
from app.schemas.documents import RetrievedChunk


class _Handler(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        self.__class__.requests.append(json.loads(self.rfile.read(length)))
        chunks = [
            'data: {"choices":[{"delta":{"reasoning_content":"思考"}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"你"}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"好"}}]}\n\n',
            "data: [DONE]\n\n",
        ]
        body = "".join(chunks).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture()
def llm_stub():
    _Handler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", _Handler.requests
    finally:
        server.shutdown()
        thread.join(timeout=2)


def test_openai_compatible_streaming(llm_stub) -> None:
    base_url, requests = llm_stub
    llm = OpenAICompatibleLLM(base_url, "sk-test", "test-model")
    context = RetrievedChunk(
        node_id="p:0",
        doc_id="p",
        text="context",
        score=1.0,
        post_id="p",
        title="title",
        url="/post.html?id=p",
    )

    chunks = list(llm.stream_complete("问题", [context]))

    assert [(chunk.kind, chunk.text) for chunk in chunks] == [
        ("reasoning", "思考"),
        ("content", "你"),
        ("content", "好"),
    ]
    assert requests and requests[0]["stream"] is True
    assert requests[0]["model"] == "test-model"