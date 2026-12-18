from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.clients.llm import OpenAICompatibleLLM
from app.schemas.chat import HistoryTurn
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
            'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n\n',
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
        ("usage", ""),
    ]
    assert chunks[-1].usage is not None
    assert chunks[-1].usage.totalTokens == 15
    assert requests and requests[0]["stream"] is True
    assert requests[0]["model"] == "test-model"
    assert requests[0]["stream_options"] == {"include_usage": True}


def test_openai_compatible_can_disable_usage_option(llm_stub) -> None:
    base_url, requests = llm_stub
    llm = OpenAICompatibleLLM(base_url, "sk-test", "test-model", include_usage=False)
    chunks = list(llm.stream_complete("问题", []))

    assert requests and "stream_options" not in requests[0]
    assert [(chunk.kind, chunk.text) for chunk in chunks] == [
        ("reasoning", "思考"),
        ("content", "你"),
        ("content", "好"),
        ("usage", ""),
    ]

def test_streaming_includes_history_messages(llm_stub) -> None:
    base_url, requests = llm_stub
    llm = OpenAICompatibleLLM(base_url, "sk-test", "test-model")
    history = [
        HistoryTurn(role="user", content="上一个问题"),
        HistoryTurn(role="assistant", content="上一个回答"),
    ]

    list(llm.stream_complete("新问题", [], history))

    messages = requests[0]["messages"]
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert messages[1]["content"] == "上一个问题"
    assert messages[2]["content"] == "上一个回答"
    assert messages[-1]["content"].startswith("问题：新问题")


def test_messages_require_citation_markers_when_contexts_exist():
    llm = OpenAICompatibleLLM("http://127.0.0.1:1/v1", "sk-test", "test-model")
    context = RetrievedChunk(
        node_id="p:0",
        doc_id="p",
        text="Redis 持久化包括 RDB 和 AOF",
        score=0.9,
        post_id="p",
        title="Redis",
        url="/post.html?id=p",
    )

    messages = llm._messages("Redis 怎么持久化？", [context])

    assert "[n]" in messages[0]["content"]
    assert "[1]" in messages[-1]["content"]
