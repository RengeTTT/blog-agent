import json

from fastapi.testclient import TestClient

from app.clients.embeddings import FakeEmbeddingProvider
from app.clients.llm import FakeLLM, StreamDelta
from app.main import create_app
from app.repositories.vector_repository import InMemoryVectorRepository
from app.services.agent_service import AgentService
from tests.conftest import TOKEN, make_settings


def test_health_and_ready(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_chat_requires_internal_token(client):
    response = client.post("/v1/chat/stream", json={"message": "你好"})
    assert response.status_code == 401
    assert response.json()["code"] == 401


def test_chat_rejects_invalid_message(client):
    response = client.post(
        "/v1/chat/stream",
        headers={"X-Internal-Token": TOKEN},
        json={"message": "   "},
    )
    assert response.status_code == 400
    assert response.json()["code"] == 400


def test_chat_stream_contract(client):
    with client.stream(
        "POST",
        "/v1/chat/stream",
        headers={"X-Internal-Token": TOKEN, "Accept": "text/event-stream"},
        json={"message": "这个博客主要写什么？", "requestId": "t-1"},
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())

    assert "event: meta" in body
    assert "event: token" in body
    assert "event: citation" in body
    assert "event: done" in body
    assert '"/post.html?id=' in body


def test_parse_sse_frames():
    from app.utils.sse import sse

    frame = sse("token", {"text": "你好"})
    lines = frame.strip().splitlines()
    assert lines[0] == "event: token"
    payload = lines[1][len("data:"):].strip()
    assert json.loads(payload) == {"text": "你好"}

class _ReasoningLLM(FakeLLM):
    def stream_complete(self, question, contexts):
        yield StreamDelta("reasoning", "思考中")
        yield StreamDelta("content", "这是回答")


def test_chat_stream_reports_thinking_status():
    settings = make_settings()
    embeddings = FakeEmbeddingProvider(settings.embedding_dim)
    vectors = InMemoryVectorRepository(embeddings)
    llm = _ReasoningLLM()
    agent = AgentService(settings, vectors, llm)
    app = create_app(settings, embeddings=embeddings, vectors=vectors, llm=llm, agent=agent)

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/stream",
            headers={"X-Internal-Token": TOKEN, "Accept": "text/event-stream"},
            json={"message": "你好"},
        ) as response:
            body = "".join(response.iter_text())

    assert "event: status" in body
    assert '"stage":"thinking"' in body
    assert "event: token" in body
    assert "这是回答" in body
