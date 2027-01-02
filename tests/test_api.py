import json

from fastapi.testclient import TestClient

from app.clients.embeddings import FakeEmbeddingProvider
from app.clients.llm import FakeLLM, StreamDelta
from app.main import create_app
from app.repositories.vector_repository import InMemoryVectorRepository
from app.schemas.chat import UsageEvent
from app.services.agent_service import AgentService
from tests.conftest import TOKEN, make_settings, seed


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
    def stream_complete(self, question, contexts, history=None):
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


class _UsageLLM(FakeLLM):
    def stream_complete(self, question, contexts, history=None):
        yield StreamDelta("reasoning", "思考中")
        yield StreamDelta("content", "这是回答[1]")
        yield StreamDelta(
            "usage",
            "",
            UsageEvent(promptTokens=12, completionTokens=4, totalTokens=16),
        )


class _NotReadyLLM(FakeLLM):
    def ready(self) -> bool:
        return False


def _app_with(llm, *, seed_data: bool = True):
    settings = make_settings()
    embeddings = FakeEmbeddingProvider(settings.embedding_dim)
    vectors = InMemoryVectorRepository(embeddings)
    if seed_data:
        seed(vectors, embeddings)
    agent = AgentService(settings, vectors, llm)
    return create_app(settings, embeddings=embeddings, vectors=vectors, llm=llm, agent=agent)


def _event_names(body: str) -> list[str]:
    return [line[7:].strip() for line in body.splitlines() if line.startswith("event:")]


def test_chat_stream_event_order_with_usage():
    app = _app_with(_UsageLLM())
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/stream",
            headers={"X-Internal-Token": TOKEN, "Accept": "text/event-stream"},
            json={"message": "这个博客主要写什么？"},
        ) as response:
            body = "".join(response.iter_text())

    events = _event_names(body)
    assert events[0] == "meta"
    assert events[-1] == "done"
    assert "status" in events
    assert events.index("status") < events.index("token")
    token_pos = max(index for index, event in enumerate(events) if event == "token")
    assert events.index("citation") > token_pos
    assert events.index("usage") > events.index("citation")
    assert events.index("suggestion") > events.index("usage")
    assert events.index("suggestion") < events.index("done")
    assert events.index("done") == len(events) - 1
    assert '"totalTokens":16' in body
    assert '"suggestions":[' in body


def test_chat_requires_json_content_type(client):
    response = client.post(
        "/v1/chat/stream",
        headers={"X-Internal-Token": TOKEN, "Content-Type": "text/plain"},
        content='{"message":"你好"}',
    )
    assert response.status_code == 415
    assert response.json() == {"code": 415, "message": "unsupported media type"}


def test_chat_rejects_wrong_method(client):
    response = client.get("/v1/chat/stream")
    assert response.status_code == 405
    assert response.json() == {"code": 405, "message": "method not allowed"}


def test_readyz_reports_llm_unavailable():
    settings = make_settings()
    embeddings = FakeEmbeddingProvider(settings.embedding_dim)
    vectors = InMemoryVectorRepository(embeddings)
    llm = _NotReadyLLM()
    agent = AgentService(settings, vectors, llm)
    app = create_app(settings, embeddings=embeddings, vectors=vectors, llm=llm, agent=agent)

    with TestClient(app) as client:
        response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready", "reason": "llm_unavailable"}


def test_chat_returns_503_when_not_ready():
    app = _app_with(_NotReadyLLM())
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/stream",
            headers={"X-Internal-Token": TOKEN},
            json={"message": "你好"},
        )

    assert response.status_code == 503
    assert response.json() == {"code": 503, "message": "service unavailable"}

class _HistoryLLM(FakeLLM):
    def __init__(self):
        self.seen_history = None
        self.rewrite_seen = None

    def rewrite(self, question, history):
        self.rewrite_seen = (question, len(history))
        return "Redis AOF 持久化"

    def stream_complete(self, question, contexts, history=None):
        self.seen_history = history
        yield StreamDelta("content", "这是连续回答[1]")


def test_chat_stream_accepts_bff_history():
    llm = _HistoryLLM()
    app = _app_with(llm)
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/stream",
            headers={"X-Internal-Token": TOKEN, "Accept": "text/event-stream"},
            json={
                "message": "那 AOF 呢",
                "history": [
                    {"role": "user", "content": "Redis 怎么持久化？"},
                    {"role": "assistant", "content": "RDB 和 AOF。"},
                ],
            },
        ) as response:
            body = "".join(response.iter_text())

    assert llm.rewrite_seen == ("那 AOF 呢", 2)
    assert llm.seen_history is not None
    assert [turn.role for turn in llm.seen_history] == ["user", "assistant"]
    assert "event: status" in body
    assert "event: citation" in body
    assert "这是连续回答" in body
