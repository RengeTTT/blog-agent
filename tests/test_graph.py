from app.clients.embeddings import FakeEmbeddingProvider
from app.clients.llm import FakeLLM, StreamDelta
from app.graph.rag_graph import RAGGraph
from app.repositories.vector_repository import InMemoryVectorRepository
from app.schemas.chat import HistoryTurn, UsageEvent
from app.schemas.documents import ChunkRecord


def build_vectors() -> tuple[InMemoryVectorRepository, FakeEmbeddingProvider]:
    embeddings = FakeEmbeddingProvider(64)
    vectors = InMemoryVectorRepository(embeddings)
    text = "这个博客使用 Nginx 部署，记录代码、阅读与生活。"
    vectors.upsert([
        ChunkRecord(
            node_id="p1:0",
            doc_id="p1",
            text=text,
            post_id="p1",
            title="关于本站",
            url="/post.html?id=p1",
            section="技术栈",
            updated_at="2026-09-01T10:00:00",
            content_hash="h1",
            vector=embeddings.embed([text])[0],
        )
    ])
    return vectors, embeddings


def build_graph(llm=None) -> RAGGraph:
    vectors, _ = build_vectors()
    return RAGGraph(vectors, llm or FakeLLM(), top_k=4, max_context_chunks=4)


class _StreamingLLM(FakeLLM):
    def stream_complete(self, question, contexts, history=None):
        yield StreamDelta("reasoning", "思考中")
        yield StreamDelta("content", "回答[1]")
        yield StreamDelta(
            "usage",
            "",
            UsageEvent(promptTokens=10, completionTokens=2, totalTokens=12),
        )


class _FailStreamLLM(FakeLLM):
    def stream_complete(self, question, contexts, history=None):
        raise RuntimeError("stream unavailable")

    def complete(self, question, contexts, history=None):
        return "回退回答[1]"


class _EmptyLLM(FakeLLM):
    def stream_complete(self, question, contexts, history=None):
        return iter(())

    def complete(self, question, contexts, history=None):
        return ""


class _GeneralLLM(FakeLLM):
    def stream_complete(self, question, contexts, history=None):
        yield StreamDelta("content", "你好，我是 RengeTTT 的助手。")


def test_graph_returns_answer_and_citation():
    state = build_graph().run("这个博客用什么部署？")
    assert state["answer"]
    assert state["citations"]
    assert state["citations"][0].url == "/post.html?id=p1"


def test_stream_answer_runs_full_pipeline():
    events = list(build_graph(_StreamingLLM()).stream_answer("这个博客用什么部署？", "r-1"))
    kinds = [event.kind for event in events]

    assert kinds[0] == "status"
    assert "token" in kinds
    assert "citation" in kinds
    assert kinds[-1] == "usage"
    token_pos = max(index for index, kind in enumerate(kinds) if kind == "token")
    citation_pos = kinds.index("citation")
    assert citation_pos > token_pos
    assert events[-1].data["totalTokens"] == 12
    assert "回答[1]" in "".join(
        event.data["text"] for event in events if event.kind == "token"
    )


def test_stream_answer_falls_back_to_complete_when_stream_fails():
    events = list(build_graph(_FailStreamLLM()).stream_answer("这个博客用什么部署？"))
    kinds = [event.kind for event in events]

    assert "token" in kinds
    assert "citation" in kinds
    assert "usage" not in kinds
    assert "回退回答[1]" in "".join(
        event.data["text"] for event in events if event.kind == "token"
    )


def test_stream_answer_allows_general_answer_without_context():
    vectors = InMemoryVectorRepository(FakeEmbeddingProvider(64))
    graph = RAGGraph(vectors, _GeneralLLM())
    events = list(graph.stream_answer("你好"))
    kinds = [event.kind for event in events]

    assert "token" in kinds
    assert "citation" not in kinds
    assert "usage" not in kinds
    assert "你好" in "".join(
        event.data["text"] for event in events if event.kind == "token"
    )


def test_stream_answer_guardrail_emits_fallback_tokens():
    events = list(build_graph(_EmptyLLM()).stream_answer("这个博客用什么部署？"))
    kinds = [event.kind for event in events]
    answer = "".join(event.data["text"] for event in events if event.kind == "token")

    assert "token" in kinds
    assert "citation" not in kinds
    assert "这个问题暂时无法回答" in answer

class _HistoryLLM(FakeLLM):
    def __init__(self):
        self.rewrite_calls = []
        self.seen_history = None

    def rewrite(self, question, history):
        self.rewrite_calls.append((question, len(history)))
        return "Redis AOF 持久化"

    def stream_complete(self, question, contexts, history=None):
        self.seen_history = history
        yield StreamDelta("content", "回答[1]")


def test_stream_answer_rewrites_with_history():
    llm = _HistoryLLM()
    graph = build_graph(llm)
    history = [
        HistoryTurn(role="user", content="Redis 怎么持久化？"),
        HistoryTurn(role="assistant", content="RDB 和 AOF。"),
    ]

    events = list(graph.stream_answer("那 AOF 呢", history, "r-2"))
    kinds = [event.kind for event in events]

    assert kinds[0] == "status"
    assert llm.rewrite_calls and llm.rewrite_calls[0][1] == 2
    assert [turn.role for turn in llm.seen_history] == ["user", "assistant"]
    assert "citation" in kinds
    assert "回答[1]" in "".join(
        event.data["text"] for event in events if event.kind == "token"
    )
