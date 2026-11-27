import json
import logging

import pytest

from app.clients.embeddings import FakeEmbeddingProvider
from app.clients.llm import FakeLLM, StreamDelta
from app.graph.rag_graph import RAGGraph, is_history_question
from app.repositories.vector_repository import InMemoryVectorRepository
from app.schemas.chat import HistoryTurn, UsageEvent
from app.schemas.documents import ChunkRecord, RetrievedChunk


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
            anchor="tech-stack",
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

class _HistoryQuestionLLM(FakeLLM):
    def __init__(self):
        self.contexts = None
        self.history = None

    def stream_complete(self, question, contexts, history=None):
        self.contexts = contexts
        self.history = history
        yield StreamDelta("content", "你上一句问的是 Redis 持久化。")


def test_stream_answer_skips_retrieval_for_history_questions():
    llm = _HistoryQuestionLLM()
    graph = build_graph(llm)
    history = [
        HistoryTurn(role="user", content="Redis 怎么持久化？"),
        HistoryTurn(role="assistant", content="RDB 和 AOF。"),
    ]

    events = list(graph.stream_answer("我上一句话是什么", history))
    kinds = [event.kind for event in events]

    assert llm.contexts == []
    assert [turn.role for turn in llm.history] == ["user", "assistant"]
    assert "citation" not in kinds
    assert "你上一句问的是" in "".join(
        event.data["text"] for event in events if event.kind == "token"
    )


@pytest.mark.parametrize(
    "question",
    [
        "我上一句话是什么",
        "你刚才说了什么",
        "刚才我说了什么",
        "我们之前聊到哪了",
        "上一句是什么",
        "我刚刚问了什么",
        "你刚才说的 Redis 持久化是什么",
        "之前我说过什么",
        "上一条消息说的 AOF 是什么",
        "刚才说到哪了",
    ],
)
def test_history_question_detection_positive(question):
    assert is_history_question(question) is True


@pytest.mark.parametrize(
    "question",
    [
        "之前文章里说的 AOF 是什么",
        "前面文章提到的 Redis 持久化是什么",
        "上一篇文章讲了什么",
        "我上一篇文章的标题是什么",
        "刚才那篇文章讲了什么",
        "博客里之前说的 AOF 是什么",
        "我刚才在文章里说的 AOF 是什么",
        "你刚才说那篇文章讲了什么",
        "上一篇文章里说的 AOF 是什么",
        "Redis 怎么持久化？",
        "什么是 AOF 持久化",
    ],
)
def test_history_question_detection_negative(question):
    assert is_history_question(question) is False


def test_retrieve_with_trace_reports_ranked_contexts():
    trace = build_graph().retrieve_with_trace("这个博客用什么部署？")

    assert trace.top_k == 4
    assert trace.skipped is False
    assert trace.contexts
    assert trace.contexts[0].post_id == "p1"
    assert trace.contexts[0].node_id == "p1:0"
    assert trace.elapsed_ms >= 0


def test_retrieve_with_trace_skips_retrieval_for_history_questions():
    trace = build_graph().retrieve_with_trace(
        "我上一句话是什么",
        [HistoryTurn(role="user", content="Redis 怎么持久化？")],
    )

    assert trace.skipped is True
    assert trace.contexts == []


def test_article_fact_question_with_history_still_retrieves():
    llm = _HistoryQuestionLLM()
    graph = build_graph(llm)
    history = [
        HistoryTurn(role="user", content="Redis 怎么持久化？"),
        HistoryTurn(role="assistant", content="RDB 和 AOF。"),
    ]

    list(graph.stream_answer("之前文章里说的 AOF 是什么", history))

    assert llm.contexts
    assert llm.contexts[0].post_id == "p1"


def test_stream_answer_logs_structured_retrieval_without_content(caplog):
    caplog.set_level(logging.INFO)
    question = "这个博客用什么部署？"

    list(build_graph(_StreamingLLM()).stream_answer(question, request_id="r-log"))

    lines = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("retrieval ")
    ]
    assert len(lines) == 1
    payload = json.loads(lines[0][len("retrieval "):])
    assert set(payload) == {"requestId", "hits", "elapsedMs", "results"}
    assert set(payload["results"][0]) == {
        "post_id",
        "score",
        "section",
        "anchor",
        "node_id",
    }
    assert payload["requestId"] == "r-log"
    assert payload["hits"] == 1
    assert payload["results"][0]["post_id"] == "p1"
    assert payload["results"][0]["node_id"] == "p1:0"
    assert payload["results"][0]["section"] == "技术栈"
    assert question not in caplog.text
    assert "这个博客使用 Nginx 部署" not in caplog.text


class _MarkerLLM(FakeLLM):
    def stream_complete(self, question, contexts, history=None):
        for text in ("回答[", "1] 和 [", "9]"):
            yield StreamDelta("content", text)


def test_stream_answer_filters_out_of_range_markers():
    events = list(
        build_graph(_MarkerLLM()).stream_answer("这个博客用什么部署？")
    )
    tokens = "".join(
        event.data["text"] for event in events if event.kind == "token"
    )

    assert "回答[1] 和 " in tokens
    assert "[9]" not in tokens
    citation = next(event for event in events if event.kind == "citation")
    assert citation.data["section"] == "技术栈"
    assert citation.data["anchor"] == "tech-stack"


class _BadMarkerLLM(FakeLLM):
    def stream_complete(self, question, contexts, history=None):
        raise RuntimeError("stream unavailable")

    def complete(self, question, contexts, history=None):
        return "回答[1][9]"


def test_run_cleans_out_of_range_markers():
    state = build_graph(_BadMarkerLLM()).run("这个博客用什么部署？")

    assert state["answer"] == "回答[1]"


def test_citation_snippet_is_normalized_and_bounded():
    chunk = RetrievedChunk(
        node_id="p1:0",
        doc_id="p1",
        text="  a\n\n" + "x" * 400,
        score=1.0,
        post_id="p1",
        title="t",
        url="/post.html?id=p1",
        section="S",
        anchor="s",
    )

    citations = build_graph().citations_for("回答[1]", [chunk])

    assert citations[0].section == "S"
    assert citations[0].anchor == "s"
    assert citations[0].snippet
    assert len(citations[0].snippet) <= 300
    assert "\n" not in citations[0].snippet
