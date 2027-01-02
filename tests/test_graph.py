import json
import logging

import pytest

from app.clients.agent_llm import FakeAgentModel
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
    assert "usage" in kinds
    assert kinds[-1] == "suggestion"
    token_pos = max(index for index, kind in enumerate(kinds) if kind == "token")
    citation_pos = kinds.index("citation")
    usage_pos = kinds.index("usage")
    suggestion_pos = kinds.index("suggestion")
    assert citation_pos > token_pos
    assert usage_pos > citation_pos
    assert suggestion_pos > usage_pos
    usage_event = next(event for event in events if event.kind == "usage")
    assert usage_event.data["totalTokens"] == 12
    suggestions = events[-1].data["suggestions"]
    assert 2 <= len(suggestions) <= 3
    assert all(isinstance(item, str) and item.strip() for item in suggestions)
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


def test_stream_answer_suggests_followups_for_direct_and_no_answer():
    class _NoSuggestLLM(FakeLLM):
        def suggest(self, question, answer):
            return ["还有哪些相关文章？", "能再举个例子吗？"]

    direct_events = list(build_graph(_GeneralLLM()).stream_answer("你好"))
    direct_kinds = [event.kind for event in direct_events]
    assert direct_kinds[-1] == "suggestion"
    assert 2 <= len(direct_events[-1].data["suggestions"]) <= 3

    no_answer_events = list(
        build_graph(_NoSuggestLLM()).stream_answer("今天北京天气怎么样？")
    )
    no_answer_kinds = [event.kind for event in no_answer_events]
    assert no_answer_kinds[-1] == "suggestion"
    assert no_answer_events[-1].data["suggestions"] == [
        "还有哪些相关文章？",
        "能再举个例子吗？",
    ]


def test_stream_answer_suggestion_failure_does_not_break_stream():
    class _BrokenSuggestModel(FakeAgentModel):
        def suggest(self, question, answer):
            raise RuntimeError("suggest unavailable")

    vectors, _ = build_vectors()
    llm = FakeLLM()
    graph = RAGGraph(
        vectors,
        llm,
        top_k=4,
        max_context_chunks=4,
        agent_model=_BrokenSuggestModel(llm),
    )
    events = list(graph.stream_answer("这个博客用什么部署？"))
    kinds = [event.kind for event in events]

    assert "token" in kinds
    assert "citation" in kinds
    assert "suggestion" not in kinds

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

class _ScoredVectors:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.calls = []

    def retrieve(self, query, top_k, category=None):
        self.calls.append((query, top_k, category))
        return list(self.chunks)[:top_k]


def _scored_chunk(node_id="p1:0", post_id="p1", score=0.9, category="", title="T"):
    return RetrievedChunk(
        node_id=node_id,
        doc_id=post_id,
        text=f"content-{post_id}",
        score=score,
        post_id=post_id,
        title=title,
        url=f"/post.html?id={post_id}",
        section="S",
        anchor="s",
        metadata={"category": category} if category else {},
    )


class _NoCallLLM(FakeLLM):
    def __init__(self):
        self.calls = []

    def stream_complete(self, question, contexts, history=None):
        self.calls.append("stream")
        yield StreamDelta("content", "不应调用")

    def complete(self, question, contexts, history=None):
        self.calls.append("complete")
        return "不应调用"


@pytest.mark.parametrize(
    "question,expected",
    [
        ("hello", "greeting"),
        ("你好", "greeting"),
        ("👋", "greeting"),
        ("hello world", "greeting"),
        ("hello world mysql", "rag"),
        ("redis hello", "rag"),
        ("AOF", "rag"),
        ("今天北京天气怎么样？", "refuse"),
        ("讲个笑话", "direct"),
        ("解释一下什么是 HTTP", "direct"),
        ("文章里讲了什么？", "rag"),
        ("我上一句话是什么", "history"),
    ],
)
def test_rule_route_greeting_boundary_and_domains(question, expected):
    from app.graph.rag_graph import rule_route

    route, _domain = rule_route(question)
    assert route == expected


def test_rule_route_domain_detection_uses_canonical_domains():
    from app.graph.rag_graph import rule_route

    assert rule_route("hello world mysql") == ("rag", "mysql")
    assert rule_route("redis hello") == ("rag", "redis")
    assert rule_route("AOF") == ("rag", "redis")
    assert rule_route("LeetCode 两数之和") == ("rag", "leetcode")


def test_greeting_skips_retrieval_and_uses_llm_without_contexts():
    vectors = _ScoredVectors([_scored_chunk()])
    llm = _HistoryQuestionLLM()
    graph = RAGGraph(vectors, llm, top_k=4)

    events = list(graph.stream_answer("hello"))
    kinds = [event.kind for event in events]

    assert vectors.calls == []
    assert llm.contexts == []
    assert "citation" not in kinds
    assert "你上一句问的是" in "".join(
        event.data["text"] for event in events if event.kind == "token"
    )


@pytest.mark.parametrize("question", ["hello", "你好", "👋", "hello world"])
def test_greeting_trace_is_skipped_and_not_rag(question):
    graph = build_graph()
    trace = graph.retrieve_with_trace(question)

    assert trace.skipped is True
    assert trace.route == "direct"
    assert trace.contexts == []


def test_route_refuse_returns_fixed_no_answer_without_llm_calls():
    vectors = _ScoredVectors([_scored_chunk()])
    llm = _NoCallLLM()
    graph = RAGGraph(vectors, llm, top_k=4)

    events = list(graph.stream_answer("今天北京天气怎么样？"))
    tokens = "".join(
        event.data["text"] for event in events if event.kind == "token"
    )
    state = graph.run("今天北京天气怎么样？")

    assert vectors.calls == []
    assert llm.calls == []
    assert "没有足够的信息" in tokens
    assert "citation" not in [event.kind for event in events]
    assert state["no_answer"] is True
    assert state["citations"] == []


def test_retrieval_threshold_filters_low_score_and_returns_fixed_no_answer():
    vectors = _ScoredVectors([_scored_chunk(score=0.4)])
    llm = _NoCallLLM()
    graph = RAGGraph(vectors, llm, top_k=4, retrieval_min_score=0.5)

    trace = graph.retrieve_with_trace("这个博客用什么部署？")
    events = list(graph.stream_answer("这个博客用什么部署？"))
    state = graph.run("这个博客用什么部署？")

    assert trace.contexts == []
    assert trace.no_answer is True
    assert llm.calls == []
    assert "没有足够的信息" in "".join(
        event.data["text"] for event in events if event.kind == "token"
    )
    assert "citation" not in [event.kind for event in events]
    assert state["no_answer"] is True
    assert state["citations"] == []


def test_retrieval_threshold_keeps_high_score_context():
    vectors = _ScoredVectors([_scored_chunk(score=0.8)])
    llm = _HistoryQuestionLLM()
    graph = RAGGraph(vectors, llm, top_k=4, retrieval_min_score=0.5)

    events = list(graph.stream_answer("这个博客用什么部署？"))
    tokens = "".join(
        event.data["text"] for event in events if event.kind == "token"
    )

    assert llm.contexts
    assert "你上一句问的是" in tokens
    citations = [event.data for event in events if event.kind == "citation"]
    assert len(citations) == 1
    assert citations[0]["postId"] == "p1"


def test_category_filter_limits_retrieval_to_domain():
    embeddings = FakeEmbeddingProvider(64)
    vectors = InMemoryVectorRepository(embeddings)
    mysql_text = "MySQL 事务隔离级别与 ACID"
    redis_text = "Redis AOF 持久化与 RDB"
    vectors.upsert([
        ChunkRecord(
            node_id="m:0",
            doc_id="m",
            text=mysql_text,
            post_id="m",
            title="MySQL",
            url="/post.html?id=m",
            section="事务",
            updated_at="",
            content_hash="hm",
            vector=embeddings.embed([mysql_text])[0],
            category="mysql",
        ),
        ChunkRecord(
            node_id="r:0",
            doc_id="r",
            text=redis_text,
            post_id="r",
            title="Redis",
            url="/post.html?id=r",
            section="AOF",
            updated_at="",
            content_hash="hr",
            vector=embeddings.embed([redis_text])[0],
            category="redis",
        ),
    ])

    trace = RAGGraph(
        vectors,
        FakeLLM(),
        top_k=4,
        category_filter_enabled=True,
    ).retrieve_with_trace("MySQL 事务隔离级别")

    assert trace.domain == "mysql"
    assert trace.contexts
    assert all(chunk.post_id == "m" for chunk in trace.contexts)
    assert all(chunk.metadata.get("category") == "mysql" for chunk in trace.contexts)


class _GraderLLM(FakeLLM):
    def __init__(self, batches, history_answer=None):
        self.batches = [list(batch) for batch in batches]
        self.grade_calls = []
        self.rewrite_calls = 0
        self.stream_calls = []

    def rewrite(self, question, history):
        self.rewrite_calls += 1
        return "rewritten"

    def grade(self, question, contexts):
        self.grade_calls.append([chunk.node_id for chunk in contexts])
        index = min(len(self.grade_calls) - 1, len(self.batches) - 1)
        return list(self.batches[index])

    def stream_complete(self, question, contexts, history=None):
        self.stream_calls.append(([chunk.node_id for chunk in contexts], history))
        yield StreamDelta("content", "回答[1]")


def test_grader_filters_out_irrelevant_context_before_generation_and_citation():
    vectors = _ScoredVectors([
        _scored_chunk("p1:0", "p1", 0.9),
        _scored_chunk("p2:0", "p2", 0.8),
    ])
    llm = _GraderLLM([[True, False]])
    graph = RAGGraph(vectors, llm, top_k=4, grader_enabled=True)

    trace = graph.retrieve_with_trace("这个博客用什么部署？")
    events = list(graph.stream_answer("这个博客用什么部署？"))
    citations = [event.data for event in events if event.kind == "citation"]

    assert [chunk.node_id for chunk in trace.contexts] == ["p1:0"]
    assert trace.grader_verdict == "pass"
    assert llm.stream_calls[0][0] == ["p1:0"]
    assert [citation["postId"] for citation in citations] == ["p1"]


def test_grader_all_false_rewrites_once_then_returns_fixed_no_answer():
    vectors = _ScoredVectors([_scored_chunk()])
    history = [HistoryTurn(role="user", content="Redis 持久化")]

    stream_llm = _GraderLLM([[False], [False]])
    stream_graph = RAGGraph(
        vectors,
        stream_llm,
        top_k=4,
        grader_enabled=True,
        max_rewrite_retries=1,
    )
    events = list(stream_graph.stream_answer("这个博客用什么部署？", history))

    run_llm = _GraderLLM([[False], [False]])
    run_graph = RAGGraph(
        vectors,
        run_llm,
        top_k=4,
        grader_enabled=True,
        max_rewrite_retries=1,
    )
    state = run_graph.run("这个博客用什么部署？", history)

    assert stream_llm.grade_calls == [["p1:0"], ["p1:0"]]
    assert stream_llm.rewrite_calls == 2
    assert stream_llm.stream_calls == []
    assert run_llm.grade_calls == [["p1:0"], ["p1:0"]]
    assert run_llm.rewrite_calls == 2
    assert run_llm.stream_calls == []
    assert "没有足够的信息" in "".join(
        event.data["text"] for event in events if event.kind == "token"
    )
    assert "citation" not in [event.kind for event in events]
    assert state["no_answer"] is True
    assert state["grader_verdict"] == "fail"
    assert state["retry_count"] == 2
    assert state["citations"] == []


def test_grader_failure_keeps_threshold_approved_context():
    class _ExplodingGrader(FakeLLM):
        def grade(self, question, contexts):
            raise RuntimeError("grader unavailable")

    vectors = _ScoredVectors([_scored_chunk()])
    llm = _ExplodingGrader()
    graph = RAGGraph(vectors, llm, top_k=4, grader_enabled=True)

    trace = graph.retrieve_with_trace("这个博客用什么部署？")

    assert trace.contexts
    assert trace.no_answer is False
    assert trace.grader_verdict == "skipped"


def test_llm_classify_fallback_runs_for_ambiguous_route():
    class _ClassifyLLM(_HistoryQuestionLLM):
        def classify(self, question):
            return ("direct", "other")

    vectors = _ScoredVectors([_scored_chunk()])
    llm = _ClassifyLLM()
    graph = RAGGraph(vectors, llm, top_k=4)
    trace = graph.retrieve_with_trace("Rust 所有权")

    assert trace.route == "direct"
    assert trace.domain == "other"
    assert trace.skipped is True
    assert vectors.calls == []


def test_llm_router_decides_capability_meta_question_without_retrieval():
    class _MetaRouter(_HistoryQuestionLLM):
        def classify(self, question):
            return ("direct", "unknown")

    vectors = _ScoredVectors([_scored_chunk()])
    llm = _MetaRouter()
    graph = RAGGraph(vectors, llm, top_k=4)
    trace = graph.retrieve_with_trace("对于能够检索到文章的，你能否进行引用")
    events = list(graph.stream_answer("对于能够检索到文章的，你能否进行引用"))

    assert trace.route == "direct"
    assert trace.skipped is True
    assert trace.contexts == []
    assert vectors.calls == []
    assert llm.contexts == []
    assert "citation" not in [event.kind for event in events]


def test_rule_route_is_only_used_when_llm_classifier_is_unavailable():
    class _BrokenRouter(FakeLLM):
        def classify(self, question):
            raise RuntimeError("router unavailable")

    vectors = _ScoredVectors([_scored_chunk()])
    graph = RAGGraph(vectors, _BrokenRouter(), top_k=4)
    trace = graph.retrieve_with_trace("AOF")

    assert trace.route == "rag"
    assert trace.domain == "redis"
    assert vectors.calls


def test_short_query_preprocessor_changes_query_only_when_enabled():
    vectors = _ScoredVectors([_scored_chunk()])
    enabled = RAGGraph(
        vectors,
        _NoCallLLM(),
        top_k=4,
        short_query_rewrite_enabled=True,
    )
    disabled = RAGGraph(vectors, _NoCallLLM(), top_k=4)

    enabled_trace = enabled.retrieve_with_trace("AOF")
    disabled_trace = disabled.retrieve_with_trace("AOF")

    assert enabled_trace.search_query.startswith("用户搜索关键词：AOF")
    assert disabled_trace.search_query == "AOF"
    assert vectors.calls[0][0].startswith("用户搜索关键词：AOF")
    assert vectors.calls[1][0] == "AOF"
    assert enabled_trace.route == "rag"
    assert enabled_trace.domain == "redis"


def test_threshold_no_context_does_not_retry_even_with_history():
    vectors = _ScoredVectors([_scored_chunk(score=0.4)])
    llm = _GraderLLM([[True]])
    graph = RAGGraph(
        vectors,
        llm,
        top_k=4,
        retrieval_min_score=0.5,
        grader_enabled=True,
    )
    history = [HistoryTurn(role="user", content="Redis 持久化")]

    state = graph.run("这个博客用什么部署？", history)

    assert llm.rewrite_calls == 1
    assert llm.grade_calls == []
    assert llm.stream_calls == []
    assert state["no_answer"] is True
    assert state["retry_count"] == 0


def test_rag_graph_uses_langgraph_toolnode_and_records_tool_message():
    from langchain_core.messages import AIMessage, ToolMessage

    state = build_graph().run("这个博客用什么部署？")

    assert state["route"] == "rag"
    assert any(
        isinstance(message, AIMessage)
        and any(
            call.get("name") == "retrieve_blog_posts"
            for call in (message.tool_calls or [])
        )
        for message in state["messages"]
    )
    assert any(
        isinstance(message, ToolMessage) and message.name == "retrieve_blog_posts"
        for message in state["messages"]
    )
    assert state["answer"]


def test_fallback_router_sets_fallback_flag():
    class _BrokenRouter(FakeLLM):
        def classify(self, question):
            raise RuntimeError("router unavailable")

    vectors = _ScoredVectors([_scored_chunk()])
    graph = RAGGraph(vectors, _BrokenRouter(), top_k=4)
    trace = graph.retrieve_with_trace("AOF")

    assert trace.router_fallback is True
    assert trace.route == "rag"
    assert trace.domain == "redis"


class _ListRouter(FakeAgentModel):
    def decide(self, messages, tools):
        from langchain_core.messages import AIMessage

        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "list_blog_posts",
                    "args": {"limit": 5},
                    "id": "call-list",
                    "type": "tool_call",
                }
            ],
        )


class _FakeBlog:
    def iter_published_posts(self):
        yield {
            "id": "p1",
            "title": "Redis 学习笔记",
            "category": "Redis",
            "content": "Redis 持久化与缓存学习笔记",
        }
        yield {
            "id": "p2",
            "title": "MySQL 学习笔记",
            "category": "MySQL",
            "content": "MySQL 事务与索引学习笔记",
        }


def test_list_blog_posts_tool_feeds_contexts_and_citations():
    vectors = _ScoredVectors([])
    llm = _StreamingLLM()
    graph = RAGGraph(
        vectors,
        llm,
        top_k=4,
        agent_model=_ListRouter(llm),
        blog_repository=_FakeBlog(),
    )

    trace = graph.retrieve_with_trace("这个博客主要写什么？")
    events = list(graph.stream_answer("这个博客主要写什么？"))
    citations = [event.data for event in events if event.kind == "citation"]

    assert trace.route == "rag"
    assert trace.no_answer is False
    assert [chunk.title for chunk in trace.contexts] == [
        "Redis 学习笔记",
        "MySQL 学习笔记",
    ]
    assert vectors.calls == []
    assert [citation["postId"] for citation in citations] == ["p1"]


class _DirectAnswerRouter(FakeAgentModel):
    def decide(self, messages, tools):
        from langchain_core.messages import AIMessage

        return AIMessage(content="你好，我是 RengeTTT 的助手。")


def test_direct_router_content_is_reused_without_second_generation_call():
    llm = _NoCallLLM()
    vectors = _ScoredVectors([])
    graph = RAGGraph(
        vectors,
        llm,
        top_k=4,
        agent_model=_DirectAnswerRouter(llm),
    )

    events = list(graph.stream_answer("你好"))
    tokens = "".join(
        event.data["text"] for event in events if event.kind == "token"
    )
    state = graph.run("你好")

    assert tokens == "你好，我是 RengeTTT 的助手。"
    assert llm.calls == []
    assert state["answer"] == "你好，我是 RengeTTT 的助手。"
    assert "citation" not in [event.kind for event in events]


def test_stream_answer_emits_timing_log_without_content(caplog):
    caplog.set_level(logging.INFO)
    question = "这个博客用什么部署？"
    list(build_graph(_StreamingLLM()).stream_answer(question, request_id="r-timing"))

    lines = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("timing ")
    ]
    assert len(lines) == 1
    line = lines[0]
    for field in (
        "requestId=r-timing",
        "routeMs=",
        "retrieveMs=",
        "gradeMs=",
        "rewriteMs=",
        "firstTokenMs=",
        "totalMs=",
    ):
        assert field in line
    assert question not in caplog.text
    assert "这个博客使用 Nginx 部署" not in caplog.text
