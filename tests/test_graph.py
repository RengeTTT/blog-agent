from app.clients.embeddings import FakeEmbeddingProvider
from app.clients.llm import FakeLLM
from app.repositories.vector_repository import InMemoryVectorRepository
from app.schemas.documents import ChunkRecord
from app.graph.rag_graph import RAGGraph


def build_graph():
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
    return RAGGraph(vectors, FakeLLM(), top_k=4, max_context_chunks=4)


def test_graph_returns_answer_and_citation():
    state = build_graph().run("这个博客用什么部署？")
    assert state["answer"]
    assert state["citations"]
    assert state["citations"][0].url == "/post.html?id=p1"


def test_graph_refuses_without_context():
    embeddings = FakeEmbeddingProvider(64)
    vectors = InMemoryVectorRepository(embeddings)
    state = RAGGraph(vectors, FakeLLM()).run("没有任何上下文的问题")
    assert "没有找到" in state["answer"]
    assert state["citations"] == []