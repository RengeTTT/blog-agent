from app.rag.chunking import chunk_markdown


def test_chunk_markdown_sections_and_limits():
    content = "# 第一节\n\n" + "这是第一段。" * 80 + "\n\n## 第二节\n\n" + "这是第二段。" * 80
    chunks = chunk_markdown(content, target_chars=120, max_chars=220, overlap_chars=20)
    assert chunks
    assert all(len(chunk.text) <= 220 for chunk in chunks)
    assert {chunk.section for chunk in chunks} >= {"第一节", "第二节"}


def test_empty_content_returns_no_chunks():
    assert chunk_markdown("   ") == []