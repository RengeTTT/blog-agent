from app.rag.chunking import chunk_markdown, slugify


def test_chunk_markdown_sections_and_limits():
    content = "# 第一节\n\n" + "这是第一段。" * 80 + "\n\n## 第二节\n\n" + "这是第二段。" * 80
    chunks = chunk_markdown(content, target_chars=120, max_chars=220, overlap_chars=20)
    assert chunks
    assert all(len(chunk.text) <= 220 for chunk in chunks)
    assert {chunk.section for chunk in chunks} >= {"第一节", "第二节"}


def test_empty_content_returns_no_chunks():
    assert chunk_markdown("   ") == []


def test_slugify_matches_frontend_rules():
    assert slugify("4.2 AOF（追加日志持久化）") == "42-aof追加日志持久化"
    assert slugify("L1. 两数之和(简单)") == "l1-两数之和简单"
    assert slugify("1.1 Redis 介绍：SQL 与 NoSQL 的区别") == "11-redis-介绍sql-与-nosql-的区别"
    assert slugify("🚀 快速开始") == "快速开始"
    assert slugify("C++ 与 C#") == "c-与-c"
    assert slugify("   ") == "section"


def test_anchors_are_unique_and_follow_document_order():
    content = (
        "# 目录\n\nintro\n\n"
        "## 目录\n\nbody\n\n"
        "## 目录\n\nbody2\n"
    )
    chunks = chunk_markdown(content)

    assert [chunk.anchor for chunk in chunks] == ["目录", "目录-2", "目录-3"]


def test_fenced_code_comments_are_not_headings():
    content = (
        "# 标题\n\n"
        "```bash\n"
        "# 启动 MySQL 服务\n"
        "echo hi\n"
        "```\n\n"
        "## 真实章节\n\n正文\n"
    )
    chunks = chunk_markdown(content)

    assert {chunk.section for chunk in chunks} == {"标题", "真实章节"}
    assert "# 启动 MySQL 服务" in chunks[0].text
    assert all(chunk.section != "启动 MySQL 服务" for chunk in chunks)


def test_heading_only_document_is_indexed():
    chunks = chunk_markdown("# hello,world")

    assert len(chunks) == 1
    assert chunks[0].section == "hello,world"
    assert chunks[0].anchor == "helloworld"
    assert chunks[0].text == "hello,world"


def test_long_section_does_not_cross_heading():
    content = "# A\n\n" + "A" * 400 + "\n\n## B\n\n" + "B" * 400
    chunks = chunk_markdown(content, target_chars=100, max_chars=200, overlap_chars=20)

    assert {chunk.section for chunk in chunks} == {"A", "B"}
    assert all(chunk.text.strip("A") == "" for chunk in chunks if chunk.section == "A")
    assert all(chunk.text.strip("B") == "" for chunk in chunks if chunk.section == "B")


def test_inline_markdown_heading_uses_rendered_text():
    content = "## **Bold** `code` 与 [link](https://example.com)\n\n正文"
    chunks = chunk_markdown(content)

    assert chunks[0].section == "Bold code 与 link"
    assert chunks[0].anchor == "bold-code-与-link"


def test_preamble_without_heading_has_no_anchor():
    chunks = chunk_markdown("前言内容\n\n## 章节\n\n正文")

    assert chunks[0].section == ""
    assert chunks[0].anchor is None
    assert chunks[0].text == "前言内容"
    assert chunks[1].section == "章节"
    assert chunks[1].anchor == "章节"