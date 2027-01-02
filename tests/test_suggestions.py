from app.graph.rag_run.suggestions import (
    MAX_SUGGESTION_CHARS,
    normalize_suggestions,
)


def test_normalize_suggestions_cleans_dedupes_and_caps():
    result = normalize_suggestions(
        [
            " 1. 能再详细解释一下吗？ ",
            "- 能再详细解释一下吗？",
            "2、还有哪些相关文章？",
            "3) 有没有示例？",
            "4. 第四条不会出现",
        ]
    )

    assert result == ["能再详细解释一下吗？", "还有哪些相关文章？", "有没有示例？"]


def test_normalize_suggestions_truncates_long_items():
    long_question = "问" * (MAX_SUGGESTION_CHARS + 10)
    result = normalize_suggestions([long_question, "能举个例子吗？"])

    assert len(result) == 2
    assert len(result[0]) == MAX_SUGGESTION_CHARS


def test_normalize_suggestions_requires_two_valid_items():
    assert normalize_suggestions([]) == []
    assert normalize_suggestions(["只有一个问题"]) == []
    assert normalize_suggestions(["", "   ", 123, "有效问题"]) == []
    assert normalize_suggestions("不是列表") == []


def test_normalize_suggestions_collapses_whitespace():
    result = normalize_suggestions(
        ["  能再\n详细说明一下吗？  ", "还有\t哪些文章？"]
    )

    assert result == ["能再 详细说明一下吗？", "还有 哪些文章？"]
