from __future__ import annotations

import re

MAX_SUGGESTIONS = 3
MIN_SUGGESTIONS = 2
MAX_SUGGESTION_CHARS = 60

_PREFIX_RE = re.compile(r"^(?:[-*•]|\d+[.、)）])\s*")

SUGGESTION_SYSTEM_PROMPT = (
    "你是博客助手的后续追问推荐器。根据用户问题和助手回答，推断用户接下来最可能追问的 "
    "2-3 个独立问题。要求：使用中文；每条简短完整、可直接发送；不要重复已回答的内容；"
    "不要编造回答；不要编号或项目符号；只输出 JSON 对象，字段 suggestions 是字符串数组。"
)


def normalize_suggestions(values: object) -> list[str]:
    """Clean model suggestions and return 2-3 usable follow-up questions."""
    if not isinstance(values, (list, tuple)):
        return []

    result: list[str] = []
    seen: set[str] = set()
    for raw in values:
        if not isinstance(raw, str):
            continue
        text = " ".join(raw.split()).strip()
        text = _PREFIX_RE.sub("", text).strip()
        if not text:
            continue
        if len(text) > MAX_SUGGESTION_CHARS:
            text = text[:MAX_SUGGESTION_CHARS].rstrip()
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
        if len(result) >= MAX_SUGGESTIONS:
            break

    return result if len(result) >= MIN_SUGGESTIONS else []
