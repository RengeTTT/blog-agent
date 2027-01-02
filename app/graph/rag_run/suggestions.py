from __future__ import annotations

import json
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


def _json_suggestions(text: str) -> list | None:
    candidates: list[str] = []
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S | re.I)
    if fenced:
        candidates.append(fenced.group(1).strip())
    candidates.append(text)

    for opening, closing in (("{", "}"), ("[", "]")):
        start = text.find(opening)
        end = text.rfind(closing)
        if start != -1 and end > start:
            candidates.append(text[start:end + 1])

    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        if isinstance(parsed, dict):
            parsed = parsed.get("suggestions")
        if isinstance(parsed, list):
            return parsed
    return None


def parse_suggestions(content: object) -> list[str]:
    """Parse a model reply that should contain a JSON suggestions array."""
    text = str(content or "").strip()
    if not text:
        return []

    values = _json_suggestions(text)
    if values is None:
        values = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
            and not line.strip().startswith("```")
            and not line.strip().startswith("{")
        ]
    return normalize_suggestions(values)
