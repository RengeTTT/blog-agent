from __future__ import annotations

import re

from app.schemas.chat import Citation
from app.schemas.documents import RetrievedChunk

_CITATION_RE = re.compile(r"\[(\d+)\]")


def _snippet(text: str, limit: int = 300) -> str | None:
    compact = " ".join(str(text or "").split())
    return compact[:limit] or None


def _clean_markers(answer: str, max_index: int) -> str:
    """Drop citation markers that do not map to a retrieved context."""

    def replace(match: re.Match) -> str:
        index = int(match.group(1))
        return match.group(0) if 1 <= index <= max_index else ""

    return _CITATION_RE.sub(replace, answer)


class _CitationMarkerFilter:
    """Stream-safe filter that never emits an out-of-range [n] marker.

    Markers can be split across token deltas, so a trailing ``[`` or
    ``[123`` is held until the next delta or the final flush.
    """

    def __init__(self, max_index: int) -> None:
        self.max_index = max_index
        self._pending = ""

    def feed(self, text: str) -> str:
        self._pending += str(text or "")
        return self._drain(final=False)

    def flush(self) -> str:
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> str:
        out: list[str] = []
        buffer = self._pending
        while buffer:
            start = buffer.find("[")
            if start < 0:
                out.append(buffer)
                buffer = ""
                break
            if start:
                out.append(buffer[:start])
                buffer = buffer[start:]

            end = buffer.find("]")
            if end < 0:
                body = buffer[1:]
                if final or (body and not body.isdigit()):
                    out.append(buffer)
                    buffer = ""
                else:
                    break
                continue

            body = buffer[1:end]
            valid = (
                body.isdigit()
                and len(body) <= 4
                and 1 <= int(body) <= self.max_index
            )
            if valid:
                out.append(buffer[: end + 1])
            buffer = buffer[end + 1:]
        self._pending = buffer
        return "".join(out)


def build_citation(context: RetrievedChunk) -> Citation:
    return Citation(
        postId=context.post_id,
        title=context.title,
        url=context.url,
        section=context.section or None,
        anchor=context.anchor,
        snippet=_snippet(context.text),
    )


def context_citations(contexts: list[RetrievedChunk]) -> list[Citation]:
    cited: list[Citation] = []
    seen: set[str] = set()
    for context in contexts:
        if not context.post_id or context.post_id in seen:
            continue
        seen.add(context.post_id)
        cited.append(build_citation(context))
    return cited


def validate_citations(
    answer: str,
    contexts: list[RetrievedChunk],
    route: str = "",
) -> list[Citation]:
    cited: list[Citation] = []
    seen: set[str] = set()
    for raw in _CITATION_RE.findall(answer):
        index = int(raw) - 1
        if index < 0 or index >= len(contexts):
            continue
        context = contexts[index]
        if context.post_id in seen:
            continue
        seen.add(context.post_id)
        cited.append(build_citation(context))
    # Some models paraphrase the retrieved context without emitting [n].
    # Keep RAG citations grounded in the actual filtered contexts instead
    # of returning an answer with zero visible sources.
    if not cited and route == "rag" and contexts and str(answer).strip():
        cited = context_citations(contexts)
    return cited
