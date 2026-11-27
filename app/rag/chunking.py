from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass

HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


@dataclass
class TextChunk:
    section: str
    text: str
    index: int
    anchor: str | None = None


@dataclass(frozen=True)
class _Heading:
    level: int
    text: str
    anchor: str


def slugify(text: str) -> str:
    """Mirror blog-nginx html/js/main.js slugify() exactly.

    lowercase -> whitespace to '-' -> keep Unicode letters/numbers/_/-
    -> collapse '-' -> trim '-' -> fallback 'section'.
    """
    value = str(text or "").strip().lower()
    value = re.sub(r"[\s\u3000]+", "-", value)
    value = "".join(
        ch
        for ch in value
        if ch in ("-", "_") or unicodedata.category(ch)[0] in ("L", "N")
    )
    value = re.sub(r"-{2,}", "-", value).strip("-")
    return value or "section"


def _plain_heading(text: str) -> str:
    """Approximate the rendered heading textContent used by the frontend."""
    value = str(text or "")
    value = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", value)
    value = re.sub(r"<[^>]+>", "", value)
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = re.sub(r"\*\*(.+?)\*\*", r"\1", value)
    value = re.sub(r"__(.+?)__", r"\1", value)
    value = re.sub(r"~~(.+?)~~", r"\1", value)
    value = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"\1", value)
    value = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", value)
    value = re.sub(r"\\([\\`*{}\[\]()#+\-.!_>])", r"\1", value)
    value = html.unescape(value)
    return " ".join(value.split()).strip()


def _unique_anchor(base: str, used: set[str]) -> str:
    anchor = base
    suffix = 1
    while anchor in used:
        suffix += 1
        anchor = f"{base}-{suffix}"
    used.add(anchor)
    return anchor


def _parse_sections(text: str) -> list[tuple[_Heading | None, str]]:
    sections: list[tuple[_Heading | None, str]] = []
    buffer: list[str] = []
    heading: _Heading | None = None
    used_anchors: set[str] = set()
    fence_char = ""
    fence_len = 0

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if heading is not None or body:
            sections.append((heading, body))
        buffer.clear()

    for raw_line in text.split("\n"):
        line = raw_line.rstrip()
        stripped = line.lstrip()

        if fence_char:
            buffer.append(line)
            if stripped.startswith(fence_char * fence_len):
                fence_char = ""
                fence_len = 0
            continue

        fence = FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)
            fence_char = marker[0]
            fence_len = len(marker)
            buffer.append(line)
            continue

        match = HEADING_RE.match(line)
        if match:
            flush()
            plain = _plain_heading(match.group(2))
            if not plain:
                heading = None
                continue
            anchor = _unique_anchor(slugify(plain), used_anchors)
            heading = _Heading(len(match.group(1)), plain, anchor)
            continue

        buffer.append(line)

    flush()
    return sections


def _split_text(
    text: str,
    target_chars: int,
    max_chars: int,
    overlap_chars: int,
) -> list[str]:
    remaining = text.strip()
    pieces: list[str] = []
    while len(remaining) > max_chars:
        cut = remaining.rfind("\n", 0, max_chars)
        if cut < target_chars // 2:
            cut = max_chars
        piece = remaining[:cut].strip()
        if piece:
            pieces.append(piece)
        step = max(1, cut - overlap_chars)
        remaining = remaining[step:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def chunk_markdown(
    content: str,
    target_chars: int = 500,
    max_chars: int = 700,
    overlap_chars: int = 80,
) -> list[TextChunk]:
    """Split Markdown into one-heading-section chunks with frontend-parity anchors.

    Heading detection ignores fenced code blocks, so code comments starting with
    '#' do not become sections. Long sections are split again without crossing
    the heading boundary. A document that contains only headings still produces
    one chunk (e.g. the short '# hello,world' post).
    """
    text = str(content or "").replace("\r\n", "\n").strip()
    if not text:
        return []

    sections = _parse_sections(text)
    chunks: list[TextChunk] = []
    for heading, body in sections:
        if not body:
            continue
        for piece in _split_text(body, target_chars, max_chars, overlap_chars):
            chunks.append(
                TextChunk(
                    section=heading.text if heading else "",
                    text=piece,
                    index=len(chunks),
                    anchor=heading.anchor if heading else None,
                )
            )

    if not chunks:
        headings = [heading for heading, _ in sections if heading is not None]
        if headings:
            chunks.append(
                TextChunk(
                    section=headings[0].text,
                    text="\n".join(heading.text for heading in headings),
                    index=0,
                    anchor=headings[0].anchor,
                )
            )
    return chunks