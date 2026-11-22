from __future__ import annotations

import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass
class TextChunk:
    section: str
    text: str
    index: int


def _heading(line: str) -> str | None:
    match = HEADING_RE.match(line.strip())
    return match.group(2).strip() if match else None


def chunk_markdown(
    content: str,
    target_chars: int = 500,
    max_chars: int = 700,
    overlap_chars: int = 80,
) -> list[TextChunk]:
    """Split Markdown into section-aware chunks with a small overlap."""
    text = str(content or "").replace("\r\n", "\n").strip()
    if not text:
        return []

    blocks: list[tuple[str, str]] = []
    current_section = ""
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        if buffer:
            blocks.append((current_section, "\n\n".join(buffer).strip()))
            buffer = []

    for line in text.split("\n"):
        heading = _heading(line)
        if heading:
            flush()
            current_section = heading
            continue
        if line.strip():
            buffer.append(line.rstrip())
        elif buffer:
            buffer.append("")
    flush()

    chunks: list[TextChunk] = []
    current = ""
    current_section = ""
    for section, block in blocks:
        if not block:
            continue
        if not current:
            current_section = section
        candidate = f"{current}\n\n{block}".strip() if current else block
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(TextChunk(current_section, current, len(chunks)))
            tail = current[-overlap_chars:] if overlap_chars else ""
            current = f"{tail}\n\n{block}".strip() if tail else block
            current_section = section
        else:
            current = block
            current_section = section
        while len(current) > max_chars:
            cut = current.rfind("\n", 0, max_chars)
            if cut < target_chars // 2:
                cut = max_chars
            piece = current[:cut].strip()
            if piece:
                chunks.append(TextChunk(current_section, piece, len(chunks)))
            current = current[max(0, cut - overlap_chars):].strip()

    if current:
        chunks.append(TextChunk(current_section, current, len(chunks)))
    return chunks