"""Cut chapters into chunks for retrieval.

Rules
-----
- Chunks are built from whole paragraphs, packed up to about `max_tokens`.
- A chunk never crosses a chapter boundary (each chapter is chunked alone).
- Consecutive chunks share `overlap` paragraphs, so a passage cut at a border
  can still be found whole.
- Each chunk's text is an exact slice of its chapter: chapter.text[start:end].
  That keeps citations checkable later.

Token counts are estimated as words x 1.3, close enough for packing.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from ..models import Chunk
from .chapters import Chapter

_PARAGRAPH = re.compile(r"(?:[^\n]*\S[^\n]*(?:\n|$))+")


def approx_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3) + 1


def paragraphs(text: str) -> list[tuple[int, int]]:
    """(start, end) offsets of each paragraph: runs of non-blank lines."""
    return [(m.start(), m.end()) for m in _PARAGRAPH.finditer(text)]


def chunk_chapter(chapter: Chapter, max_tokens: int = 400, overlap: int = 1) -> list[Chunk]:
    paras = paragraphs(chapter.text)
    sizes = [approx_tokens(chapter.text[s:e]) for s, e in paras]
    chunks: list[Chunk] = []
    i = 0
    while i < len(paras):
        j, total = i, 0
        # Take paragraphs while they fit; always take at least one.
        while j < len(paras) and (j == i or total + sizes[j] <= max_tokens):
            total += sizes[j]
            j += 1
        start, end = paras[i][0], paras[j - 1][1]
        pos = len(chunks)
        chunks.append(
            Chunk(
                id=f"ch{chapter.number:03d}-{pos:03d}",
                chapter=chapter.number,
                position=pos,
                char_start=start,
                char_end=end,
                text=chapter.text[start:end].rstrip("\n"),
            )
        )
        if j >= len(paras):
            break
        # Step back `overlap` paragraphs, but always move forward at least one.
        i = max(j - overlap, i + 1)
    return chunks


def chunk_book(chapters: Iterable[Chapter], **kwargs) -> list[Chunk]:
    return [c for ch in chapters for c in chunk_chapter(ch, **kwargs)]
