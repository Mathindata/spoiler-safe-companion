"""Download a Project Gutenberg plain-text book and strip the license text.

Runs on your machine; the result is cached in data/raw so the site is hit once.
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
USER_AGENT = "spoiler-safe-companion/0.1 (personal research project)"

_START = re.compile(r"^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.IGNORECASE | re.MULTILINE)
_END = re.compile(r"^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.IGNORECASE | re.MULTILINE)


def fetch(book_id: int, cache_dir: str | Path = "data/raw") -> Path:
    """Return the path to the cached raw text, downloading it if needed."""
    path = Path(cache_dir) / f"pg{book_id}.txt"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL.format(id=book_id), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        path.write_bytes(resp.read())
    return path


_MARKER = re.compile(r"(?<!\w)\d{3,4}m(?!\w)")


def clean_display(text: str) -> str:
    """Text for a reader: drop Gutenberg page/illustration markers like "0093m", fold spaces.

    The stored chapter text keeps them on purpose: extracted quotes point into it by
    character offset, and those offsets must stay valid. Only what is shown is cleaned.
    """
    return " ".join(_MARKER.sub(" ", text).split())


def strip_boilerplate(raw: str) -> str:
    """Keep only the text between the START and END markers; normalize newlines."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")
    start = _START.search(text)
    end = _END.search(text)
    if start:
        text = text[start.end() :]
        end = _END.search(text)
    if end:
        text = text[: end.start()]
    return text.strip("\n") + "\n"


def load_book(book_id: int, cache_dir: str | Path = "data/raw") -> str:
    return strip_boilerplate(fetch(book_id, cache_dir).read_text(encoding="utf-8"))
