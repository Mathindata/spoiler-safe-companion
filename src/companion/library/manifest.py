"""The library manifest (config/books.toml) and its lock file (config/library.lock.json).

The manifest is written by a person: which books, and how each marks its sections.
The lock file is written by the tools: each book's Gutenberg number once resolved, and its
section count once a person has checked the outline (`library verify`), with a hash of the
text so a changed download is noticed. A book is built only when it is verified.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

MANIFEST = Path("config/books.toml")
LOCK = Path("config/library.lock.json")


@dataclass(frozen=True)
class BookSpec:
    key: str
    title: str
    author: str
    gutenberg: int = 0
    levels: list[str] = field(default_factory=list)
    chapter: str = "chapter"
    epilogue: bool = False
    graph: bool = False
    legacy: bool = False  # built by the one-book pipeline (Monte Cristo)


def load_manifest(path: Path = MANIFEST) -> dict[str, BookSpec]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    books = {}
    for entry in data.get("book", []):
        spec = BookSpec(**entry)
        if spec.key in books:
            raise ValueError(f"duplicate book key {spec.key!r} in {path}")
        books[spec.key] = spec
    return books


def load_lock(path: Path = LOCK) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_lock(lock: dict[str, dict], path: Path = LOCK) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def gutenberg_id(spec: BookSpec, lock: dict[str, dict]) -> int:
    """The manifest's number wins; otherwise the one `library resolve` recorded."""
    return spec.gutenberg or int(lock.get(spec.key, {}).get("gutenberg", 0))


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
