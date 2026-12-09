"""Build the RAG stores and query them from the terminal.

    python -m companion.store.cli build --book 1184               chunk the book, embed, index
    python -m companion.store.cli search "why was Dantes arrested" --chapter 8
    python -m companion.store.cli search "Busoni" --chapter 8 --mode bm25
    python -m companion.store.cli profile "Danglars" --chapter 5
    python -m companion.store.cli relationship "Fernand" "Mercedes" --chapter 3
    python -m companion.store.cli timeline "Dantes" --chapter 10
    python -m companion.store.cli resolve "the old man" --chapter 2

    python -m companion.store.cli index --book 1184               re-embed saved chunks (no download)

Files: data/chunks/<book>.json (chunks), data/qdrant/<book>/ (vector index),
data/extraction/<book>/extractor/ (knowledge graph source).

With QDRANT_URL set (e.g. http://qdrant:6333 in docker compose) the vector index lives in a
Qdrant server, collection "book<id>", instead of the local folder.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ..ingest.chapters import split_chapters
from ..ingest.chunker import chunk_book
from ..ingest.gutenberg import load_book
from ..models import Chunk, ReaderState
from .graph import KnowledgeGraph
from .keyword import BM25
from .retrieve import Retriever
from .vectors import ChunkIndex

DATA = Path("data")


def chunks_path(book: int) -> Path:
    return DATA / "chunks" / f"{book}.json"


def make_embedder(kind: str):
    if kind == "hash":
        from .embed import HashEmbedder
        return HashEmbedder()
    from .embed import FastEmbedder
    return FastEmbedder()


def open_index(book: int, kind: str) -> ChunkIndex:
    """The vector index: a Qdrant server if QDRANT_URL is set, else the local folder."""
    url = os.environ.get("QDRANT_URL")
    if url:
        return ChunkIndex(make_embedder(kind), url=url, collection=f"book{book}")
    return ChunkIndex(make_embedder(kind), path=str(DATA / "qdrant" / str(book)))


def index(book: int) -> None:
    chunks, kind = load_chunks(book)
    idx = open_index(book, kind)
    idx.build(chunks)
    print(f"vector index: {idx.count()} points ({os.environ.get('QDRANT_URL') or DATA / 'qdrant' / str(book)})")


def build(book: int, expected: int | None, embedder_kind: str = "fast") -> None:
    chunks = chunk_book(split_chapters(load_book(book), expected=expected))
    path = chunks_path(book)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"embedder": embedder_kind,
                                "chunks": [c.model_dump() for c in chunks]}), encoding="utf-8")
    print(f"{len(chunks)} chunks from {max(c.chapter for c in chunks)} chapters -> {path}")
    index(book)


def load_chunks(book: int) -> tuple[list[Chunk], str]:
    path = chunks_path(book)
    if not path.exists():
        raise SystemExit(f"{path} not found: run `python -m companion.store.cli build` first")
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Chunk.model_validate(c) for c in data["chunks"]], data["embedder"]


def open_retriever(book: int, dense: bool = True) -> Retriever:
    chunks, kind = load_chunks(book)
    return Retriever(BM25(chunks), open_index(book, kind) if dense else None)


def open_graph(book: int, role: str = "extractor") -> KnowledgeGraph:
    return KnowledgeGraph.from_dir(DATA / "extraction" / str(book) / role)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--book", type=int, default=1184)
    b.add_argument("--expected", type=int, default=117)
    b.add_argument("--embedder", choices=["fast", "hash"], default="fast")
    sub.add_parser("index").add_argument("--book", type=int, default=1184)
    s = sub.add_parser("search")
    s.add_argument("query")
    for name, n in [("profile", 1), ("timeline", 1), ("resolve", 1), ("relationship", 2)]:
        p = sub.add_parser(name)
        p.add_argument("names", nargs=n)
    for name, p in sub.choices.items():
        if name not in ("build", "index"):
            p.add_argument("--chapter", type=int, required=True, help="how far the reader has read")
            p.add_argument("--book", type=int, default=1184)
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--mode", choices=["dense", "hybrid", "bm25"], default="dense")
    args = ap.parse_args()

    if args.cmd == "build":
        build(args.book, args.expected, args.embedder)
        return
    if args.cmd == "index":
        index(args.book)
        return
    state = ReaderState(chapter=args.chapter)
    if args.cmd == "search":
        r = open_retriever(args.book, dense=args.mode != "bm25")
        for i, h in enumerate(r.search(args.query, state, k=args.k, mode=args.mode), 1):
            ranks = ", ".join(f"{m} #{n}" for m, n in sorted(h.ranks.items()))
            text = " ".join(h.chunk.text.split())
            print(f"\n{i}. chapter {h.chunk.chapter} [{ranks}]\n   {text[:300]}...")
        return
    g = open_graph(args.book)
    if g.last_chapter and args.chapter > g.last_chapter:
        print(f"(knowledge extracted up to chapter {g.last_chapter} only)")
    fn = {"profile": g.character_profile, "timeline": g.timeline,
          "resolve": g.resolve_name, "relationship": g.relationship}[args.cmd]
    print(json.dumps(fn(*args.names, state), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
