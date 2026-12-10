"""The library at run time: which books exist, and each book's search, guard index and graph.

Books are loaded on demand and at most `max_loaded` stay in memory (least recently used
goes first), so the server's memory grows with the books people are reading, not with the
size of the library. Vectors for all books live in one shared Qdrant collection, filtered by
book and chapter inside the search; a book's keyword index, name index and section labels
are built from its chunks when it is first asked for.

Where a book's chunks come from, in order: data/chunks/<file>.json if present (built on
this machine, or shipped in the image), else the shared collection (Qdrant Cloud).
Its vectors, in order: data/vectors/<key>.npz (exact search in memory, no server; the
default), else the shared Qdrant collection, else Monte Cristo's original local index.
With none of them, the book is searched by keywords only.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..guard.leak_guard import NameIndex
from ..models import Chunk
from .graph import KnowledgeGraph
from .keyword import BM25
from .retrieve import Retriever
from .vectors import ChunkIndex

DATA = Path("data")
COLLECTION = "library"


@dataclass(frozen=True)
class BookInfo:
    key: str
    title: str
    author: str
    sections: int


@dataclass
class LoadedBook:
    info: BookInfo
    chunks: list[Chunk]
    labels: list[str]  # labels[i - 1] = what the reader calls section i
    retriever: Retriever
    names: NameIndex
    graph: KnowledgeGraph | None

    def label(self, section: int) -> str:
        return self.labels[section - 1]


def labels_from(chunks: list[Chunk]) -> list[str]:
    """One label per section, from the chunks (the one-book stores have none: "Chapter n")."""
    by_section = {}
    for c in chunks:
        by_section.setdefault(c.chapter, c.label or f"Chapter {c.chapter}")
    n = max(by_section)
    if sorted(by_section) != list(range(1, n + 1)):
        raise ValueError("sections with no chunks: the stored book is incomplete")
    return [by_section[i] for i in range(1, n + 1)]


def load(info: BookInfo, chunks: list[Chunk], index: ChunkIndex | None,
         graph: KnowledgeGraph | None) -> LoadedBook:
    chunks = [c if c.book == info.key else c.model_copy(update={"book": info.key}) for c in chunks]
    return LoadedBook(info=info, chunks=chunks, labels=labels_from(chunks),
                      retriever=Retriever(BM25(chunks), index), names=NameIndex(chunks), graph=graph)


class Library:
    def __init__(self, books: dict[str, BookInfo], loader: Callable[[str], LoadedBook],
                 max_loaded: int = 3) -> None:
        self.info = books
        self._loader = loader
        self._loaded: OrderedDict[str, LoadedBook] = OrderedDict()
        self.max_loaded = max_loaded
        self.resources: list = []  # open Qdrant clients, closed by close()

    def close(self) -> None:
        """Close Qdrant now (an embedded client left to interpreter shutdown warns)."""
        for r in self.resources:
            r.close()
        self.resources.clear()

    def books(self) -> list[BookInfo]:
        return list(self.info.values())

    def default(self) -> str | None:
        return next(iter(self.info), None)

    def get(self, key: str) -> LoadedBook:
        if key not in self.info:
            raise KeyError(key)
        if key in self._loaded:
            self._loaded.move_to_end(key)
            return self._loaded[key]
        book = self._loader(key)
        self._loaded[key] = book
        while len(self._loaded) > self.max_loaded:
            self._loaded.popitem(last=False)
        return book

    @classmethod
    def single(cls, retriever: Retriever, graph: KnowledgeGraph | None, chunks: list[Chunk],
               title: str, key: str = "book", author: str = "") -> Library:
        """One book already in memory (tests, the original one-book setup)."""
        info = BookInfo(key, title, author, max(c.chapter for c in chunks))
        chunks = [c.model_copy(update={"book": key}) for c in chunks]
        book = LoadedBook(info, chunks, labels_from(chunks), retriever, NameIndex(chunks), graph)
        return cls({key: info}, lambda _k: book)


# ---------------------------------------------------------------------------- from disk / cloud


def read_chunk_file(path: Path) -> tuple[list[Chunk], str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Chunk.model_validate(c) for c in data["chunks"]], data.get("embedder", "fast")


def chunk_file(spec) -> Path:
    return DATA / "chunks" / (f"{spec.gutenberg}.json" if spec.legacy else f"{spec.key}.json")


def vector_file(key: str) -> Path:
    return DATA / "vectors" / f"{key}.npz"


def shared_index(embedder) -> ChunkIndex | None:
    """Qdrant Cloud (QDRANT_URL + QDRANT_API_KEY), else the local library folder if built."""
    if os.environ.get("QDRANT_URL"):
        return ChunkIndex(embedder, url=os.environ["QDRANT_URL"], api_key=os.environ.get("QDRANT_API_KEY"),
                          collection=os.environ.get("QDRANT_COLLECTION", COLLECTION), multi_book=True)
    folder = DATA / "qdrant" / COLLECTION
    if folder.exists():
        return ChunkIndex(embedder, path=str(folder), collection=COLLECTION, multi_book=True)
    return None


def from_environment(embedder=None, max_loaded: int = 3) -> Library:
    """The deployed library: the manifest's books that are actually stored somewhere.

    `embedder` must match how the vectors were made: the real one (bge-small) by default;
    a one-book legacy store uses the embedder named in its chunk file."""
    from ..library.manifest import load_lock, load_manifest
    from .cli import make_embedder

    if embedder is None:
        embedder = make_embedder("fast")
    specs, lock = load_manifest(), load_lock()
    shared = shared_index(embedder)
    in_shared: dict[str, int] = {}
    if shared is not None:
        try:
            in_shared = shared.books()
        except Exception as err:  # noqa: BLE001 - a paused or unreachable cluster
            # Keep serving: books with chunk files still answer, by keywords only.
            print(f"WARNING: the vector store did not answer ({err!r:.200}); "
                  "serving keyword search only", flush=True)
            shared.close()
            shared = None

    infos, sources = {}, {}
    for spec in specs.values():
        path = chunk_file(spec)
        if path.exists():
            sources[spec.key] = "file"  # (a vector file without its chunk file is not offered)
        elif in_shared.get(spec.key):
            sources[spec.key] = "shared"
        else:
            continue  # in the manifest, not built yet
        sections = lock.get(spec.key, {}).get("sections")
        if sections is None:  # the one-book store predates the lock: count from its chunks
            sections = len(labels_from(read_chunk_file(path)[0] if path.exists() else shared.scroll(spec.key)))
        infos[spec.key] = BookInfo(spec.key, spec.title, spec.author, int(sections))

    legacy_index: dict[str, ChunkIndex] = {}

    def index_for(spec) -> ChunkIndex | None:
        if in_shared.get(spec.key):
            return shared
        if spec.legacy and (DATA / "qdrant" / str(spec.gutenberg)).exists():
            # the original one-book index: one collection, no book field
            if spec.key not in legacy_index:
                kind = read_chunk_file(chunk_file(spec))[1]
                emb = embedder if kind == getattr(embedder, "kind", "fast") else make_embedder(kind)
                legacy_index[spec.key] = ChunkIndex(emb, path=str(DATA / "qdrant" / str(spec.gutenberg)))
                lib.resources.append(legacy_index[spec.key])
            return legacy_index[spec.key]
        return None

    def loader(key: str) -> LoadedBook:
        from .matrix import VectorMatrix

        spec = specs[key]
        chunks = read_chunk_file(chunk_file(spec))[0] if sources[key] == "file" else shared.scroll(key)
        chunks = [c if c.book == key else c.model_copy(update={"book": key}) for c in chunks]
        index = None
        if vector_file(key).exists():
            index = VectorMatrix.load(vector_file(key), embedder, chunks)
        graph = None
        gdir = DATA / "extraction" / str(spec.gutenberg if spec.legacy else key) / "extractor"
        if spec.graph and gdir.exists():
            graph = KnowledgeGraph.from_dir(gdir)
        return load(infos[key], chunks, index or index_for(spec), graph)

    lib = Library(infos, loader, max_loaded=max_loaded)
    if shared is not None:
        lib.resources.append(shared)
    return lib
