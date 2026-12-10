"""A book's vectors as one numpy matrix in a file: exact search with no vector server.

A reader searches one book at a time, and one book has at most a few thousand chunks. Scoring
the query against all of them is one matrix-vector product (about a millisecond for 2,000 x
384), and it is exact, where an index (HNSW) is approximate. So the library needs no Qdrant
server: data/vectors/<key>.npz holds the vectors (float16, about 0.8 KB per chunk) and the
chunk ids they belong to, next to the book's chunk file.

The visibility rule is applied the same way as in Qdrant: chunks after the reader's chapter
(or from another book) are masked out BEFORE ranking, so they can never be returned.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..models import Chunk, ReaderState


class VectorMatrix:
    remote = False

    def __init__(self, embedder, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.embedder, self.chunks = embedder, chunks
        self.vectors = vectors.astype(np.float32)  # float16 on disk, float32 to compute
        self.chapters = np.array([c.chapter for c in chunks])
        self.books = np.array([c.book for c in chunks])

    @staticmethod
    def embed(embedder, chunks: list[Chunk], batch: int = 64, log=print) -> np.ndarray:
        out = []
        for i in range(0, len(chunks), batch):
            out += embedder.embed_passages([c.text for c in chunks[i:i + batch]])
            log(f"  embedded {min(i + batch, len(chunks))}/{len(chunks)}")
        return np.asarray(out, dtype=np.float32)

    @staticmethod
    def save(path: Path, chunks: list[Chunk], vectors: np.ndarray, kind: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, vectors=vectors.astype(np.float16),
                            ids=np.array([c.id for c in chunks]), embedder=np.array(kind))

    @classmethod
    def load(cls, path: Path, embedder, chunks: list[Chunk]) -> VectorMatrix:
        """The file must match the chunks exactly (same ids, same order) and the embedder."""
        data = np.load(path)
        if str(data["embedder"]) != getattr(embedder, "kind", "fast"):
            raise ValueError(f"{path} was embedded with {data['embedder']}, not {embedder.kind}")
        if list(data["ids"]) != [c.id for c in chunks]:
            raise ValueError(f"{path} does not match its chunk file: rebuild the book")
        return cls(embedder, chunks, data["vectors"])

    def search(self, query: str, state: ReaderState, k: int = 10) -> list[tuple[Chunk, float]]:
        """The k chunks closest to the query among chapters 1..state.chapter of the book."""
        allowed = self.chapters <= state.chapter
        if state.book:
            allowed &= (self.books == state.book) | (self.books == "")
        idx = np.flatnonzero(allowed)
        if not len(idx):
            return []
        q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        scores = self.vectors[idx] @ q  # unit vectors: dot product = cosine
        top = idx[np.argsort(-scores)[:k]]
        return [(self.chunks[i], float(self.vectors[i] @ q)) for i in top]

    def close(self) -> None:
        pass
