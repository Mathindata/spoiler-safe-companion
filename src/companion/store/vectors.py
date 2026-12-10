"""Dense retrieval: chunks in Qdrant, searched by cosine similarity, filtered by chapter.

Qdrant runs three ways with the same code:
    ChunkIndex(embedder)                       in memory (tests)
    ChunkIndex(embedder, path="data/qdrant")   embedded, stored in a folder (development)
    ChunkIndex(embedder, url="http://...:6333") a Qdrant server (Docker, deployment)
    ChunkIndex(embedder, url=..., api_key=...) Qdrant Cloud (the library)

Two layouts:
    one book per collection (`build`): the original stores; no book in the filter.
    many books in one collection (`add_book`, multi_book=True): every point carries its
        book in the payload, and the filter is "book = b AND chapter <= c".

The chapter filter is applied inside the search (Qdrant's payload filter), so the top k
are the best k among visible chunks, never "the best k overall, minus the spoilers".
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from ..models import Chunk, ReaderState
from ..visibility import qdrant_filter
from .embed import Embedder


class ChunkIndex:
    def __init__(
        self, embedder: Embedder, path: str | None = None, url: str | None = None,
        collection: str = "chunks", api_key: str | None = None, multi_book: bool = False,
    ) -> None:
        self.embedder = embedder
        self.collection = collection
        self.multi_book = multi_book
        self.remote = bool(url)
        if url:
            self.client = QdrantClient(url=url, api_key=api_key, timeout=60)
        elif path:
            self.client = QdrantClient(path=path)
        else:
            self.client = QdrantClient(":memory:")

    def build(self, chunks: Sequence[Chunk], batch: int = 64, log=print) -> None:
        """(Re)create the collection and index every chunk with its chapter in the payload."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=self.embedder.dim,
                                               distance=models.Distance.COSINE),
        )
        for start in range(0, len(chunks), batch):
            part = chunks[start : start + batch]
            vectors = self.embedder.embed_passages([c.text for c in part])
            self.client.upsert(self.collection, points=[
                models.PointStruct(id=start + i, vector=v, payload=c.model_dump())
                for i, (c, v) in enumerate(zip(part, vectors, strict=True))
            ])
            log(f"  indexed {min(start + batch, len(chunks))}/{len(chunks)} chunks")

    # ------------------------------------------------------------------ many books

    @staticmethod
    def point_id(book: str, chunk_id: str) -> str:
        """Stable across rebuilds and unique across books (chunk ids repeat between books)."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"spoiler-safe/{book}/{chunk_id}"))

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=self.embedder.dim,
                                               distance=models.Distance.COSINE),
        )
        # Indexes on the two filter fields: a server filters through them instead of
        # scanning every payload. (The embedded mode has none, and warns.)
        for field, schema in (("book", models.PayloadSchemaType.KEYWORD),
                              ("chapter", models.PayloadSchemaType.INTEGER)):
            if self.remote:
                self.client.create_payload_index(self.collection, field, field_schema=schema)

    def _book_filter(self, book: str) -> models.Filter:
        return models.Filter(must=[models.FieldCondition(key="book", match=models.MatchValue(value=book))])

    def add_book(self, book: str, chunks: Sequence[Chunk], batch: int = 64, log=print) -> None:
        """Replace one book's points in the shared collection; other books are untouched."""
        self.ensure_collection()
        self.delete_book(book)
        for start in range(0, len(chunks), batch):
            part = [c.model_copy(update={"book": book}) for c in chunks[start : start + batch]]
            vectors = self.embedder.embed_passages([c.text for c in part])
            self.client.upsert(self.collection, points=[
                models.PointStruct(id=self.point_id(book, c.id), vector=v, payload=c.model_dump())
                for c, v in zip(part, vectors, strict=True)
            ])
            log(f"  {book}: indexed {min(start + batch, len(chunks))}/{len(chunks)} chunks")

    def delete_book(self, book: str) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete(self.collection, points_selector=models.FilterSelector(
                filter=self._book_filter(book)))

    def books(self) -> dict[str, int]:
        """Book key -> number of chunks stored (multi-book collections only)."""
        if not self.client.collection_exists(self.collection):
            return {}
        counts: dict[str, int] = {}
        offset = None
        while True:  # only the book field of each point, not its text
            points, offset = self.client.scroll(
                self.collection, with_payload=models.PayloadSelectorInclude(include=["book"]),
                with_vectors=False, limit=2048, offset=offset)
            for p in points:
                b = (p.payload or {}).get("book", "")
                counts[b] = counts.get(b, 0) + 1
            if offset is None:
                return counts

    def scroll(self, book: str | None = None) -> list[Chunk]:
        """Every stored chunk (of one book), payloads only, in id order."""
        out, offset = [], None
        while True:
            points, offset = self.client.scroll(
                self.collection, scroll_filter=self._book_filter(book) if book else None,
                with_payload=True, with_vectors=False, limit=512, offset=offset)
            out.extend(Chunk.model_validate(p.payload) for p in points)
            if offset is None:
                return sorted(out, key=lambda c: (c.chapter, c.position))

    # ------------------------------------------------------------------ common

    def count(self, book: str | None = None) -> int:
        if book:
            return self.client.count(self.collection, count_filter=self._book_filter(book)).count
        return self.client.count(self.collection).count

    def close(self) -> None:
        self.client.close()

    def search(self, query: str, state: ReaderState, k: int = 10) -> list[tuple[Chunk, float]]:
        """The k chunks closest to the query among chapters 1..state.chapter."""
        result = self.client.query_points(
            self.collection,
            query=self.embedder.embed_query(query),
            query_filter=models.Filter.model_validate(qdrant_filter(state, by_book=self.multi_book)),
            limit=k,
        )
        return [(Chunk.model_validate(p.payload), p.score) for p in result.points]
