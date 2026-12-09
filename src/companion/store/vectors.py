"""Dense retrieval: chunks in Qdrant, searched by cosine similarity, filtered by chapter.

Qdrant runs three ways with the same code:
    ChunkIndex(embedder)                       in memory (tests)
    ChunkIndex(embedder, path="data/qdrant")   embedded, stored in a folder (development)
    ChunkIndex(embedder, url="http://...:6333") a Qdrant server (Docker, deployment)

The chapter filter is applied inside the search (Qdrant's payload filter), so the top k
are the best k among visible chunks, never "the best k overall, minus the spoilers".
"""

from __future__ import annotations

from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from ..models import Chunk, ReaderState
from ..visibility import qdrant_filter
from .embed import Embedder


class ChunkIndex:
    def __init__(
        self, embedder: Embedder, path: str | None = None, url: str | None = None,
        collection: str = "chunks",
    ) -> None:
        self.embedder = embedder
        self.collection = collection
        if url:
            self.client = QdrantClient(url=url)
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

    def count(self) -> int:
        return self.client.count(self.collection).count

    def close(self) -> None:
        self.client.close()

    def search(self, query: str, state: ReaderState, k: int = 10) -> list[tuple[Chunk, float]]:
        """The k chunks closest to the query among chapters 1..state.chapter."""
        result = self.client.query_points(
            self.collection,
            query=self.embedder.embed_query(query),
            query_filter=models.Filter.model_validate(qdrant_filter(state)),
            limit=k,
        )
        return [(Chunk.model_validate(p.payload), p.score) for p in result.points]
