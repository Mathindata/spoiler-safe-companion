"""Hybrid retrieval: dense + BM25, fused by Reciprocal Rank Fusion (RRF).

Cosine similarities and BM25 scores live on different scales, so adding them is
meaningless. RRF uses ranks only:

    rrf(d) = sum over the result lists L that contain d of  1 / (K + rank_L(d)),  K = 60

A chunk ranked 1st by one list and absent from the other gets 1/61 = 0.0164; a chunk
ranked 3rd by both gets 2/63 = 0.0317. Agreement between the two methods wins, and K
keeps a single first place from dominating. No weights to tune.

This is the function the MCP tool `search_passages` will call.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import Chunk, ReaderState
from .keyword import BM25
from .vectors import ChunkIndex

RRF_K = 60


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # method -> rank (1 = best)


class SpoilerError(AssertionError):
    """A retrieved chunk lies beyond the reader's chapter. Must never happen."""


class Retriever:
    def __init__(self, bm25: BM25, index: ChunkIndex | None = None) -> None:
        self.bm25, self.index = bm25, index

    def close(self) -> None:
        if self.index is not None:
            self.index.close()

    def search(
        self, query: str, state: ReaderState, k: int = 5, mode: str = "dense", depth: int = 30,
    ) -> list[Hit]:
        """Top k chunks for the query among chapters 1..state.chapter.

        mode: "dense" (default: best recall@5 in evals/retrieval_eval.py, 19/20), "hybrid"
        or "bm25" (best for exact rare names). depth: results per method fed to the fusion.
        """
        if mode == "hybrid" and self.index is None:
            mode = "bm25"  # a book stored without vectors still answers by keywords
        lists: dict[str, list[Chunk]] = {}
        if mode in ("hybrid", "bm25"):
            lists["bm25"] = [c for c, _ in self.bm25.search(query, state, depth)]
        if mode in ("hybrid", "dense"):
            if self.index is None:
                raise ValueError("dense search needs a vector index")
            lists["dense"] = [c for c, _ in self.index.search(query, state, depth)]

        fused: dict[str, Hit] = {}
        for method, chunks in lists.items():
            for rank, chunk in enumerate(chunks, 1):
                hit = fused.setdefault(chunk.id, Hit(chunk, 0.0))
                hit.score += 1 / (RRF_K + rank)
                hit.ranks[method] = rank

        hits = sorted(fused.values(), key=lambda h: (-h.score, h.chunk.chapter, h.chunk.position))[:k]

        # Defense in depth: both searches filter already; this checks they did.
        for h in hits:
            if h.chunk.chapter > state.chapter:
                raise SpoilerError(f"chunk {h.chunk.id} is past chapter {state.chapter}")
            if state.book and h.chunk.book and h.chunk.book != state.book:
                raise SpoilerError(f"chunk {h.chunk.id} is from {h.chunk.book}, not {state.book}")
        return hits
