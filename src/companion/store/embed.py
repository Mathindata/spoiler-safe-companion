"""Text embedders: text -> unit vector, so that similar meaning gives a large dot product.

FastEmbedder   the real one: bge-small-en-v1.5 (384 dimensions), runs on CPU via ONNX,
               downloads about 70 MB on first use.
HashEmbedder   a stand-in for tests: hashes words into a fixed-size vector. It only
               captures shared words, not meaning, but needs no download.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
    dim: int

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    """bge-small via fastembed. bge models expect a short instruction before queries;
    fastembed's query_embed adds it, passage_embed does not."""
    kind = "fast"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", cache_dir: str = "data/models") -> None:
        from fastembed import TextEmbedding  # imported here: only needed for real runs

        self.model = TextEmbedding(model_name=model, cache_dir=cache_dir)
        self.dim = len(next(iter(self.model.query_embed(["probe"]))))

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed([text]))).tolist()


class HashEmbedder:
    """Bag of words hashed into `dim` buckets, L2-normalized. For tests only."""
    kind = "hash"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)
