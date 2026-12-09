"""Keyword retrieval with BM25, written out in full.

For a query q (a bag of words) and a chunk d:

    score(q, d) = sum over words t in q of
                  idf(t) * f(t,d) * (k1 + 1) / ( f(t,d) + k1 * (1 - b + b * |d| / avgdl) )

    f(t,d)  how many times t occurs in d
    |d|     length of d in words; avgdl = average length over the searched chunks
    idf(t)  = ln(1 + (N - n_t + 0.5) / (n_t + 0.5)), N chunks searched, n_t of them contain t:
            large for rare words ("Busoni"), near zero for common ones ("said")
    k1      saturation: as f grows, the fraction tends to k1 + 1, so the 10th mention
            adds little over the 3rd (k1 = 1.5)
    b       length normalization: b = 1 divides fully by relative length, b = 0 ignores it
            (b = 0.75)

Spoiler safety goes beyond the filter: N, n_t and avgdl are computed over chapters
1..c only. Otherwise a name that becomes common later in the book would already get a
lower idf now, and its score would carry information from chapters the reader has not read.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence

from ..models import Chunk, ReaderState

# Words that say what KIND of answer is wanted, not what it is about. Dropped from
# queries only (option `question_words`), so "Where was he buried?" does not score every
# "where" in the book.
QUESTION_WORDS = frozenset(["how", "why", "where", "whom", "whose", "did", "does", "do", "which"])

STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "had", "has", "have", "he", "her", "him", "his", "i", "in", "is", "it", "its", "me", "my", "no", "not", "of", "on", "or", "our", "she", "so", "than", "that", "the", "their", "them", "then", "there", "they", "this", "to", "was", "we", "were", "what", "when", "which", "who", "will", "with", "would", "you", "your"]
)


_STEMMER = None


def _stem(word: str) -> str:
    """Snowball (Porter 2) English stemmer: "arrested" -> "arrest", "related" -> "relat"."""
    global _STEMMER
    if _STEMMER is None:
        import snowballstemmer
        _STEMMER = snowballstemmer.stemmer("english")
    return _STEMMER.stemWord(word)


def tokenize(text: str, stem: bool = False, drop: frozenset[str] = frozenset()) -> list[str]:
    """Lowercase words without accents, stopwords (and `drop`) removed, optionally stemmed."""
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and w not in drop]
    return [_stem(w) for w in words] if stem else words


class BM25:
    def __init__(
        self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75,
        stem: bool = False, question_words: bool = False,
    ) -> None:
        """stem: match word roots ("arrested" ~ "arrest"). question_words: drop how/why/where...
        from queries. Both off by default until the retrieval eval says otherwise."""
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.stem = stem
        self.query_drop = QUESTION_WORDS if question_words else frozenset()
        self.tf: list[Counter] = []
        self.length: list[int] = []
        self.postings: dict[str, list[int]] = defaultdict(list)  # word -> chunk indices
        for i, c in enumerate(self.chunks):
            counts = Counter(tokenize(c.text, stem=stem))
            self.tf.append(counts)
            self.length.append(sum(counts.values()))
            for word in counts:
                self.postings[word].append(i)

    def search(self, query: str, state: ReaderState, k: int = 10) -> list[tuple[Chunk, float]]:
        c = state.chapter
        visible = [i for i, ch in enumerate(self.chunks) if ch.chapter <= c]
        if not visible:
            return []
        n_docs = len(visible)  # statistics over chapters 1..c only
        avgdl = sum(self.length[i] for i in visible) / n_docs

        scores: dict[int, float] = defaultdict(float)
        for t in set(tokenize(query, stem=self.stem, drop=self.query_drop)):
            docs = [i for i in self.postings.get(t, ()) if self.chunks[i].chapter <= c]
            if not docs:
                continue
            idf = math.log(1 + (n_docs - len(docs) + 0.5) / (len(docs) + 0.5))
            for i in docs:
                f = self.tf[i][t]
                norm = 1 - self.b + self.b * self.length[i] / avgdl
                scores[i] += idf * f * (self.k1 + 1) / (f + self.k1 * norm)

        best = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [(self.chunks[i], s) for i, s in best]
