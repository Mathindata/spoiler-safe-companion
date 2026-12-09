"""Measure retrieval: recall@k for BM25, dense and hybrid, plus a spoiler check.

    python evals/retrieval_eval.py              (after `python -m companion.store.cli build`)
    python evals/retrieval_eval.py --k 3
    python evals/retrieval_eval.py --questions evals/agent_queries.jsonl   (the agent's own queries)

Each golden question has the reader's chapter c and a phrase from the book that answers it.
A question counts as found at k if any of the top-k chunks (searched as a reader at
chapter c) contains that phrase (matched like quotes in verify.py: form forgiven, words not).

    recall@k = questions found / questions

Also checked for every question and method: no returned chunk has chapter > c.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from companion.extract.verify import _find, _Normalized, _pieces
from companion.models import ReaderState
from companion.store.cli import DATA, load_chunks, make_embedder
from companion.store.keyword import BM25
from companion.store.retrieve import Retriever
from companion.store.vectors import ChunkIndex

# BM25 variants compared in one run: (stem, drop question words)
VARIANTS = {"plain": (False, False), "qwords": (False, True), "stem": (True, False), "both": (True, True)}

HERE = Path(__file__).parent


def contains(chunk_text: str, answer: str | list[str]) -> bool:
    """True if the chunk holds the answer, or any one of several acceptable answers."""
    text = _Normalized(chunk_text).text
    phrases = [answer] if isinstance(answer, str) else answer
    return any(_find(_pieces(p), text) is not None for p in phrases)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", type=int, default=1184)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--questions", default=str(HERE / "retrieval_questions.jsonl"))
    ap.add_argument("--no-dense", action="store_true", help="BM25 only (no embedding model)")
    args = ap.parse_args()

    qs = [json.loads(line) for line in Path(args.questions).read_text(encoding="utf-8").splitlines() if line]
    print("loading the index and the embedding model ...", flush=True)
    chunks, kind = load_chunks(args.book)
    index = None if args.no_dense else ChunkIndex(make_embedder(kind), path=str(DATA / "qdrant" / str(args.book)))
    # mode name -> (retriever, search mode)
    runs: dict[str, tuple[Retriever, str]] = {}
    for name, (stem, qwords) in VARIANTS.items():
        r = Retriever(BM25(chunks, stem=stem, question_words=qwords), index)
        runs[f"bm25-{name}"] = (r, "bm25")
        if index is not None:
            runs[f"hybrid-{name}"] = (r, "hybrid")
    if index is not None:
        runs["dense"] = (runs["bm25-plain"][0], "dense")
    modes = list(runs)

    found = {m: [] for m in modes}
    spoilers = []
    for n, q in enumerate(qs, 1):
        print(f"  question {n}/{len(qs)}", end="\r", flush=True)
        state = ReaderState(chapter=q["chapter"])
        for m in modes:
            retriever, mode = runs[m]
            hits = retriever.search(q["question"], state, k=args.k, mode=mode)
            rank = next((i for i, h in enumerate(hits, 1) if contains(h.chunk.text, q["answer_text"])), None)
            found[m].append(rank)
            spoilers += [(m, q["question"], h.chunk.id) for h in hits if h.chunk.chapter > state.chapter]

    print(f"{len(qs)} questions, top {args.k}")
    for m in modes:
        hit = [r for r in found[m] if r]
        mrr = sum(1 / r for r in hit) / len(qs)
        print(f"  {m:<13} recall@{args.k} = {len(hit)}/{len(qs)} = {len(hit) / len(qs):.0%}   MRR = {mrr:.2f}")
    print("\nPer question (rank of the first chunk with the answer, - = not in top k):")
    print("  columns: " + ", ".join(f"{i + 1}={m}" for i, m in enumerate(modes)))
    for q, *ranks in zip(qs, *(found[m] for m in modes), strict=True):
        cells = " ".join(f"{r or '-':>2}" for r in ranks)
        print(f"  ch {q['chapter']:>2}  {cells}   {q['question']}")
    out = HERE / "results" / f"retrieval_k{args.k}_{Path(args.questions).stem}_{date.today()}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "k": args.k, "questions": len(qs),
        "recall": {m: sum(1 for r in found[m] if r) / len(qs) for m in modes},
        "mrr": {m: sum(1 / r for r in found[m] if r) / len(qs) for m in modes},
        "ranks": [{"question": q["question"], "chapter": q["chapter"],
                   **{m: found[m][i] for m in modes}} for i, q in enumerate(qs)],
        "spoilers": len(spoilers),
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out}")
    if spoilers:
        print(f"\nSPOILER CHECK FAILED: {len(spoilers)} cases")
        for s in spoilers[:20]:
            print("  ", s)
        sys.exit(1)
    print("\nSpoiler check passed: no chunk past the reader's chapter.")


if __name__ == "__main__":
    main()
