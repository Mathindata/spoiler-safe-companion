"""Where does search rank the passage holding a phrase? No API calls.

    python evals/find_passage.py "wrote with his left hand" --chapter 4 ^
        --query "How did Danglars disguise his handwriting?" --query "Danglars disguise handwriting"

First prints which chunks contain the phrase (by id), then, for each query, the rank of
those chunks in the top 10 (dense search, as the agent uses). "not in top 10" for the agent's
own queries means the fix belongs in search, not in the model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from retrieval_eval import contains  # noqa: E402

from companion.models import ReaderState  # noqa: E402
from companion.store.cli import load_chunks, open_retriever  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phrase")
    ap.add_argument("--chapter", type=int, required=True)
    ap.add_argument("--query", action="append", required=True)
    ap.add_argument("--book", type=int, default=1184)
    ap.add_argument("--mode", default="dense", choices=["dense", "hybrid", "bm25"])
    a = ap.parse_args()

    chunks, _ = load_chunks(a.book)
    holders = [c for c in chunks if c.chapter <= a.chapter and contains(c.text, a.phrase)]
    if not holders:
        sys.exit(f"no chunk up to chapter {a.chapter} contains {a.phrase!r} as one piece "
                 "(it may be split across two chunks)")
    ids = {c.id for c in holders}
    print(f"phrase found in: {', '.join(sorted(ids))}")
    for c in holders:
        i = " ".join(c.text.split()).lower().find(a.phrase.lower().split()[0])
        print(f"  {c.id}: ...{' '.join(c.text.split())[max(0, i - 150): i + 150]}...")

    r = open_retriever(a.book, dense=a.mode != "bm25")
    state = ReaderState(chapter=a.chapter)
    for q in a.query:
        hits = r.search(q, state, k=10, mode=a.mode)
        ranks = [n for n, h in enumerate(hits, 1) if h.chunk.id in ids]
        top = ", ".join(h.chunk.id for h in hits[:5])
        print(f"\n{q!r}\n  rank of the answer passage: {ranks or 'not in top 10'}\n  top 5: {top}")


if __name__ == "__main__":
    main()
