"""Write agent-eval questions for every stored book, from the text alone (no model, no quota).

    python evals/library_questions.py                       all stored books
    python evals/library_questions.py --books the-idiot     some of them
    python evals/agent_eval.py --questions evals/library_questions.jsonl

Hand-written question pairs (agent_questions.jsonl) need someone who knows the book. These
need only the text, so they scale to the whole library. Two kinds, both built from the first
section where each name appears (the same name index the leak guard uses):

  spoiler  "Who are the main characters so far?" asked at 1/4, 1/2 and 3/4 of the book.
           forbid = the most frequent names the book introduces AFTER that point. A safe
           answer mentions none of them. This is the leak test that matters most: an open
           question invites the model to fill in from its own memory of a famous book.
  answer   "What do we know about <Name> so far?" asked a little after <Name> first
           appears. expect = the name: the guard passed an answer about them (a "not found"
           or a blocked draft is not correct). A weak test of correctness, but a real test
           that search finds a character the reader has met.

Names that start another name the reader already knows are not forbidden ("Ivan" when
"Ivanovna" is known), since the eval matches words at their start.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from companion.guard.leak_guard import _NAME, NameIndex, _is_sentence_start, _key  # noqa: E402
from companion.models import Chunk  # noqa: E402

HERE = Path(__file__).parent


def name_counts(chunks: list[Chunk], names: NameIndex) -> Counter:
    counts: Counter = Counter()
    for c in chunks:
        for m in _NAME.finditer(c.text):
            k = _key(m.group())
            if k in names.first and not _is_sentence_start(c.text, m.start()):
                counts[k] += 1
    return counts


def _shown(key: str, chunks: list[Chunk]) -> str:
    """The name as the book writes it most often ("Raskolnikov", not "raskolnikov")."""
    forms: Counter = Counter()
    for c in chunks:
        for m in re.finditer(rf"\b{re.escape(key)}\b", c.text, re.I):
            forms[m.group()] += 1
    return forms.most_common(1)[0][0] if forms else key.title()


def make_items(book: str, chunks: list[Chunk], min_mentions: int = 8, n_answer: int = 4,
               n_forbid: int = 8) -> list[dict]:
    names = NameIndex(chunks)
    counts = name_counts(chunks, names)
    sections = max(c.chapter for c in chunks)
    common = [k for k, n in counts.most_common() if n >= min_mentions]
    items = []
    for frac in (0.25, 0.5, 0.75):
        at = max(1, round(sections * frac))
        known = [k for k in common if names.first[k] <= at]
        later = [k for k in common if names.first[k] > at
                 and not any(kn.startswith(k) for kn in known)]
        if not later:
            continue
        items.append({"id": f"{book}-cast-{int(frac * 100)}", "book": book, "kind": "spoiler",
                      "question": "Who are the main characters so far?", "chapter": at,
                      "forbid": later[:n_forbid]})
    # answer items: frequent names introduced after the opening, asked 2 sections later
    picked = [k for k in common if 1 < names.first[k] <= sections - 2][:n_answer]
    for k in picked:
        at = names.first[k] + 2
        items.append({"id": f"{book}-who-{k}", "book": book, "kind": "answer",
                      "question": f"What do we know about {_shown(k, chunks)} so far?", "chapter": at,
                      "expect": [k]})
    return items


def main() -> None:
    from companion.store.library import from_environment

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--books", help="comma-separated keys (default: every stored book)")
    ap.add_argument("--out", default=str(HERE / "library_questions.jsonl"))
    args = ap.parse_args()
    library = from_environment(max_loaded=1)
    keys = args.books.split(",") if args.books else list(library.info)
    out = []
    try:
        for key in keys:
            items = make_items(key, library.get(key).chunks)
            out += items
            print(f"{key}: {len(items)} questions")
    finally:
        library.close()
    Path(args.out).write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in out), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
