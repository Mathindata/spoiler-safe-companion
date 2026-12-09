"""Measure a judge (the meaning gate) on hand-labelled items.

    python evals/judge_eval.py --role extractor
    python evals/judge_eval.py --role gemma

Each item in support_labels.jsonl has a statement, the quote it rests on, the
chapter, and a human label: true if the quote states it, false if not.
The judge sees exactly what it sees during extraction (statement, quote, context).

Reported, treating "reject" as the judge's job:
  caught          bad items the judge rejected        (higher is better)
  wrongly kept    bad items the judge accepted        (these become wrong notes)
  wrongly dropped good items the judge rejected       (lost knowledge, but safe)
  unusable        answers that were not valid JSON twice (counted apart: an
                  unusable answer is a failure, not a catch)
Borderline items are listed but left out of the scores.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from companion.extract import support
from companion.extract.verify import Status, Verifier
from companion.ingest.chapters import split_chapters
from companion.ingest.gutenberg import load_book
from companion.llm import ChatClient, LLMError, load_env, load_model

CONTEXT = 300
BATCH = 12
HERE = Path(__file__).parent


def load_items(book_id: int, labels_path: Path):
    chapters = {c.number: c.text for c in split_chapters(load_book(book_id))}
    verifier = Verifier(chapters)
    labels = [json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines() if line]
    items = []
    for lab in labels:
        c = verifier.check(lab["quote"], lab["chapter"])
        if c.status is not Status.VERIFIED:
            sys.exit(f"label quote not found in chapter {lab['chapter']}: {lab['quote'][:60]}...")
        text = chapters[lab["chapter"]]
        lo, hi = max(0, c.start - CONTEXT), c.end + CONTEXT
        items.append(support.SupportItem(lab["statement"], text[c.start:c.end], text[lo:hi]))
    return labels, items


def judge_all(client, items, log=print):
    """One support.Verdict per item, or None where the answer was unusable twice."""
    verdicts = []
    n_batches = -(-len(items) // BATCH)
    for b in range(0, len(items), BATCH):
        batch = items[b : b + BATCH]
        prompt = support.build_prompt(batch)
        log(f"  batch {b // BATCH + 1}/{n_batches}: waiting for the judge ...", flush=True)
        for attempt in range(2):
            try:
                answer = client.complete(support.SYSTEM, prompt)
                log(f"  batch {b // BATCH + 1}/{n_batches}: answered in "
                    f"{getattr(client, 'last_seconds', 0):.0f} s", flush=True)
                verdicts += support.parse_detailed(answer, batch)
                break
            except ValueError:
                if attempt == 1:
                    verdicts += [None] * len(batch)
    return verdicts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, help="model role in config/models.toml")
    ap.add_argument("--book", type=int, default=1184)
    ap.add_argument("--labels", default=str(HERE / "support_labels.jsonl"))
    args = ap.parse_args()

    load_env()
    cfg = load_model(args.role)
    labels, items = load_items(args.book, Path(args.labels))
    try:
        verdicts = judge_all(ChatClient(cfg), items)
    except LLMError as err:
        sys.exit(f"The judge model did not answer ({err}). Free-tier models get busy; try later.")

    usable = [(lab, v) for lab, v in zip(labels, verdicts, strict=True) if v is not None]
    unusable = len(labels) - len(usable)
    scored = [(lab, v) for lab, v in usable if not lab["borderline"]]
    bad = [(lab, v) for lab, v in scored if not lab["label"]]
    good = [(lab, v) for lab, v in scored if lab["label"]]
    caught = sum(not v.supported for _, v in bad)
    dropped = sum(not v.supported for _, v in good)

    print(f"judge: {args.role} ({cfg.model}); {len(scored)} scored items; "
          f"{sum(lab['borderline'] for lab in labels)} borderline; {unusable} unusable answers")
    print(f"  caught          {caught}/{len(bad)} bad items")
    print(f"  wrongly kept    {len(bad) - caught}/{len(bad)}")
    print(f"  wrongly dropped {dropped}/{len(good)} good items")
    print("\nDisagreements with the human label:")
    for lab, v in zip(labels, verdicts, strict=True):
        if v is None:
            print(f"  [unusable answer] {lab['statement']}")
        elif v.supported != lab["label"]:
            tag = "borderline " if lab["borderline"] else ""
            why = (f'judge said {v.said}, evidence "{v.evidence}"'
                   + (" (failed the evidence check)" if v.said and not v.supported else ""))
            print(f"  [{tag}human={lab['label']}] {lab['statement']}\n      {why}")

    out = HERE / "results" / f"judge_{args.role}_{date.today()}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "role": args.role, "model": cfg.model, "caught": caught, "bad": len(bad),
        "wrongly_dropped": dropped, "good": len(good), "unusable": unusable,
        "verdicts": [
            {"statement": lab["statement"], "label": lab["label"],
             "judge": None if v is None else v.supported,
             "said": None if v is None else v.said,
             "evidence": None if v is None else v.evidence}
            for lab, v in zip(labels, verdicts, strict=True)
        ],
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
