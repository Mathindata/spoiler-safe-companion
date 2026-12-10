"""Run extraction on a Gutenberg book, resuming where the last run stopped.

    python -m companion.extract.run --book 1184 --expected 117
    python -m companion.extract.run --book 1184 --role gemma --upto 5
    python -m companion.extract.run --key crime-and-punishment     a library book (verified split)

Output: data/extraction/<book or key>/<role>/chNNN.json, one file per chapter (section).
For a library book the knowledge graph is used only if the manifest says graph = true.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from ..ingest.chapters import split_chapters
from ..ingest.gutenberg import load_book
from ..llm import ChatClient, DailyLimitReached, FallbackClient, LLMError, load_env, load_model
from .extractor import Extractor


def summarize(out_dir: Path) -> None:
    totals: Counter = Counter()
    for p in sorted(out_dir.glob("ch*.json")):
        totals.update(json.loads(p.read_text(encoding="utf-8"))["counts"])
    quotes = sum(totals[s] for s in ("verified", "not_found", "recalled", "too_short"))
    accepted = totals["link_accepted"] + totals["fact_accepted"]
    print("\nTotals so far:", dict(sorted(totals.items())))
    if quotes:
        print(f"quotes checked: {quotes}; recalled from memory: {totals['recalled']} "
              f"({totals['recalled'] / quotes:.1%}); names recalled: {totals['name_recalled']}")
        print(f"verified quotes rejected as unsupported: {totals['unsupported']}; "
              f"accepted links+facts: {accepted}")


def library_sections(key: str):
    """A library book's sections as chapters, exactly as `library verify` recorded them."""
    from ..library.__main__ import _split, _text
    from ..library.manifest import load_lock, load_manifest, text_hash

    specs, lock = load_manifest(), load_lock()
    if key not in specs or "sections" not in lock.get(key, {}):
        raise SystemExit(f"{key}: not a verified library book (inspect and verify it first)")
    text = _text(specs[key], lock)
    if text_hash(text) != lock[key]["hash"]:
        raise SystemExit(f"{key}: the text differs from the verified one")
    return [s.as_chapter() for s in _split(specs[key], text, expected=lock[key]["sections"]).sections]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", type=int, default=1184)
    ap.add_argument("--key", help="a library book from config/books.toml, split as verified")
    ap.add_argument("--expected", type=int, default=None, help="expected chapter count")
    ap.add_argument("--role", default="extractor,extractor_backup",
                    help="extractor model role(s), comma-separated; later ones take over if "
                         "the first fails (default: extractor,extractor_backup)")
    ap.add_argument("--upto", type=int, default=None, help="stop after this chapter")
    ap.add_argument("--restart-from", type=int, default=None,
                    help="delete saved results from this chapter on, and redo them")
    ap.add_argument("--judge-role", default="gemma_fast,gemma",
                    help="model role(s) for the meaning check, comma-separated: the first is "
                         "used, the next ones take over if it fails (default: gemma_fast,gemma)")
    ap.add_argument("--no-support-check", action="store_true",
                    help="skip the meaning check (one fewer call per chapter)")
    args = ap.parse_args()

    load_env()
    roles = [r.strip() for r in args.role.split(",") if r.strip()]
    cfg = load_model(roles[0])
    if args.key:
        chapters = library_sections(args.key)
        out = Path("data/extraction") / args.key / roles[0]
    else:
        chapters = split_chapters(load_book(args.book), expected=args.expected)
        out = Path("data/extraction") / str(args.book) / roles[0]
    if args.restart_from:
        for p in out.glob("ch*.json"):
            if int(p.stem[2:]) >= args.restart_from:
                p.unlink()
    judge_roles = [r.strip() for r in args.judge_role.split(",") if r.strip()]
    judge = None if judge_roles == roles[:1] else FallbackClient(
        [ChatClient(load_model(r)) for r in judge_roles])
    llm = FallbackClient([ChatClient(load_model(r)) for r in roles])
    ex = Extractor(llm, chapters, out, max_input_tokens=cfg.max_input_tokens,
                   check_support=not args.no_support_check, judge=judge)
    print(f"{len(chapters)} chapters; extractor {','.join(roles)}; "
          f"judge {','.join(judge_roles)}; output {out}")
    try:
        ex.run(upto=args.upto)
    except DailyLimitReached as err:
        print(f"\nStopped: {err}\nRun the same command again after midnight Pacific to continue.")
    except LLMError as err:
        print(f"\nStopped: the models did not answer ({err})\n"
              "Finished chapters are saved. Run the same command again later to continue.")
    summarize(out)


if __name__ == "__main__":
    main()
