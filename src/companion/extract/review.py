"""Write a human-readable review of extraction results.

    python -m companion.extract.review --book 1184 --upto 10

Writes data/extraction/<book>/<role>/review.txt (UTF-8) with, per chapter:
accepted facts and links in plain words, every rejected item with its reason
and quote, names the model knew from other chapters, and which models answered.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _name(names: dict[str, str], eid: str | None) -> str:
    return names.get(eid or "", str(eid))


def _fact(names: dict[str, str], f: dict) -> str:
    obj = _name(names, f["object"]) if f.get("object") else f.get("value")
    s = f"{_name(names, f['subject'])} {f['predicate'].replace('_', ' ')} {obj}"
    if f.get("stance") == "claimed":
        s += f" (according to {_name(names, f.get('claimed_by'))})"
    return s


def _quote(f: dict) -> str:
    ev = (f.get("evidence") or [{}])[0]
    return ev.get("quote", f.get("quote", ""))


def review(folder: Path, upto: int | None = None) -> str:
    files = sorted(folder.glob("ch*.json"))
    if upto:
        files = [p for p in files if int(p.stem[2:]) <= upto]
    chapters = [json.loads(p.read_text(encoding="utf-8")) for p in files]

    names: dict[str, str] = {}
    for ch in chapters:
        names.update({e["id"]: e["name"] for e in ch["entities"]})

    out: list[str] = []
    totals: Counter = Counter()
    for ch in chapters:
        k = ch["chapter"]
        totals.update(ch["counts"])
        out.append(f"\n{'=' * 70}\nCHAPTER {k}   models: {ch.get('models', {})}")
        if ch["entities"]:
            out.append("New entities: " + "; ".join(e["name"] for e in ch["entities"]))
        for x in ch["links"]:
            out.append(f"  LINK    {_name(names, x['a'])} = {_name(names, x['b'])}"
                       f"\n          \"{_quote(x)}\"")
        for f in ch["facts"]:
            out.append(f"  KEPT    {_fact(names, f)}\n          \"{_quote(f)}\"")
        for r in ch["rejected"]:
            reason, item = r["reason"], r["item"]
            if r["kind"] == "support":
                out.append(f"  UNSUPPORTED  {r.get('statement', '')}\n          \"{_quote(item)}\"")
            elif r["kind"] == "entity":
                where = f" (found in chapter {r['found_in']})" if r.get("found_in") else ""
                out.append(f"  NAME {reason}: {item.get('name')}{where}"
                           f"  [model id: {item.get('id')}]")
            elif r["kind"] == "quote":
                where = f" (found in chapter {r['found_in']})" if r.get("found_in") else ""
                out.append(f"  QUOTE {reason}{where}: \"{r.get('quote', '')}\"")
            elif r["kind"] in ("fact", "link"):
                out.append(f"  {r['kind'].upper()} {reason}: {json.dumps(item, ensure_ascii=False)}")
            else:
                out.append(f"  {r['kind'].upper()} {reason}: {item}")

    head = [f"Review of {len(chapters)} chapters in {folder}",
            "Totals: " + ", ".join(f"{k} {v}" for k, v in sorted(totals.items()))]
    return "\n".join(head + out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", type=int, default=1184)
    ap.add_argument("--role", default="extractor")
    ap.add_argument("--upto", type=int, default=None)
    args = ap.parse_args()
    folder = Path("data/extraction") / str(args.book) / args.role
    text = review(folder, args.upto)
    path = folder / "review.txt"
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path} ({text.count(chr(10))} lines). Attach that one file.")


if __name__ == "__main__":
    main()
