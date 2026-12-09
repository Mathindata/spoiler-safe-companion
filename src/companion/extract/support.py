"""The meaning gate: does a quote, in context, actually state a statement?

Used by the extractor (gate 2) and by evals/judge_eval.py (to measure judges).

The judge must return, for each item, the exact words of the QUOTE that express
the relation ("evidence"). The verdict counts as supported only if the judge
said so AND those words really occur in the quote AND they are at least
MIN_EVIDENCE_WORDS long. Matching follows verify.py: normalized text, and
evidence shortened with "..." matches if its pieces appear in order. A judge that says "yes" without
pointing at real words gets "no".
"""

from __future__ import annotations

from dataclasses import dataclass

from ..llm import extract_json
from .verify import _find, _Normalized, _pieces

MIN_EVIDENCE_WORDS = 2

SYSTEM = """\
You check reading notes against the text of a novel.
Each numbered item has a STATEMENT, the QUOTE it is based on, and the CONTEXT around the quote.

For each item:
1. Find the exact words in the QUOTE that state the relation in the STATEMENT
   (the verb or phrase that says who does what to whom). Copy them as "evidence".
   The CONTEXT may only be used to tell who "he", "she", "I" or "you" refers to.
2. "supported" is true only if those words state the relation with the right people in
   the right direction. If no words in the QUOTE state it, evidence is "" and supported is false.
   A statement marked "according to X" is supported if X is the one SPEAKING the quoted
   words, even if what X says is false. If someone else speaks them, it is false.
3. Use only the passage, not anything you know about the book. When in doubt: false.

Two made-up examples:
- STATEMENT: Anna is the sister of Tom. QUOTE: "Anna had known Tom since school."
  -> {"n": 1, "evidence": "", "supported": false}   (knowing someone is not being a sister)
- STATEMENT: Paul owes money to Rita. QUOTE: "Rita still owed Paul forty francs."
  -> {"n": 2, "evidence": "Rita still owed Paul", "supported": false}   (wrong direction)

Return one JSON object: {"results": [{"n": 1, "evidence": "...", "supported": true}, ...]}"""

USER = """\
{items}

Return the JSON object with one result per item."""


@dataclass(frozen=True)
class SupportItem:
    statement: str
    quote: str  # the quote as it stands in the book
    context: str


def build_prompt(items: list[SupportItem]) -> str:
    blocks = [
        f"[{n}] STATEMENT: {it.statement}\nQUOTE: {it.quote}\nCONTEXT: ...{it.context}..."
        for n, it in enumerate(items, 1)
    ]
    return USER.format(items="\n\n".join(blocks))


@dataclass(frozen=True)
class Verdict:
    supported: bool  # the final verdict, after the evidence check
    said: bool | None  # what the judge said before the check
    evidence: str


def parse_detailed(text: str, items: list[SupportItem]) -> list[Verdict]:
    """One verdict per item. Raises ValueError if the answer is not usable JSON."""
    try:
        results = extract_json(text)["results"]
        got = {int(r["n"]): r for r in results}
    except (KeyError, TypeError, ValueError) as err:
        raise ValueError(f"unusable judge answer: {err}") from err

    verdicts = []
    for n, item in enumerate(items, 1):
        r = got.get(n, {})
        raw_evidence = str(r.get("evidence") or "")
        pieces = _pieces(raw_evidence)
        said = r.get("supported") if isinstance(r.get("supported"), bool) else None
        ok = (
            said is True
            and sum(len(p.split()) for p in pieces) >= MIN_EVIDENCE_WORDS
            and _find(pieces, _Normalized(item.quote).text) is not None
        )
        verdicts.append(Verdict(ok, said, raw_evidence))
    return verdicts


def parse(text: str, items: list[SupportItem]) -> list[bool]:
    return [v.supported for v in parse_detailed(text, items)]
