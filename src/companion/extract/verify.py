"""Quote verification: no verified quote, no fact.

The extractor (an LLM) returns facts with supporting quotes. Nothing it says is
trusted until its quote is found in the text of the chapter it claims.

Matching
--------
Both the quote and the chapter are normalized the same way:
lowercase, one kind of quote mark, one kind of dash, Gutenberg _italic_
underscores removed, and every run of whitespace collapsed to one space.
The words themselves must then match exactly. A quote shortened with "..."
matches if every piece (at least MIN_PIECE_WORDS words) appears in order,
each piece starting within MAX_GAP characters of the end of the previous one.

Recall detection
----------------
While extracting chapter k the model is shown only chapter k. If a quote is
missing from chapter k but present in another chapter, the model reproduced
the book from memory. Such evidence is rejected and reported as RECALLED,
because it measures parametric leakage directly.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum

from ..models import Evidence, Fact, IdentityLink

MIN_QUOTE_WORDS = 5
MIN_PIECE_WORDS = 4
MAX_GAP = 400  # characters (normalized) allowed between pieces of an elided quote

# Quote marks are dropped entirely (models often drop them inside dialogue);
# apostrophes go too, on both sides alike, so "don't" matches "dont".
_CHAR_MAP = {
    "‘": "", "’": "", "‛": "", "′": "", "`": "", "'": "",
    "“": "", "”": "", "„": "", "″": "", '"': "",
    # Every dash, hyphen included, becomes a space: "week--so", "week — so" and
    # "In an hour?—inquired" all match their book forms. Words must still match.
    "—": " ", "–": " ", "‒": " ", "−": " ", "-": " ",
    "…": "...", "_": "",
}
_ELLIPSIS = re.compile(r"\s*(?:\.\s*){3,}\s*|\s*\[\s*\.\.\.\s*\]\s*")


class Status(str, Enum):
    VERIFIED = "verified"
    TOO_SHORT = "too_short"
    NOT_FOUND = "not_found"
    RECALLED = "recalled"  # found word for word, but in a chapter the model was not shown


@dataclass(frozen=True)
class Check:
    status: Status
    start: int | None = None  # offsets in the ORIGINAL chapter text
    end: int | None = None
    found_in: int | None = None  # for RECALLED: the chapter where the quote really is


class _Normalized:
    """Normalized text plus a map from each normalized char to its original index."""

    def __init__(self, text: str) -> None:
        out: list[str] = []
        index: list[int] = []
        prev_space = True
        for i, ch in enumerate(unicodedata.normalize("NFC", text)):
            rep = _CHAR_MAP.get(ch, ch)
            # Drop accents: "Dantès" -> "Dantes".
            rep = "".join(
                c for c in unicodedata.normalize("NFD", rep) if not unicodedata.combining(c)
            )
            for r in rep:
                if r.isspace():
                    if prev_space:
                        continue
                    r = " "
                    prev_space = True
                else:
                    prev_space = False
                out.append(r.lower())
                index.append(i)
        self.text = "".join(out).strip()
        lead = len("".join(out)) - len("".join(out).lstrip())
        self.index = index[lead : lead + len(self.text)]

    def span(self, start: int, end: int) -> tuple[int, int]:
        return self.index[start], self.index[end - 1] + 1


def _pieces(quote: str) -> list[str]:
    return [p for p in (_Normalized(x).text for x in _ELLIPSIS.split(quote)) if p]


def _find(pieces: list[str], hay: str) -> tuple[int, int] | None:
    """Find all pieces in order, each starting within MAX_GAP of the previous end."""
    first = pieces[0]
    start = hay.find(first)
    while start != -1:
        pos, ok = start + len(first), True
        for piece in pieces[1:]:
            nxt = hay.find(piece, pos)
            if nxt == -1 or nxt - pos > MAX_GAP:
                ok = False
                break
            pos = nxt + len(piece)
        if ok:
            return start, pos
        start = hay.find(first, start + 1)
    return None


class Verifier:
    """Verifies quotes against a book given as {chapter number: chapter text}."""

    def __init__(self, chapters: Mapping[int, str]) -> None:
        self._raw = dict(chapters)
        self._norm = {n: _Normalized(t) for n, t in self._raw.items()}

    def check(self, quote: str, chapter: int) -> Check:
        pieces = _pieces(quote)
        words = sum(len(p.split()) for p in pieces)
        if not pieces or words < MIN_QUOTE_WORDS:
            return Check(Status.TOO_SHORT)
        if len(pieces) > 1 and min(len(p.split()) for p in pieces) < MIN_PIECE_WORDS:
            return Check(Status.TOO_SHORT)

        norm = self._norm.get(chapter)
        if norm is not None and (hit := _find(pieces, norm.text)):
            start, end = norm.span(*hit)
            return Check(Status.VERIFIED, start, end)

        for n in sorted(self._norm):
            if n != chapter and _find(pieces, self._norm[n].text):
                return Check(Status.RECALLED, found_in=n)
        return Check(Status.NOT_FOUND)

    def check_name(self, name: str, chapter: int) -> Check:
        """Is this name in the chapter as a whole word? (No length rule: names are short.)"""
        target = _Normalized(name).text
        if not target:
            return Check(Status.TOO_SHORT)
        pattern = re.compile(rf"(?<!\w){re.escape(target)}(?!\w)")
        norm = self._norm.get(chapter)
        if norm is not None and (m := pattern.search(norm.text)):
            start, end = norm.span(m.start(), m.end())
            return Check(Status.VERIFIED, start, end)
        for n in sorted(self._norm):
            if n != chapter and pattern.search(self._norm[n].text):
                return Check(Status.RECALLED, found_in=n)
        return Check(Status.NOT_FOUND)

    def verify_evidence(self, ev: Evidence) -> tuple[Evidence, Check]:
        c = self.check(ev.quote, ev.chapter)
        ok = c.status is Status.VERIFIED
        return ev.model_copy(
            update={"verified": ok, "char_start": c.start if ok else None,
                    "char_end": c.end if ok else None}
        ), c


@dataclass
class Report:
    """Counts per status, plus every rejected quote for inspection."""

    counts: Counter = field(default_factory=Counter)
    rejected: list[tuple[str, Evidence, Check]] = field(default_factory=list)  # (item id, ev, check)

    @property
    def recall_rate(self) -> float:
        """Share of checked quotes that came from the model's memory."""
        total = sum(self.counts.values())
        return self.counts[Status.RECALLED] / total if total else 0.0


def verify_items(
    items: Iterable[Fact | IdentityLink], verifier: Verifier, report: Report | None = None
) -> tuple[list[Fact | IdentityLink], list[Fact | IdentityLink], Report]:
    """Verify every quote. Return (accepted, rejected, report).

    An item is accepted if at least one quote verifies; its reveal chapter is
    then the earliest verified chapter. Items with no verified quote are
    returned as rejected and never reach the stores.
    """
    report = report or Report()
    accepted, rejected = [], []
    for item in items:
        new_evidence = []
        for ev in item.evidence:
            checked, c = verifier.verify_evidence(ev)
            report.counts[c.status] += 1
            if c.status is not Status.VERIFIED:
                item_id = getattr(item, "id", None) or f"{item.a}={item.b}"
                report.rejected.append((item_id, ev, c))
            new_evidence.append(checked)
        new_item = item.model_copy(update={"evidence": new_evidence})
        (accepted if new_item.reveal_chapter is not None else rejected).append(new_item)
    return accepted, rejected, report
