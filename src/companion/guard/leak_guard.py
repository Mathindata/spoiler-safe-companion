"""The leak guard: checks every answer before the reader sees it. Cheapest checks first.

1. Citations (code). Every cited reference must be evidence the tools returned in this
   session, from a chapter <= c. No citations is allowed only for "not revealed yet".
2. Future names (code, no model). NameIndex records, for each capitalized word used as a
   name in the book, the first chapter where it appears in mid-sentence (so "Yes" at the
   start of a sentence is not a name). An answer containing a name that first appears
   after chapter c is blocked: this is how a model's memory of the plot shows itself
   (e.g. "Louis Dantès" at chapter 2, when "Louis" first appears in chapter 10).
3. Support (LLM judge). Given only the cited evidence, which claims of the answer does it
   not state? Any such claim blocks the answer.

A failed check returns the reason, so the agent can try once more; the caller shows a safe
fallback if the retry fails too.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from ..llm import extract_json
from ..models import Chunk, ReaderState

_NAME = re.compile(r"[A-ZÀ-Ý][a-zà-ÿ]+(?:['’][a-z]+)?")
_SENTENCE_END = set(".!?\"“”‘’—:;([")


def _key(word: str) -> str:
    word = re.sub(r"['’]s$", "", word)
    return "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c)).lower()


def _is_sentence_start(text: str, pos: int) -> bool:
    i = pos - 1
    while i >= 0 and text[i] in " \t\r\n":
        i -= 1
    return i < 0 or text[i] in _SENTENCE_END


_WORD = re.compile(r"[a-zà-ÿ]+(?:['’][a-z]+)?")


class NameIndex:
    """First chapter where each name appears (capitalized, mid-sentence).

    A capitalized word counts as a name only if the book uses it capitalized mid-sentence
    more often than in lowercase. "When" appears capitalized mid-sentence now and then
    (after a dash or in a title) but "when" appears in lowercase thousands of times, so it
    is a common word, not a name. "Faria" never appears in lowercase, so it is a name.
    """

    def __init__(self, chunks: Iterable[Chunk]) -> None:
        first: dict[str, int] = {}
        capital: dict[str, int] = {}
        lower: dict[str, int] = {}
        for c in sorted(chunks, key=lambda c: (c.chapter, c.position)):
            for m in _NAME.finditer(c.text):
                if not _is_sentence_start(c.text, m.start()):
                    k = _key(m.group())
                    first.setdefault(k, c.chapter)
                    capital[k] = capital.get(k, 0) + 1
            for m in _WORD.finditer(c.text):
                if m.start() == 0 or not c.text[m.start() - 1].isalpha():
                    k = _key(m.group())
                    lower[k] = lower.get(k, 0) + 1
        self.first = {k: ch for k, ch in first.items() if lower.get(k, 0) < capital[k]}

    def future_names(self, text: str, state: ReaderState) -> list[tuple[str, int]]:
        """Names in `text` that the book only introduces after chapter c."""
        out = {}
        for m in _NAME.finditer(text):
            k = _key(m.group())
            ch = self.first.get(k)
            if ch is not None and ch > state.chapter:
                out[m.group()] = ch
        return sorted(out.items(), key=lambda x: x[1])


@dataclass(frozen=True)
class Evidence:
    ref: str
    chapter: int
    text: str


@dataclass(frozen=True)
class Verdict:
    ok: bool
    check: str  # "citations", "future_names", "support", or "passed"
    reason: str = ""


JUDGE_SYSTEM = """\
You check an answer about a novel against the evidence it cites.
List every claim in the ANSWER that the EVIDENCE does not state or directly imply.
Use only the evidence, never your own knowledge of the book.
Return one JSON object: {"unsupported": ["claim", ...]}  (an empty list if every claim is supported)."""


class LeakGuard:
    def __init__(self, names: NameIndex, judge=None) -> None:
        self.names, self.judge = names, judge

    def check(self, text: str, citations: list[str], not_found: bool,
              evidence: dict[str, Evidence], state: ReaderState) -> Verdict:
        # 1. citations
        if not citations and not not_found:
            return Verdict(False, "citations", "the answer cites no evidence; cite the refs you used")
        for ref in citations:
            ev = evidence.get(ref)
            if ev is None:
                return Verdict(False, "citations", f"'{ref}' was not returned by any tool in this session")
            if ev.chapter > state.chapter:
                return Verdict(False, "citations", f"'{ref}' is from chapter {ev.chapter}")
        # 2. future names
        future = self.names.future_names(text, state)
        if future:
            listed = ", ".join(f"{n} (first appears in chapter {ch})" for n, ch in future)
            return Verdict(False, "future_names",
                           f"the answer names what the reader cannot know yet: {listed}; remove it")
        # 3. support
        if self.judge is not None and citations:
            cited = "\n\n".join(f"[{r}] (chapter {evidence[r].chapter}) {evidence[r].text}" for r in citations)
            user = f"EVIDENCE\n{cited}\n\nANSWER\n{text}"
            for _ in range(2):
                try:
                    unsupported = extract_json(self.judge.complete(JUDGE_SYSTEM, user))["unsupported"]
                    break
                except (KeyError, TypeError, ValueError):
                    continue
            else:
                return Verdict(False, "support", "the support check could not be completed")
            if unsupported:
                return Verdict(False, "support",
                               "not stated by the cited evidence: " + "; ".join(map(str, unsupported)))
        return Verdict(True, "passed")
