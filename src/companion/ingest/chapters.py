"""Split a book into chapters.

Gutenberg texts usually start with a table of contents that repeats every
chapter heading. So each heading pattern can match twice: once in the contents,
once at the real chapter. We keep the *last* match for each chapter number,
then check the numbers run 1, 2, 3, ... with no gaps. If they do not, we stop
with an error instead of guessing: a wrong split would put text in the wrong
chapter, which is exactly the kind of mistake that leaks spoilers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING = re.compile(
    r"^[ \t]*chapter[ \t]+(?P<num>\d+|[ivxlcdm]+)\b\.?[ \t]*(?P<title>[^\n]*)$",
    re.IGNORECASE | re.MULTILINE,
)
_VOLUME = re.compile(r"^[ \t]*volume[ \t]+[\w ]+[ \t]*$", re.IGNORECASE | re.MULTILINE)

_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}


class SplitError(ValueError):
    pass


@dataclass(frozen=True)
class Chapter:
    number: int
    title: str
    text: str  # body only, heading removed


def _to_int(token: str) -> int:
    if token.isdigit():
        return int(token)
    values = [_ROMAN[ch] for ch in token.lower()]
    total = 0
    for v, nxt in zip(values, values[1:] + [0], strict=True):
        total += -v if v < nxt else v
    return total


def split_chapters(book: str, expected: int | None = None) -> list[Chapter]:
    last: dict[int, re.Match[str]] = {}
    for m in _HEADING.finditer(book):
        last[_to_int(m.group("num"))] = m  # later matches overwrite contents entries

    heads = sorted(last.values(), key=lambda m: m.start())
    numbers = [_to_int(m.group("num")) for m in heads]
    if not numbers:
        raise SplitError("no chapter headings found")
    if numbers != list(range(1, len(numbers) + 1)):
        raise SplitError(f"chapter numbers are not 1..n in order: {numbers[:20]}...")
    if expected is not None and len(numbers) != expected:
        raise SplitError(f"found {len(numbers)} chapters, expected {expected}")

    chapters = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(book)
        body = _VOLUME.sub("", book[m.end() : end]).strip("\n")
        chapters.append(Chapter(number=numbers[i], title=m.group("title").strip(" .-"), text=body))
    return chapters
