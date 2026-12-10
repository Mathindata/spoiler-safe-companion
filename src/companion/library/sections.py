"""Split a classic novel into sections in reading order, for any common heading style.

A section is what a reader calls a chapter. The bookmark is its index in reading order,
1..N; the reader sees a label such as "Part 2, Chapter 3". Books differ in how they mark
sections, so each book's manifest entry names the words to look for:

    levels  = ["part"]            containers above chapters, outermost first
                                  (["part", "book"] for Part > Book > Chapter)
    chapter = "chapter"           sections are headed "CHAPTER IV" / "Chapter 4" / "Chapter Four"
    chapter = "bare"              sections are headed by a numeral alone on a line: "IV" or "4"
    chapter = "either"            both (e.g. "CHAPTER I" in the novel, bare "I" in its epilogue)
    epilogue = true               "EPILOGUE" / "FIRST EPILOGUE" are top-level containers

The rules, all from the one-book splitter:

1. A heading is a short line with a blank line (or the start) before it.
2. A table of contents repeats every heading, so each heading key (its container path
   plus its chapter number) keeps its LAST occurrence: the real one, after the contents.
3. Inside each container, chapter numbers must run 1, 2, 3, ... with no gaps. If not, stop
   with an error instead of guessing: a wrong split puts text in the wrong section, which
   is exactly how spoilers leak.
4. A confirmed section count (from `library inspect`, checked by a person) must match.

Front matter before the first section (title page, preface, contents) is not a section.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..ingest.chapters import Chapter

_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
          "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
          "eighteen", "nineteen"]
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}
_ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
_WORDNUM = r"(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?|" + "|".join(_UNITS[1:]) + r")"
_NUM = rf"(?P<num>\d+|[ivxlcdm]+|{_WORDNUM})"


class SplitError(ValueError):
    pass


def to_int(token: str) -> int:
    """'12', 'XII', 'twelve', 'Twenty-Three' -> int."""
    t = token.strip().lower()
    if t.isdigit():
        return int(t)
    if t and all(ch in _ROMAN for ch in t):
        values = [_ROMAN[ch] for ch in t]
        return sum(-v if v < nxt else v for v, nxt in zip(values, values[1:] + [0], strict=True))
    parts = re.split(r"[- ]", t)
    if len(parts) == 1 and parts[0] in _UNITS:
        return _UNITS.index(parts[0])
    if parts[0] in _TENS:
        return _TENS[parts[0]] + (_UNITS.index(parts[1]) if len(parts) > 1 else 0)
    raise ValueError(f"not a number: {token!r}")


@dataclass(frozen=True)
class Heading:
    start: int  # offset of the heading line
    end: int  # offset just after it (start of the body)
    level: str  # "part", "book", "epilogue" or "chapter"
    number: int
    title: str


@dataclass(frozen=True)
class Section:
    index: int  # 1..N in reading order: the reader's bookmark
    label: str  # "Part 2, Chapter 3"
    path: tuple[tuple[str, int], ...]
    title: str
    text: str

    def as_chapter(self) -> Chapter:
        """The one-book chunker works on Chapter objects; a section is one."""
        return Chapter(number=self.index, title=self.title, text=self.text)


@dataclass
class Outline:
    sections: list[Section]
    warnings: list[str] = field(default_factory=list)


def _patterns(levels: list[str], chapter: str, epilogue: bool):
    out = []
    for level in levels:
        out.append((level, re.compile(rf"^{level}\b[\s.:]*{_NUM}\b[\s.:\-]*(?P<title>.*)$", re.I)))
    if epilogue:
        out.append(("epilogue", re.compile(
            r"^(?:(?P<ord>first|second|third)\s+)?epilogue\b[\s.:\-]*(?P<title>.*)$", re.I)))
    if chapter not in ("chapter", "bare", "either"):
        raise ValueError(f"chapter style must be 'chapter', 'bare' or 'either', not {chapter!r}")
    if chapter in ("chapter", "either"):
        out.append(("chapter", re.compile(rf"^chapter\b[\s.:]*{_NUM}\b[\s.:\-]*(?P<title>.*)$", re.I)))
    if chapter in ("bare", "either"):
        # Upper-case roman or digits, alone on the line ("I" as a word is never a heading here:
        # the line must be only the numeral, and the next line must be blank).
        out.append(("bare", re.compile(r"^(?P<num>[IVXLCDM]+|\d+)\.?$")))
    return out


def find_headings(text: str, levels: list[str], chapter: str = "chapter",
                  epilogue: bool = False) -> list[Heading]:
    pats = _patterns(levels, chapter, epilogue)
    lines = text.split("\n")
    out, offset = [], 0
    for i, line in enumerate(lines):
        start, stripped = offset, line.strip()
        offset += len(line) + 1
        if not stripped or len(stripped) > 100:
            continue
        if i > 0 and lines[i - 1].strip():
            continue  # rule 1: a blank line (or the start) before a heading
        for level, pat in pats:
            m = pat.match(stripped)
            if not m:
                continue
            if level == "bare":
                if i + 1 < len(lines) and lines[i + 1].strip():
                    break
                level = "chapter"
            if level == "epilogue":
                number = _ORDINAL.get((m.group("ord") or "first").lower(), 1)
            else:
                try:
                    number = to_int(m.group("num"))
                except ValueError:
                    break
            title = (m.groupdict().get("title") or "").strip(" .-:")
            out.append(Heading(start, offset, level, number, title))
            break
    return out


def _label(path: tuple[tuple[str, int], ...]) -> str:
    words = []
    for level, n in path:
        if level == "epilogue":
            words.append("Epilogue" if n == 1 else f"Epilogue {n}")
        else:
            words.append(f"{level.capitalize()} {n}")
    return ", ".join(words)


def split_sections(text: str, levels: list[str] | None = None, chapter: str = "chapter",
                   epilogue: bool = False, expected: int | None = None,
                   min_words: int = 40) -> Outline:
    levels = [lv.lower() for lv in (levels or [])]
    order = (["epilogue"] if epilogue else []) + levels  # an epilogue replaces the top level
    heads = find_headings(text, levels, chapter, epilogue)
    if not any(h.level == "chapter" for h in heads):
        raise SplitError("no section headings found: check the chapter style in the manifest")

    # Walk the headings, tracking the current container path.
    current: dict[str, int] = {}
    keyed: dict[tuple, Heading] = {}
    for h in heads:
        if h.level == "chapter":
            path = tuple((lv, current[lv]) for lv in order if lv in current)
            keyed[path + (("chapter", h.number),)] = h  # rule 2: the last occurrence wins
            continue
        if h.level == "epilogue" or (levels and h.level == levels[0]):
            current = {}  # a new top-level container resets everything below it
        else:
            for lv in levels[levels.index(h.level) + 1:]:
                current.pop(lv, None)
        current[h.level] = h.number

    kept = sorted(keyed.items(), key=lambda kv: kv[1].start)

    # Some texts never print the first container's heading ("BOOK I." missing, "BOOK II."
    # present): the chapters before the first container then have no container. When the
    # first top-level container in the text is number 2, those chapters are its number 1.
    if levels:
        top = levels[0]
        firsts = [dict(k[:-1]).get(top) for k, _ in kept if top in dict(k[:-1])]
        if firsts and firsts[0] == 2:
            kept = [((((top, 1),) + k) if not k[:-1] else k, h) for k, h in kept]

    # Rule 3: inside each container, chapters run 1..n in reading order.
    runs: dict[tuple, list[int]] = {}
    for key, _h in kept:
        runs.setdefault(key[:-1], []).append(key[-1][1])
    for container, numbers in runs.items():
        if numbers != list(range(1, len(numbers) + 1)):
            where = _label(container) or "the book"
            raise SplitError(f"in {where}, chapter numbers are not 1..n in order: {numbers[:25]}")

    # Container headings inside the real text end the section before them.
    first_start = kept[0][1].start
    stops = sorted([h.start for h in heads if h.level != "chapter" and h.start > first_start]
                   + [h.start for _, h in kept])
    sections, warnings = [], []
    for i, (key, h) in enumerate(kept, 1):
        end = next((s for s in stops if s > h.start), len(text))
        body = text[h.end:end].strip("\n")
        label = _label(key)
        if len(body.split()) < min_words:
            warnings.append(f"section {i} ({label}) has only {len(body.split())} words")
        sections.append(Section(index=i, label=label, path=key, title=h.title, text=body))

    if expected is not None and len(sections) != expected:
        raise SplitError(f"found {len(sections)} sections, expected {expected}")
    return Outline(sections, warnings)
