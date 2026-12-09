"""Chapter-by-chapter extraction with verification gates.

For chapter k the model sees only chapter k plus notes built from items that
were *accepted* for chapters 1..k-1. Since accepted items all have verified
reveal chapters < k, the notes themselves can never carry a spoiler.

Every candidate item passes these gates, or is rejected with a reason:
  schema      the JSON parses into the expected shape (one retry with the error)
  name        a new entity's name occurs in chapter k as a whole word
  reference   every entity id a link or fact uses exists
  quote       the quote is verified in chapter k (see verify.py; recall is flagged)

Results are written one file per chapter, so a run can stop (daily limit) and
resume from the first missing chapter.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from ..ingest.chapters import Chapter
from ..ingest.chunker import approx_tokens, paragraphs
from ..models import Entity, EntityKind, Evidence, Fact, IdentityLink, ReaderState, Stance
from ..visibility import identity_groups, visible_facts
from . import prompts, support
from .verify import Report, Status, Verifier, verify_items

MAX_NOTE_FACTS = 60


class Completer(Protocol):
    def complete(self, system: str, user: str, json_mode: bool = True) -> str: ...


# --------------------------------------------------- raw model output (lenient)


class _Raw(BaseModel):
    model_config = ConfigDict(extra="ignore")


class RawEntity(_Raw):
    id: str
    name: str
    kind: EntityKind = EntityKind.CHARACTER
    description: str = ""


class RawLink(_Raw):
    a: str
    b: str
    quote: str


class RawFact(_Raw):
    subject: str
    predicate: str
    object: str | None = None
    value: str | None = None
    stance: Stance = Stance.NARRATED
    claimed_by: str | None = None
    supersedes: str | None = None
    quote: str


class RawExtraction(_Raw):
    entities: list[RawEntity] = []
    identity_links: list[RawLink] = []
    facts: list[RawFact] = []


def parse_json(text: str) -> RawExtraction:
    """Accept a bare object or one wrapped in ``` fences."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("no JSON object found")
    return RawExtraction.model_validate(json.loads(m.group(0)))


def slugify(s: str) -> str:
    """Lowercase ascii id: "Château d’If" -> "chateau-d-if" (accents dropped, not dashed)."""
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "entity"


def _within_one_edit(a: str, b: str) -> bool:
    """True if a and b differ by at most one insertion, deletion or substitution."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = j = edits = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
        else:
            edits += 1
            if edits > 1:
                return False
            if len(a) == len(b):
                i += 1
        j += 1
    return edits + (len(b) - j) + (len(a) - i) <= 1


# ------------------------------------------------------------------ knowledge


@dataclass
class Knowledge:
    """Everything accepted so far."""

    entities: dict[str, Entity] = field(default_factory=dict)
    links: list[IdentityLink] = field(default_factory=list)
    facts: dict[str, Fact] = field(default_factory=dict)

    def add(self, entities: list[Entity], links: list[IdentityLink], facts: list[Fact]) -> None:
        self.entities.update({e.id: e for e in entities})
        self.links.extend(links)
        self.facts.update({f.id: f for f in facts})

    def resolve(self, ref: str | None) -> str | None:
        """Map an id the model wrote to a known entity id, only if exactly one matches.

        Exact id first; then the slugged form; then any entity whose id or name
        contains all the words of `ref` (so "dantes" finds "edmond-dantes" when no
        other entity has "dantes" in it). Safe: it only points at known entities.
        """
        if ref is None:
            return None
        if ref in self.entities:
            return ref
        s = slugify(ref)
        if s in self.entities:
            return s
        words = set(s.split("-"))
        matches = [
            e.id for e in self.entities.values()
            if words <= set(e.id.split("-")) | set(slugify(e.name).split("-"))
        ]
        if len(matches) == 1:
            return matches[0]
        if matches:
            return None  # ambiguous
        # Near miss, e.g. "dant-s" (a model dropping the è) for "dantes": one edit
        # apart once dashes are removed, ids of 5+ letters, and only if unique.
        compact = s.replace("-", "")
        if len(compact) < 5:
            return None
        near = [e.id for e in self.entities.values()
                if _within_one_edit(compact, e.id.replace("-", ""))]
        return near[0] if len(near) == 1 else None

    def notes(self, upto: int, chapter_text: str) -> str:
        """Notes as of chapter `upto`, focused on entities named in the coming chapter."""
        if upto < 1 or not self.entities:
            return "(nothing yet: this is the first chapter)"
        state = ReaderState(chapter=upto)
        lines = ["Entities (id | name | kind | description):"]
        for e in self.entities.values():
            lines.append(f"- {e.id} | {e.name} | {e.kind.value} | {e.description[:120]}")

        groups: dict[str, list[str]] = {}
        for eid, g in identity_groups(self.entities.values(), self.links, state).items():
            groups.setdefault(g, []).append(eid)
        merged = [sorted(ids) for ids in groups.values() if len(ids) > 1]
        lines.append("Known to be the same: " + ("; ".join(" = ".join(m) for m in merged) or "none"))

        low = chapter_text.lower()
        mentioned = {e.id for e in self.entities.values() if e.name.lower() in low}
        current = [
            v.fact for v in visible_facts(self.facts.values(), state)
            if v.current and (v.fact.subject in mentioned or v.fact.object in mentioned)
        ][-MAX_NOTE_FACTS:]
        lines.append("Current facts about entities named in this chapter (id: statement):")
        for f in current:
            obj = f.object or f.value
            who = f" (claimed by {f.claimed_by})" if f.stance is Stance.CLAIMED else ""
            lines.append(f"- {f.id}: {f.subject} {f.predicate} {obj}{who}")
        return "\n".join(lines)


# ------------------------------------------------------------------ extractor


@dataclass
class ChapterResult:
    chapter: int
    entities: list[Entity]
    links: list[IdentityLink]
    facts: list[Fact]
    rejected: list[dict]
    counts: Counter
    raw: list[str]
    models: dict = field(default_factory=dict)  # which models actually answered

    def to_json(self) -> str:
        return json.dumps(
            {
                "chapter": self.chapter,
                "entities": [e.model_dump(mode="json") for e in self.entities],
                "links": [x.model_dump(mode="json") for x in self.links],
                "facts": [f.model_dump(mode="json") for f in self.facts],
                "rejected": self.rejected,
                "counts": dict(self.counts),
                "models": self.models,
                "raw": self.raw,
            },
            indent=1, ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, text: str) -> ChapterResult:
        d = json.loads(text)
        return cls(
            chapter=d["chapter"],
            entities=[Entity.model_validate(e) for e in d["entities"]],
            links=[IdentityLink.model_validate(x) for x in d["links"]],
            facts=[Fact.model_validate(f) for f in d["facts"]],
            rejected=d["rejected"], counts=Counter(d["counts"]), raw=d["raw"],
            models=d.get("models", {}),
        )


class Extractor:
    def __init__(
        self, llm: Completer, chapters: list[Chapter], out_dir: str | Path,
        max_input_tokens: int = 60000, check_support: bool = True,
        judge: Completer | None = None,
    ) -> None:
        self.llm = llm
        self.judge = judge or llm  # the meaning gate; ideally a different model
        self.check_support = check_support
        self.chapters = {c.number: c for c in chapters}
        self.verifier = Verifier({c.number: c.text for c in chapters})
        self.out = Path(out_dir)
        self.max_input_tokens = max_input_tokens
        self.knowledge = Knowledge()

    # -- files

    def _path(self, k: int) -> Path:
        return self.out / f"ch{k:03d}.json"

    def load_done(self) -> int:
        """Rebuild knowledge from saved chapters 1, 2, ... ; return the last one done."""
        self.knowledge = Knowledge()
        k = 0
        while self._path(k + 1).exists():
            r = ChapterResult.from_json(self._path(k + 1).read_text(encoding="utf-8"))
            self.knowledge.add(r.entities, r.links, r.facts)
            k += 1
        return k

    # -- one chapter

    def _parts(self, chapter: Chapter, budget: int) -> list[str]:
        """Split a chapter into paragraph-aligned parts that fit the token budget."""
        parts, cur, size = [], [], 0
        for s, e in paragraphs(chapter.text):
            p = chapter.text[s:e]
            t = approx_tokens(p)
            if cur and size + t > budget:
                parts.append("".join(cur))
                cur, size = [], 0
            cur.append(p)
            size += t
        if cur:
            parts.append("".join(cur))
        return parts or [chapter.text]

    # Room for the notes, the prompt and later notes growth inside the same chapter.
    MARGIN = 300
    MIN_PART = 100

    def text_budget(self, k: int) -> int:
        """Tokens left for chapter text after the prompt and the notes."""
        notes = self.knowledge.notes(k - 1, self.chapters[k].text)
        overhead = approx_tokens(prompts.SYSTEM + prompts.SCHEMA + notes) + self.MARGIN
        budget = self.max_input_tokens - overhead
        if budget < self.MIN_PART:
            raise ValueError(
                f"chapter {k}: notes and prompt need {overhead} tokens, leaving {budget} for "
                f"text; raise max_input_tokens or shorten the notes"
            )
        return budget

    SUPPORT_BATCH = 12  # items per support-check call
    CONTEXT = 300  # characters of chapter text shown on each side of a quote

    def _name(self, eid: str | None) -> str:
        e = self.knowledge.entities.get(eid or "")
        return e.name if e else str(eid)

    def _statement(self, item: Fact | IdentityLink) -> str:
        """The item in plain words, as the support check reads it."""
        if isinstance(item, IdentityLink):
            return f"{self._name(item.a)} and {self._name(item.b)} are the same person or thing."
        obj = self._name(item.object) if item.object else item.value
        s = f"{self._name(item.subject)} {item.predicate.replace('_', ' ')} {obj}"
        if item.object and item.value:
            s += f" ({item.value})"
        if item.stance is Stance.CLAIMED:
            s += f" (according to {self._name(item.claimed_by)})"
        return s + "."

    def support_items(self, k: int, items: list) -> list[support.SupportItem]:
        text = self.chapters[k].text
        out = []
        for item in items:
            ev = next(e for e in item.evidence if e.verified)
            lo, hi = max(0, ev.char_start - self.CONTEXT), ev.char_end + self.CONTEXT
            out.append(support.SupportItem(self._statement(item), text[ev.char_start:ev.char_end],
                                           text[lo:hi]))
        return out

    def _support(self, k: int, items: list, raw_log: list[str]) -> list[bool | None]:
        """One verdict per item: True supported, False not, None the check itself failed."""
        sitems = self.support_items(k, items)
        verdicts: list[bool | None] = []
        for b in range(0, len(sitems), self.SUPPORT_BATCH):
            batch = sitems[b : b + self.SUPPORT_BATCH]
            user = support.build_prompt(batch)
            result: list[bool | None] = [None] * len(batch)  # if both tries fail: fail closed
            for _ in range(2):
                text = self.judge.complete(support.SYSTEM, user)
                self._used("judge", self.judge)
                raw_log.append(text)
                try:
                    result = support.parse(text, batch)
                    break
                except ValueError:
                    continue
            verdicts += result
        return verdicts

    def _used(self, role: str, client) -> None:
        name = getattr(client, "last_model", None) or getattr(getattr(client, "cfg", None), "name", "?")
        used = self._models.setdefault(role, [])
        if name not in used:
            used.append(name)

    def _ask(self, user: str, raw_log: list[str]) -> RawExtraction | None:
        text = self.llm.complete(prompts.SYSTEM, user)
        self._used("extractor", self.llm)
        raw_log.append(text)
        try:
            return parse_json(text)
        except (ValueError, ValidationError) as err:
            retry = user + "\n\n" + prompts.RETRY.format(error=str(err)[:500])
            text = self.llm.complete(prompts.SYSTEM, retry)
            self._used("extractor", self.llm)
            raw_log.append(text)
            try:
                return parse_json(text)
            except (ValueError, ValidationError):
                return None

    def extract_chapter(self, k: int) -> ChapterResult:
        self._models: dict[str, list[str]] = {}
        chapter = self.chapters[k]
        kn = self.knowledge
        counts: Counter = Counter()
        rejected: list[dict] = []
        raw_log: list[str] = []
        new_entities: list[Entity] = []
        new_links: list[IdentityLink] = []
        new_facts: list[Fact] = []

        def reject(kind: str, item: dict, reason: str, **extra) -> None:
            counts[reason] += 1
            rejected.append({"kind": kind, "item": item, "reason": reason, **extra})

        parts = self._parts(chapter, self.text_budget(k))

        for i, part in enumerate(parts):
            label = f" (part {i + 1} of {len(parts)})" if len(parts) > 1 else ""
            # Notes include entities accepted from earlier parts of this chapter,
            # all of which have reveal chapter k: the reader is inside chapter k.
            user = prompts.USER.format(
                prev=k - 1, notes=kn.notes(k - 1 if not new_entities else k, chapter.text),
                chapter=k, part_label=label, text=part, schema=prompts.SCHEMA,
            )
            raw = self._ask(user, raw_log)
            if raw is None:
                reject("response", {"part": i + 1}, "schema")
                continue

            # Gate: new entity names must occur in chapter k. We assign ids from the
            # verified name; the model's own ids are used only inside this response.
            id_map: dict[str, str] = {}
            rejected_ids: set[str] = set()  # model ids of entities that failed the name gate
            for re_ in raw.entities:
                re_.name = re_.name.replace("_", "").strip().rstrip(".,;:")
                known = kn.entities.get(re_.id)
                if known is not None and slugify(known.name) == slugify(re_.name):
                    continue  # already known: nothing new
                c = self.verifier.check_name(re_.name, k)
                if c.status is not Status.VERIFIED:
                    reject("entity", re_.model_dump(mode="json"), f"name_{c.status.value}",
                           found_in=c.found_in)
                    rejected_ids.add(re_.id)
                    continue
                eid = slugify(re_.name)
                while eid in kn.entities and slugify(kn.entities[eid].name) != slugify(re_.name):
                    eid += "-2"
                if eid not in kn.entities:
                    ent = Entity(id=eid, name=re_.name, kind=re_.kind, first_chapter=k,
                                 description=re_.description)
                    kn.add([ent], [], [])
                    new_entities.append(ent)
                    counts["entity_accepted"] += 1
                # Even if the model reused a known id for this new name, the id now
                # points here: a reused id must not silently merge two names.
                id_map[re_.id] = eid

            def res(x, _m=id_map):
                return kn.resolve(_m.get(x, x)) if x is not None else None

            # Gate: references must exist (ids resolved leniently); then quotes are verified.
            cand_links = []
            def ref_reason(*ids: str | None, _rejected=rejected_ids) -> str:
                # A fact about an entity whose name was rejected falls with it.
                return "entity_rejected" if any(x in _rejected for x in ids if x) else "reference"

            for rl in raw.identity_links:
                a, b = res(rl.a), res(rl.b)
                if a is None or b is None or a == b:
                    reject("link", rl.model_dump(mode="json"), ref_reason(rl.a, rl.b))
                    continue
                cand_links.append(IdentityLink(a=a, b=b,
                                               evidence=[Evidence(chapter=k, quote=rl.quote)]))
            cand_facts = []
            for rf in raw.facts:
                subj, obj, who = res(rf.subject), res(rf.object), res(rf.claimed_by)
                if subj is None or (rf.object and obj is None) or (rf.claimed_by and who is None):
                    reject("fact", rf.model_dump(mode="json"),
                           ref_reason(rf.subject, rf.object, rf.claimed_by))
                    continue
                try:
                    cand_facts.append(Fact(
                        id=f"f{k:03d}-{len(new_facts) + len(cand_facts):03d}",
                        subject=subj, predicate=slugify(rf.predicate).replace("-", "_"),
                        object=obj, value=rf.value, stance=rf.stance, claimed_by=who,
                        supersedes=rf.supersedes if rf.supersedes in kn.facts else None,
                        evidence=[Evidence(chapter=k, quote=rf.quote)],
                    ))
                except ValidationError:
                    reject("fact", rf.model_dump(mode="json"), "schema")

            # Gate 1 (form): each quote exists word for word in chapter k.
            acc, _, report = verify_items(cand_links + cand_facts, self.verifier, Report())
            counts.update({s.value: n for s, n in report.counts.items()})
            for item_id, ev, chk in report.rejected:
                rejected.append({"kind": "quote", "item": item_id, "quote": ev.quote,
                                 "reason": chk.status.value, "found_in": chk.found_in})

            # Gate 2 (meaning): the quote, in context, actually states the item.
            if self.check_support and acc:
                verdicts = self._support(k, acc, raw_log)
                kept = []
                for item, ok in zip(acc, verdicts, strict=True):
                    if ok:
                        kept.append(item)
                    else:
                        reject("support", item.model_dump(mode="json"),
                               "unsupported" if ok is False else "support_unchecked",
                               statement=self._statement(item))
                acc = kept

            links = [x for x in acc if isinstance(x, IdentityLink)]
            facts = [x for x in acc if isinstance(x, Fact)]
            counts["link_accepted"] += len(links)
            counts["fact_accepted"] += len(facts)
            kn.add([], links, facts)
            new_links += links
            new_facts += facts

        return ChapterResult(k, new_entities, new_links, new_facts, rejected, counts, raw_log,
                             models=self._models)

    # -- the whole book

    def run(self, upto: int | None = None, log=print) -> int:
        """Extract chapters in order from the first missing one. Returns the last chapter done."""
        self.out.mkdir(parents=True, exist_ok=True)
        done = self.load_done()
        last = upto or max(self.chapters)
        for k in range(done + 1, last + 1):
            started = time.monotonic()
            t_llm, t_judge = getattr(self.llm, "seconds", 0.0), getattr(self.judge, "seconds", 0.0)
            result = self.extract_chapter(k)
            self._path(k).write_text(result.to_json(), encoding="utf-8")
            c = result.counts
            timing = f"{time.monotonic() - started:.0f} s"
            if self.judge is not self.llm and hasattr(self.judge, "seconds"):
                timing += (f" (extractor {self.llm.seconds - t_llm:.0f} s, "
                           f"judge {self.judge.seconds - t_judge:.0f} s)")
            first = {"extractor": getattr(getattr(self.llm, "cfg", None), "name", None),
                     "judge": getattr(getattr(self.judge, "cfg", None), "name", None)}
            if any(n != first.get(r) for r, names in result.models.items() for n in names):
                timing += " [models: " + "; ".join(
                    f"{r} {', '.join(v)}" for r, v in result.models.items()) + "]"
            log(f"chapter {k}: +{len(result.entities)} entities, +{len(result.links)} links, "
                f"+{len(result.facts)} facts; rejected {len(result.rejected)} "
                f"(recalled {c.get('recalled', 0)}, unsupported {c.get('unsupported', 0)}); {timing}")
            done = k
        return done
