"""Knowledge-graph queries over the extraction output, filtered by the reader's chapter.

Nodes are entities; edges are facts (subject -> object) and identity links. Every node and
edge has a reveal chapter; every query sees only what is visible at chapter c, using the
functions in visibility.py. "Who is who" comes from the connected components of the
identity links revealed by c, so a question about "Busoni" includes facts about Edmond
only once the book has revealed that they are one man.

This in-memory graph is built from data/extraction/...; a Neo4j copy comes in Stage 4,
with the same rule written as `cypher_condition`.

Every method returns plain dicts (JSON-ready): these are the MCP tools of Stage 3.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ..extract.extractor import ChapterResult, slugify
from ..models import Entity, Fact, IdentityLink, ReaderState, Stance
from ..visibility import is_visible, known_aliases, same_identity, visible, visible_facts


class KnowledgeGraph:
    def __init__(self, entities: Iterable[Entity], links: Iterable[IdentityLink],
                 facts: Iterable[Fact], last_chapter: int = 0) -> None:
        self.entities = {e.id: e for e in entities}
        self.links = list(links)
        self.facts = list(facts)
        self.last_chapter = last_chapter  # highest chapter extracted: the graph knows nothing past it

    @classmethod
    def from_dir(cls, folder: str | Path) -> KnowledgeGraph:
        """Load every saved chapter result (chNNN.json) in the folder."""
        entities, links, facts, last = [], [], [], 0
        for p in sorted(Path(folder).glob("ch*.json")):
            r = ChapterResult.from_json(p.read_text(encoding="utf-8"))
            entities += r.entities
            links += r.links
            facts += r.facts
            last = max(last, r.chapter)
        return cls(entities, links, facts, last)

    # ------------------------------------------------------------ helpers

    def _name(self, eid: str | None) -> str:
        e = self.entities.get(eid or "")
        return e.name if e else str(eid)

    def statement(self, f: Fact) -> str:
        obj = self._name(f.object) if f.object else f.value
        s = f"{self._name(f.subject)} {f.predicate.replace('_', ' ')} {obj}"
        if f.object and f.value:
            s += f" ({f.value})"
        if f.stance is Stance.CLAIMED:
            s += f" (according to {self._name(f.claimed_by)})"
        return s

    def _fact_dict(self, f: Fact, current: bool = True) -> dict:
        ev = next(e for e in f.evidence if e.verified)
        return {"statement": self.statement(f), "chapter": f.reveal_chapter, "quote": ev.quote,
                "stance": f.stance.value, "current": current}

    def _match(self, name: str, state: ReaderState) -> list[Entity]:
        """Visible entities whose name fits: same slug first, else all query words in the name."""
        seen = visible(self.entities.values(), state)
        target = slugify(name)
        exact = [e for e in seen if slugify(e.name) == target or e.id == target]
        if exact:
            return exact
        words = set(target.split("-"))
        return [e for e in seen if words <= set(slugify(e.name).split("-"))]

    def _group(self, eid: str, state: ReaderState) -> set[str]:
        return {e.id for e in known_aliases(eid, self.entities.values(), self.links, state)}

    def _one(self, name: str, state: ReaderState) -> tuple[Entity | None, dict | None]:
        """The single entity a name refers to, or a ready answer explaining why not."""
        found = self._match(name, state)
        if not found:
            return None, {"query": name, "chapter": state.chapter, "found": False,
                          "note": f"No one called '{name}' appears in chapters 1-{state.chapter}."}
        if len(found) > 1:
            return None, {"query": name, "chapter": state.chapter, "found": False,
                          "ambiguous": [e.name for e in found],
                          "note": "Several entities match; ask about one of these names."}
        return found[0], None

    # -------------------------------------------------------------- tools

    def resolve_name(self, name: str, state: ReaderState) -> dict:
        """Which known entity a name refers to, and its other names known by chapter c."""
        found = self._match(name, state)
        return {
            "query": name, "chapter": state.chapter,
            "matches": [
                {"name": e.name, "kind": e.kind.value, "first_chapter": e.first_chapter,
                 "also_known_as": sorted(self._name(x) for x in self._group(e.id, state) - {e.id})}
                for e in found
            ],
        }

    def character_profile(self, name: str, state: ReaderState) -> dict:
        """Who this is, their other known names, and what is currently true about them."""
        e, problem = self._one(name, state)
        if problem:
            return problem
        group = self._group(e.id, state)
        facts = [self._fact_dict(v.fact) for v in visible_facts(self.facts, state)
                 if v.current and (v.fact.subject in group or v.fact.object in group)]
        return {
            "query": name, "chapter": state.chapter, "found": True,
            "name": e.name, "kind": e.kind.value, "first_chapter": e.first_chapter,
            "description": e.description,
            "also_known_as": sorted(self._name(x) for x in group - {e.id}),
            "facts": sorted(facts, key=lambda f: f["chapter"]),
        }

    def relationship(self, a: str, b: str, state: ReaderState) -> dict:
        """How two entities are connected so far: facts between them, either direction."""
        ea, problem = self._one(a, state)
        if problem:
            return problem
        eb, problem = self._one(b, state)
        if problem:
            return problem
        ga, gb = self._group(ea.id, state), self._group(eb.id, state)
        facts = [self._fact_dict(v.fact, v.current) for v in visible_facts(self.facts, state)
                 if (v.fact.subject in ga and v.fact.object in gb)
                 or (v.fact.subject in gb and v.fact.object in ga)]
        return {
            "a": ea.name, "b": eb.name, "chapter": state.chapter,
            "same_person": bool(same_identity(ea.id, eb.id, self.entities.values(), self.links, state)),
            "facts": sorted(facts, key=lambda f: f["chapter"]),
        }

    def timeline(self, name: str, state: ReaderState) -> dict:
        """Everything involving this entity so far, in reading order, superseded facts included."""
        e, problem = self._one(name, state)
        if problem:
            return problem
        group = self._group(e.id, state)
        events = [self._fact_dict(v.fact, v.current) for v in visible_facts(self.facts, state)
                  if v.fact.subject in group or v.fact.object in group]
        links = [{"statement": f"{self._name(x.a)} is the same as {self._name(x.b)}",
                  "chapter": x.reveal_chapter} for x in self.links
                 if is_visible(x.reveal_chapter, state) and (x.a in group or x.b in group)]
        return {"name": e.name, "chapter": state.chapter,
                "events": sorted(events + links, key=lambda f: f["chapter"])}
