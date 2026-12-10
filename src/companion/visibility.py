"""The visibility rule, in one place.

An item is visible to a reader at chapter c iff its reveal chapter r satisfies
r <= c. Items with no reveal chapter (no verified evidence) are never visible.

Everything that filters by chapter (in-memory lists, the Qdrant filter, the
Neo4j query condition) is generated here, so the rule cannot drift between
stores.

Identities as a graph problem
-----------------------------
Let G_c be the graph whose nodes are the entities visible at c and whose edges
are the identity links revealed by c (both ends visible). The identities a
reader knows at chapter c are exactly the connected components of G_c.
As c grows, nodes and edges are only added, so components only merge: a
reader never "un-learns" that two names are one person.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, TypeVar

from .models import Entity, Fact, IdentityLink, ReaderState


class HasReveal(Protocol):
    @property
    def reveal_chapter(self) -> int | None: ...


T = TypeVar("T", bound=HasReveal)


def is_visible(reveal_chapter: int | None, state: ReaderState) -> bool:
    return reveal_chapter is not None and reveal_chapter <= state.chapter


def visible(items: Iterable[T], state: ReaderState) -> list[T]:
    return [x for x in items if is_visible(x.reveal_chapter, state)]


# ---------------------------------------------------------------- identities


class _UnionFind:
    def __init__(self, nodes: Iterable[str]) -> None:
        self.parent = {n: n for n in nodes}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Deterministic root: the smaller id, so output is stable.
            lo, hi = sorted((ra, rb))
            self.parent[hi] = lo


def identity_groups(
    entities: Iterable[Entity], links: Iterable[IdentityLink], state: ReaderState
) -> dict[str, str]:
    """Map each visible entity id to a group id: the components of G_c."""
    nodes = {e.id for e in visible(entities, state)}
    uf = _UnionFind(nodes)
    for link in visible(links, state):
        if link.a in nodes and link.b in nodes:
            uf.union(link.a, link.b)
    return {n: uf.find(n) for n in nodes}


def same_identity(
    a: str, b: str, entities: Iterable[Entity], links: Iterable[IdentityLink], state: ReaderState
) -> bool | None:
    """True if known to be the same at c, False if not known, None if either is unseen."""
    groups = identity_groups(entities, links, state)
    if a not in groups or b not in groups:
        return None
    return groups[a] == groups[b]


def known_aliases(
    entity_id: str,
    entities: Iterable[Entity],
    links: Iterable[IdentityLink],
    state: ReaderState,
) -> list[Entity]:
    """All visible entities the reader knows to be the same as `entity_id`."""
    entities = list(entities)
    groups = identity_groups(entities, links, state)
    if entity_id not in groups:
        return []
    g = groups[entity_id]
    return [e for e in entities if groups.get(e.id) == g]


# --------------------------------------------------------------------- facts


@dataclass(frozen=True)
class VisibleFact:
    fact: Fact
    current: bool  # False if a later fact, also visible, supersedes it


def visible_facts(facts: Iterable[Fact], state: ReaderState) -> list[VisibleFact]:
    """Visible facts, each marked current or superseded *as of chapter c*.

    A fact superseded by a fact the reader has not reached yet is still current
    for this reader; showing it as superseded would itself be a spoiler.
    """
    seen = visible(facts, state)
    replaced = {f.supersedes for f in seen if f.supersedes}
    return [VisibleFact(fact=f, current=f.id not in replaced) for f in seen]


# ------------------------------------------------------- store filters (same rule)


def qdrant_filter(state: ReaderState, field: str = "chapter", by_book: bool = True) -> dict:
    """Qdrant filter payload for chunks: chapter <= c, and book = the reader's book.

    In a shared multi-book collection the book condition is what keeps one book's
    passages out of another's answers; it is part of the same filter, inside the search.
    """
    must: list[dict] = [{"key": field, "range": {"lte": state.chapter}}]
    if by_book and state.book:
        must.append({"key": "book", "match": {"value": state.book}})
    return {"must": must}


def cypher_condition(variable: str, param: str = "c") -> str:
    """Cypher condition for a node or edge variable: reveal_chapter <= $c.

    Items stored without a reveal_chapter (unverified) fail this test, because
    a comparison with null is null, so they are filtered out: fail closed.
    """
    return f"{variable}.reveal_chapter <= ${param}"
