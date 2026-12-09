"""Toy disguise story (chapter numbers are made up for the test):

ch 1  Edmond appears.
ch 2  A priest, Busoni, appears.
ch 4  A count appears.
ch 6  The book reveals Busoni is Edmond.
ch 9  The book reveals the count is Edmond.
"""

import pytest

from companion.models import Entity, EntityKind, Evidence, Fact, IdentityLink, ReaderState, Stance
from companion.visibility import (
    cypher_condition,
    identity_groups,
    known_aliases,
    qdrant_filter,
    same_identity,
    visible_facts,
)


def ev(chapter, verified=True):
    return Evidence(chapter=chapter, quote="a quote long enough", verified=verified)


ENTITIES = [
    Entity(id="edmond", name="Edmond", kind=EntityKind.CHARACTER, first_chapter=1),
    Entity(id="busoni", name="Busoni", kind=EntityKind.CHARACTER, first_chapter=2),
    Entity(id="count", name="The Count", kind=EntityKind.CHARACTER, first_chapter=4),
]
LINKS = [
    IdentityLink(a="busoni", b="edmond", evidence=[ev(6)]),
    IdentityLink(a="count", b="edmond", evidence=[ev(9)]),
]


@pytest.mark.parametrize(
    "c, busoni_edmond, count_busoni",
    [(1, None, None), (3, False, None), (5, False, False), (6, True, False), (9, True, True)],
)
def test_identities_merge_only_when_revealed(c, busoni_edmond, count_busoni):
    s = ReaderState(chapter=c)
    assert same_identity("busoni", "edmond", ENTITIES, LINKS, s) is busoni_edmond
    assert same_identity("count", "busoni", ENTITIES, LINKS, s) is count_busoni


def test_transitive_merge_via_components():
    # Count = Busoni is never stated directly; it follows from both links.
    s = ReaderState(chapter=9)
    groups = identity_groups(ENTITIES, LINKS, s)
    assert len(set(groups.values())) == 1
    assert {e.id for e in known_aliases("count", ENTITIES, LINKS, s)} == {"edmond", "busoni", "count"}


def test_unverified_link_is_never_visible():
    links = [IdentityLink(a="busoni", b="edmond", evidence=[ev(2, verified=False)])]
    assert same_identity("busoni", "edmond", ENTITIES, links, ReaderState(chapter=50)) is False


def test_reveal_is_earliest_verified_quote():
    link = IdentityLink(a="busoni", b="edmond", evidence=[ev(8), ev(3, verified=False), ev(6)])
    assert link.reveal_chapter == 6


def test_supersession_is_relative_to_reader():
    engaged = Fact(id="f1", subject="mercedes", predicate="engaged_to", object="edmond", evidence=[ev(1)])
    married = Fact(
        id="f2", subject="mercedes", predicate="married_to", object="fernand",
        supersedes="f1", evidence=[ev(7)],
    )
    early = visible_facts([engaged, married], ReaderState(chapter=3))
    assert [(v.fact.id, v.current) for v in early] == [("f1", True)]  # no hint of f2
    late = visible_facts([engaged, married], ReaderState(chapter=7))
    assert {v.fact.id: v.current for v in late} == {"f1": False, "f2": True}


def test_fact_validation():
    with pytest.raises(ValueError):
        Fact(id="x", subject="a", predicate="p", evidence=[ev(1)])  # no object or value
    with pytest.raises(ValueError):
        Fact(id="x", subject="a", predicate="p", value="v", stance=Stance.CLAIMED, evidence=[ev(1)])


def test_store_filters_follow_the_same_rule():
    assert qdrant_filter(ReaderState(chapter=12)) == {
        "must": [{"key": "chapter", "range": {"lte": 12}}]
    }
    assert cypher_condition("r") == "r.reveal_chapter <= $c"
