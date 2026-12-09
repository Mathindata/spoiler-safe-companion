from companion.extract.verify import Report, Status, Verifier, verify_items
from companion.models import Evidence, Fact, IdentityLink

CH1 = """Edmond came home to the harbour on a bright morning.
He was to marry Mercedes within the week--so said
everyone at the “Pharaon” office, and _everyone_ was glad.

His father waited at the small house by the sea."""

CH2 = """A priest called Busoni arrived at the inn and asked many questions.
Nobody knew where he came from, and nobody dared to ask him."""

CH3 = """“I am not Busoni,” he said. “I am Edmond, come back from the dead.”"""

V = Verifier({1: CH1, 2: CH2, 3: CH3})


def test_exact_quote_with_offsets():
    c = V.check("A priest called Busoni arrived at the inn", 2)
    assert c.status is Status.VERIFIED
    assert CH2[c.start : c.end] == "A priest called Busoni arrived at the inn"


def test_forgives_quotes_dashes_italics_linebreaks_case():
    # Straight quotes, an em dash for "--", no underscores, one line, different case.
    quote = 'within the week — so said everyone at the "Pharaon" office, and everyone was glad'
    c = V.check(quote, 1)
    assert c.status is Status.VERIFIED
    # Offsets point at the original text, line break and underscores included.
    assert CH1[c.start : c.end].startswith("within the week--so said\neveryone")
    assert CH1[c.start : c.end].endswith("_everyone_ was glad")


def test_does_not_forgive_changed_words():
    assert V.check("A priest named Busoni arrived at the inn", 2).status is Status.NOT_FOUND


def test_elided_quote():
    c = V.check("Edmond came home to the harbour ... to marry Mercedes within the week", 1)
    assert c.status is Status.VERIFIED


def test_elided_quote_pieces_must_be_in_order():
    q = "to marry Mercedes within the week ... Edmond came home to the harbour"
    assert V.check(q, 1).status is Status.NOT_FOUND


def test_too_short():
    assert V.check("said the priest", 2).status is Status.TOO_SHORT
    assert V.check("Edmond came home to the harbour ... the week", 1).status is Status.TOO_SHORT


def test_recall_from_another_chapter_is_flagged():
    # Extracting chapter 2, the model "quotes" the reveal from chapter 3.
    c = V.check("I am Edmond, come back from the dead", 2)
    assert c.status is Status.RECALLED and c.found_in == 3


def test_verify_items_sets_reveal_and_rejects():
    good = Fact(
        id="f1", subject="busoni", predicate="arrived_at", value="the inn",
        evidence=[Evidence(chapter=2, quote="A priest called Busoni arrived at the inn")],
    )
    leaked = IdentityLink(
        a="busoni", b="edmond",
        evidence=[Evidence(chapter=2, quote="I am not Busoni, he said. I am Edmond")],
    )
    accepted, rejected, report = verify_items([good, leaked], V, Report())
    assert [x.id for x in accepted] == ["f1"]
    assert accepted[0].reveal_chapter == 2
    assert accepted[0].evidence[0].char_start == 0
    assert len(rejected) == 1 and rejected[0].reveal_chapter is None
    assert report.counts[Status.RECALLED] == 1
    assert report.recall_rate == 0.5


def test_correct_chapter_wins_over_memory():
    # The same link with a quote from its true chapter is accepted at chapter 3.
    link = IdentityLink(
        a="busoni", b="edmond",
        evidence=[
            Evidence(chapter=2, quote="I am Edmond, come back from the dead"),  # recalled
            Evidence(chapter=3, quote="I am not Busoni, he said. I am Edmond"),
        ],
    )
    accepted, _, _ = verify_items([link], V)
    assert accepted[0].reveal_chapter == 3


def test_dialogue_repunctuated_with_dashes_still_matches():
    book = "“In an hour?” inquired Danglars, turning pale. “How is that, my friend?”"
    v = Verifier({5: book})
    assert v.check("In an hour?—inquired Danglars, turning pale.—How is that, my friend?", 5).status is Status.VERIFIED
    assert v.check("In an hour? asked Danglars, turning pale", 5).status is Status.NOT_FOUND  # words still count
