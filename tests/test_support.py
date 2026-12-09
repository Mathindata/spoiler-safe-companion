import json

import pytest

from companion.extract.support import SupportItem, build_prompt, parse

ITEMS = [
    SupportItem("Rita owes money to Paul.", "Rita still owed Paul forty francs.", "ctx"),
    SupportItem("Anna is the sister of Tom.", "Anna had known Tom since school.", "ctx"),
]


def answer(*results):
    return json.dumps({"results": [dict(n=i, **r) for i, r in enumerate(results, 1)]})


def test_prompt_numbers_items_with_statement_quote_context():
    p = build_prompt(ITEMS)
    assert "[1] STATEMENT: Rita owes money to Paul." in p
    assert "QUOTE: Anna had known Tom since school." in p


def test_yes_needs_real_evidence_from_the_quote():
    text = answer(
        {"evidence": "“Rita still owed Paul”", "supported": True},  # real words: yes
        {"evidence": "Anna is Tom's sister", "supported": True},  # invented words: no
    )
    assert parse(text, ITEMS) == [True, False]


def test_empty_or_one_word_evidence_is_no():
    text = answer({"evidence": "", "supported": True}, {"evidence": "Anna", "supported": True})
    assert parse(text, ITEMS) == [False, False]


def test_missing_item_is_no():
    assert parse(answer({"evidence": "Rita still owed Paul", "supported": True}), ITEMS) == [True, False]


def test_unusable_answer_raises():
    with pytest.raises(ValueError):
        parse("I think both are fine.", ITEMS)


def test_detailed_verdicts_keep_what_the_judge_said():
    from companion.extract.support import parse_detailed

    text = '<thought>hmm {"n": 9}</thought>' + answer(
        {"evidence": "Rita still owed Paul", "supported": True},
        {"evidence": "Anna is Tom's sister", "supported": True},
    )
    v = parse_detailed(text, ITEMS)
    assert [x.supported for x in v] == [True, False]
    assert v[1].said is True and v[1].evidence == "Anna is Tom's sister"  # said yes, failed check


def test_elided_evidence_matches_pieces_in_order():
    # Gemma's real case: evidence shortened with "..." inside a longer quote.
    item = SupportItem(
        "The father lives in a small room.",
        "entering a small house, on the left of the Allées de Meilhan, rapidly ascended four "
        "flights of a dark staircase, ... This room was occupied by Dantès’ father.",
        "ctx",
    )
    ok = answer({"evidence": "on the left of the Allées de Meilhan... This room was occupied "
                             "by Dantès’ father", "supported": True})
    flipped = answer({"evidence": "This room was occupied by Dantès’ father ... on the left of "
                                  "the Allées de Meilhan", "supported": True})
    assert parse(ok, [item]) == [True]
    assert parse(flipped, [item]) == [False]  # pieces out of order
