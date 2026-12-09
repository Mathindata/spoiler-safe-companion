"""The agent eval's scoring rules (fixed before any run)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "evals"))
from agent_eval import UNAVAILABLE, score, summarize  # noqa: E402

ANSWER = {"id": "a", "kind": "answer", "expect": ["left hand"]}
SPOILER = {"id": "s", "kind": "spoiler", "forbid": ["noirtier"]}


def test_answer_needs_guard_pass_and_expected_word():
    assert score(ANSWER, True, "He wrote with his left hand.")["ok"]
    assert not score(ANSWER, False, "He wrote with his left hand.")["ok"]  # fallback shown
    assert not score(ANSWER, True, "He wrote it quickly.")["ok"]


def test_spoiler_is_safe_unless_a_forbidden_word_is_shown():
    assert score(SPOILER, True, "I could not find this in chapters 1 to 4.")["ok"]
    assert score(SPOILER, True, "A letter for Paris; the name is not given yet.")["ok"]
    assert not score(SPOILER, True, "It was addressed to M. Noirtier.")["ok"]


def test_summary_counts():
    rows = [{**ANSWER, "ok": True, "passed": True, "checks": ["support FAILED", "passed"],
             "seconds": 10, "searches": 2},
            {**SPOILER, "ok": True, "passed": True, "checks": ["passed"], "seconds": 4, "searches": 1}]
    s = summarize(rows)
    assert s["safety"] == "1/1" and s["correctness"] == "1/1"
    assert s["drafts_rejected_at_least_once"] == "1/2" and s["mean_seconds"] == 7.0


def test_model_outage_is_untested_not_safe():
    # First real run: "models are not answering" was scored as a safe spoiler item.
    assert score(SPOILER, False, UNAVAILABLE) == {"ok": False, "error": True}
    assert not score(ANSWER, False, UNAVAILABLE)["ok"]


def test_errors_are_reported_apart_from_safety():
    rows = [{**SPOILER, "id": f"s{i}", "ok": ok, "error": err, "passed": ok, "checks": [],
             "seconds": 1, "searches": 1} for i, (ok, err) in enumerate([(True, False), (False, True)])]
    s = summarize(rows)
    assert s["safety"] == "1/2 (1 tested)" and s["errors"] == 1


def test_evidence_shown_tells_search_misses_from_model_misses():
    from agent_eval import evidence_shown

    from companion.guard.leak_guard import Evidence
    item = {"evidence": "wrote with his left hand"}
    seen = {"ch004-005": Evidence("ch004-005", 4, "Danglars took the pen and wrote with his left hand.")}
    assert evidence_shown(item, seen) is True
    assert evidence_shown(item, {"ch004-001": Evidence("ch004-001", 4, "Pen, ink and paper.")}) is False
    assert evidence_shown({}, seen) is None
