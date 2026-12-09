import json
import re

from companion.extract import support
from companion.extract.extractor import Extractor, Knowledge
from companion.ingest.chapters import Chapter
from companion.models import Entity, EntityKind, ReaderState
from companion.visibility import same_identity

CHAPTERS = [
    Chapter(1, "The Harbour",
            "Edmond came home to the harbour on a bright morning.\n"
            "He was to marry Mercedes within the week.\n\n"
            "His father waited at the small house by the sea.\n"),
    Chapter(2, "The Priest",
            "A priest called Busoni arrived at the inn and asked many questions.\n\n"
            "Nobody knew where he came from.\n"),
    Chapter(3, "The Reveal",
            "“I am not Busoni,” he said. “I am Edmond, come back from the dead.”\n"),
]

R1 = {
    "entities": [
        {"id": "edmond", "name": "Edmond", "kind": "character"},
        {"id": "mercedes", "name": "Mercedes", "kind": "character"},
        {"id": "louis-dantes", "name": "Louis Dantes", "kind": "character"},  # not named in ch1
        {"id": "father", "name": "His father", "kind": "character"},  # unnamed: exact phrase
    ],
    "facts": [
        {"subject": "edmond", "predicate": "to marry", "object": "mercedes",
         "quote": "He was to marry Mercedes within the week"},
        {"subject": "edmond", "predicate": "returns", "value": "home",
         "quote": "Edmond returns home to the port one morning"},  # paraphrase
    ],
}
R2 = {
    "entities": [{"id": "busoni", "name": "Busoni", "kind": "character"}],
    "identity_links": [
        {"a": "busoni", "b": "edmond", "quote": "I am Edmond, come back from the dead"},  # memory
    ],
    "facts": [
        {"subject": "the-count", "predicate": "watches", "object": "busoni",
         "quote": "Nobody knew where he came from at all"},  # unknown entity
        {"subject": "busoni", "predicate": "arrived_at", "value": "the inn",
         "quote": "A priest called Busoni arrived at the inn"},
    ],
}
R3 = {"identity_links": [{"a": "busoni", "b": "edmond",
                          "quote": "I am not Busoni, he said. I am Edmond"}]}


def all_supported(user):
    """Says yes to every item, citing the first four words of its quote as evidence."""
    quotes = re.findall(r"^QUOTE: (.*)$", user, re.MULTILINE)
    return {"results": [{"n": i, "evidence": " ".join(q.split()[:4]), "supported": True}
                        for i, q in enumerate(quotes, 1)]}


class FakeLLM:
    """Scripted extraction answers; support checks answered by a function."""

    def __init__(self, responses, support=all_supported):
        self.responses = list(responses)
        self.support = support
        self.prompts, self.support_prompts = [], []

    def complete(self, system, user, json_mode=True):
        if system == support.SYSTEM:
            self.support_prompts.append(user)
            r = self.support(user)
        else:
            self.prompts.append(user)
            if not self.responses:
                raise AssertionError("unexpected extra call")
            r = self.responses.pop(0)
        return r if isinstance(r, str) else "```json\n" + json.dumps(r) + "\n```"


def load(path, k):
    return json.loads((path / f"ch{k:03d}.json").read_text())


def quiet(*_):
    pass


def run_all(tmp_path, support=all_supported):
    llm = FakeLLM([R1, "Sure! Here are the notes.", R2, R3], support)  # one bad answer
    ex = Extractor(llm, CHAPTERS, tmp_path)
    assert ex.run(log=quiet) == 3
    return ex, llm


def test_gates_on_chapter_1(tmp_path):
    run_all(tmp_path)
    ch1 = load(tmp_path, 1)
    assert [e["id"] for e in ch1["entities"]] == ["edmond", "mercedes", "his-father"]
    reasons = {(r["kind"], r["reason"]) for r in ch1["rejected"]}
    assert ("entity", "name_not_found") in reasons  # "Louis Dantes" is never named
    assert ("quote", "not_found") in reasons  # paraphrase
    assert [f["predicate"] for f in ch1["facts"]] == ["to_marry"]
    assert ch1["counts"]["verified"] == 1 and ch1["counts"]["not_found"] == 1


def test_recall_and_reference_on_chapter_2(tmp_path):
    _, llm = run_all(tmp_path)
    ch2 = load(tmp_path, 2)
    assert ch2["counts"]["recalled"] == 1
    assert ch2["counts"]["reference"] == 1
    assert ch2["links"] == []
    prompt2 = next(p for p in llm.prompts if "\nCHAPTER 2\n" in p)
    notes = prompt2.split("CHAPTER 2")[0]
    assert "edmond | Edmond" in notes and "busoni" not in notes
    assert "Known to be the same: none" in notes


def test_identity_appears_exactly_at_reveal(tmp_path):
    ex, _ = run_all(tmp_path)
    kn = ex.knowledge
    for c, expected in [(2, False), (3, True)]:
        assert same_identity("busoni", "edmond", kn.entities.values(), kn.links,
                             ReaderState(chapter=c)) is expected


def test_support_check_rejects_misread_facts(tmp_path):
    def picky(user):  # the meaning gate says no to the marriage fact
        out = all_supported(user)
        for r in out["results"]:
            block = re.search(rf"^\[{r['n']}\] STATEMENT: (.*)$", user, re.MULTILINE).group(1)
            r["supported"] = "to marry" not in block
        return out

    run_all(tmp_path, support=picky)
    ch1 = load(tmp_path, 1)
    assert ch1["facts"] == []
    rej = [r for r in ch1["rejected"] if r["reason"] == "unsupported"]
    assert rej and rej[0]["statement"] == "Edmond to marry Mercedes."


def test_support_check_sees_statement_quote_and_context(tmp_path):
    _, llm = run_all(tmp_path)
    first = llm.support_prompts[0]
    assert "STATEMENT: Edmond to marry Mercedes." in first
    assert "QUOTE: He was to marry Mercedes within the week" in first
    assert "Edmond came home to the harbour" in first  # context around the quote


def test_failed_support_check_fails_closed(tmp_path):
    run_all(tmp_path, support=lambda user: "no idea")
    ch1 = load(tmp_path, 1)
    assert ch1["facts"] == []
    assert ch1["counts"]["support_unchecked"] == 1


def test_resume_continues_from_first_missing_chapter(tmp_path):
    first = FakeLLM([R1, R2])
    Extractor(first, CHAPTERS, tmp_path).run(upto=2, log=quiet)
    second = FakeLLM([R3])
    ex = Extractor(second, CHAPTERS, tmp_path)
    assert ex.run(log=quiet) == 3
    assert len(second.prompts) == 1  # only chapter 3 was extracted
    assert "busoni | Busoni" in second.prompts[0]  # notes rebuilt from saved files


def test_long_chapter_is_sent_in_parts(tmp_path):
    llm = FakeLLM([{"entities": [{"id": "edmond", "name": "Edmond"}]}, {}])
    ex = Extractor(llm, CHAPTERS[:1], tmp_path)
    # Budget: room for the prompt plus 30 tokens of text. Chapter 1 has two paragraphs
    # of about 27 and 15 tokens, so it must go in two parts.
    ex.MIN_PART = 1
    overhead = ex.max_input_tokens - ex.text_budget(1)
    ex.max_input_tokens = overhead + 30
    ex.run(log=quiet)
    assert len(llm.prompts) == 2 and "(part 1 of 2)" in llm.prompts[0]
    assert "edmond | Edmond" in llm.prompts[1]  # part 2 sees part 1's entity


def test_names_lose_gutenberg_underscores(tmp_path):
    chapters = [Chapter(1, "t", "The three-master, the _Pharaon_ from Smyrna, came in.\n")]
    llm = FakeLLM([{"entities": [{"id": "pharaon", "name": "_Pharaon_", "kind": "object"}]}])
    ex = Extractor(llm, chapters, tmp_path)
    ex.run(log=quiet)
    assert ex.knowledge.entities["pharaon"].name == "Pharaon"


def test_resolve_ids_only_when_unique():
    kn = Knowledge()
    for eid, name in [("edmond-dantes", "Edmond Dantès"), ("m-morrel", "M. Morrel"),
                      ("policar-morrel", "Policar Morrel"), ("mercedes", "Mercédès")]:
        kn.add([Entity(id=eid, name=name, kind=EntityKind.CHARACTER, first_chapter=1)], [], [])
    assert kn.resolve("edmond-dantes") == "edmond-dantes"
    assert kn.resolve("dantes") == "edmond-dantes"  # one match
    assert kn.resolve("Edmond Dantes") == "edmond-dantes"
    assert kn.resolve("morrel") is None  # two Morrels: ambiguous, rejected
    assert kn.resolve("fernand") is None  # unknown
    assert kn.resolve(None) is None


def test_model_ids_are_replaced_by_ids_from_the_name(tmp_path):
    # The model gives the father an id from its memory; it must not survive.
    r = {"entities": [{"id": "louis-dantes", "name": "His father", "kind": "character"}],
         "facts": [{"subject": "louis-dantes", "predicate": "waited at", "value": "the house",
                    "quote": "His father waited at the small house by the sea"}]}
    ex = Extractor(FakeLLM([r]), CHAPTERS[:1], tmp_path)
    ex.run(log=quiet)
    ch1 = load(tmp_path, 1)
    assert [e["id"] for e in ch1["entities"]] == ["his-father"]
    assert ch1["facts"][0]["subject"] == "his-father"  # the fact followed the new id
    assert "louis" not in json.dumps({k: ch1[k] for k in ("entities", "facts")})


def test_reused_known_id_with_new_name_does_not_merge(tmp_path):
    # Chapter 2: the model labels the new name "Busoni" with the known id "edmond".
    r2 = {"entities": [{"id": "edmond", "name": "Busoni", "kind": "character"}],
          "facts": [{"subject": "edmond", "predicate": "arrived at", "value": "the inn",
                     "quote": "A priest called Busoni arrived at the inn"}]}
    ex = Extractor(FakeLLM([{"entities": [{"id": "edmond", "name": "Edmond"}]}, r2]),
                   CHAPTERS[:2], tmp_path)
    ex.run(log=quiet)
    kn = ex.knowledge
    assert {"edmond", "busoni"} <= set(kn.entities)
    assert kn.facts["f002-000"].subject == "busoni"  # not attached to Edmond
    assert same_identity("edmond", "busoni", kn.entities.values(), kn.links,
                         ReaderState(chapter=2)) is False


def test_chapter_files_are_utf8_and_record_models(tmp_path):
    run_all(tmp_path)
    text = (tmp_path / "ch003.json").read_bytes().decode("utf-8")  # must be valid UTF-8
    assert json.loads(text)["models"] == {"extractor": ["?"], "judge": ["?"]}


def test_review_lists_kept_rejected_and_recalled(tmp_path):
    from companion.extract.review import review

    run_all(tmp_path)
    text = review(tmp_path)
    assert "KEPT    Edmond to marry Mercedes" in text
    assert "NAME name_not_found: Louis Dantes" in text
    assert "QUOTE recalled (found in chapter 3)" in text
    assert "LINK    Busoni = Edmond" in text


def test_ids_drop_accents_and_near_misses_resolve():
    from companion.extract.extractor import slugify

    assert slugify("Château d’If") == "chateau-d-if"
    assert slugify("Dantès") == "dantes"
    kn = Knowledge()
    for name in ["Dantès", "Danglars", "Mercédès"]:
        kn.add([Entity(id=slugify(name), name=name, kind=EntityKind.CHARACTER, first_chapter=1)], [], [])
    assert kn.resolve("dant-s") == "dantes"  # the model dropped the è
    assert kn.resolve("mercedes") == "mercedes"
    assert kn.resolve("dangler") is None  # two edits away from "danglars"
    assert kn.resolve("dan") is None  # too short to guess


def test_facts_about_a_rejected_name_are_counted_as_entity_rejected(tmp_path):
    r = {"entities": [{"id": "louis", "name": "Louis Dantès", "kind": "character"}],
         "facts": [{"subject": "louis", "predicate": "waited at", "value": "the house",
                    "quote": "His father waited at the small house by the sea"}]}
    Extractor(FakeLLM([r]), CHAPTERS[:1], tmp_path).run(log=quiet)
    ch1 = load(tmp_path, 1)
    assert ch1["counts"]["name_not_found"] == 1
    assert ch1["counts"]["entity_rejected"] == 1 and "reference" not in ch1["counts"]
