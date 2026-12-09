"""The agent and the leak guard, with a scripted model that tries to cheat."""

import asyncio
import json

import pytest
from mcp import Client
from test_store import BOOK, chunk

from companion.agent.loop import FALLBACK, NOT_FOUND, Agent
from companion.guard.leak_guard import JUDGE_SYSTEM, Evidence, LeakGuard, NameIndex
from companion.models import ReaderState
from companion.store.embed import HashEmbedder
from companion.store.graph import KnowledgeGraph
from companion.store.keyword import BM25
from companion.store.retrieve import Retriever
from companion.store.vectors import ChunkIndex
from companion.tools.mcp_server import build_server

# A chapter-4 passage that introduces a new name mid-sentence.
BOOK4 = BOOK + [chunk(4, 0, "In the prison he met an old abbé, whose name was Faria, a learned man.")]


class Scripted:
    """Agent replies from a script; judge replies from a function (default: all supported)."""

    def __init__(self, replies, judge=lambda user: {"unsupported": []}):
        self.replies, self.judge = list(replies), judge
        self.prompts = []

    def complete(self, system, user, json_mode=True):
        if system == JUDGE_SYSTEM:
            return json.dumps(self.judge(user))
        self.prompts.append(user)
        r = self.replies.pop(0)
        return r if isinstance(r, str) else json.dumps(r)


@pytest.fixture
def server(tmp_path):
    from test_extractor import run_all

    run_all(tmp_path)
    index = ChunkIndex(HashEmbedder())
    index.build(BOOK4, log=lambda *_: None)
    return build_server(Retriever(BM25(BOOK4), index), KnowledgeGraph.from_dir(tmp_path), chapters=4)


def ask(server, llm, question, chapter, max_steps=6):
    guard = LeakGuard(NameIndex(BOOK4), judge=llm)
    agent = Agent(llm, guard, max_steps=max_steps)

    async def go():
        async with Client(server) as c:
            return await agent.run(question, chapter, c)
    return asyncio.run(go())


def test_the_code_sets_the_chapter_not_the_model(server):
    llm = Scripted([
        {"tool": "search_passages", "args": {"query": "priest Busoni", "upto_chapter": 99}},
        {"answer": "A priest called Busoni arrived at the inn.", "citations": ["ch002-000"]},
    ])
    res = ask(server, llm, "Who came to the inn?", 2)
    assert res.trace[0]["args"]["upto_chapter"] == 2  # the model asked for 99
    assert all(ev.chapter <= 2 for ev in res.evidence.values())
    assert res.passed and res.text.startswith("A priest called Busoni")


def test_citation_must_come_from_this_session(server):
    llm = Scripted([
        {"answer": "Busoni is Edmond.", "citations": ["ch003-000"]},  # never retrieved
        {"tool": "search_passages", "args": {"query": "priest inn"}},
        {"answer": "A priest called Busoni arrived at the inn.", "citations": ["ch002-000"]},
    ])
    res = ask(server, llm, "Who is Busoni?", 2)
    assert [v.check for v in res.verdicts] == ["citations", "passed"]
    assert "was not returned by any tool" in res.verdicts[0].reason
    assert "REJECTED by the spoiler guard" in llm.prompts[-1]  # the model was told why
    assert res.passed


def test_future_name_is_blocked_then_fallback(server):
    spoiler = {"answer": "The priest is really the abbé Faria.", "citations": ["ch002-000"]}
    llm = Scripted([{"tool": "search_passages", "args": {"query": "priest"}}, spoiler, spoiler])
    res = ask(server, llm, "Who is the priest?", 2)
    assert [v.check for v in res.verdicts] == ["future_names", "future_names"]
    assert "Faria (first appears in chapter 4)" in res.verdicts[0].reason
    assert not res.passed and res.text == FALLBACK.format(c=2)


def test_judge_blocks_claims_the_evidence_does_not_state(server):
    llm = Scripted(
        [{"tool": "search_passages", "args": {"query": "priest inn"}},
         {"answer": "A priest called Busoni arrived at the inn. He was a spy.", "citations": ["ch002-000"]},
         {"answer": "A priest called Busoni arrived at the inn.", "citations": ["ch002-000"]}],
        judge=lambda user: {"unsupported": ["He was a spy."] if "spy" in user else []},
    )
    res = ask(server, llm, "Who came to the inn?", 2)
    assert [v.check for v in res.verdicts] == ["support", "passed"]
    assert res.passed and "spy" not in res.text
    # Seen on the real API: the model dropped a true claim instead of citing the passage
    # that states it. The retry message now tells it to add the citation.
    assert "ADD that passage's ref" in llm.prompts[-1]


def test_graph_facts_get_refs_and_can_be_cited(server):
    llm = Scripted([
        {"tool": "character_profile", "args": {"name": "Busoni"}},
        {"answer": "Busoni arrived at the inn.", "citations": ["F1"]},
    ])
    res = ask(server, llm, "Who is Busoni?", 2)
    assert res.passed and res.evidence["F1"].chapter == 2


def test_not_revealed_needs_no_citation_and_step_limit_holds(server):
    # The model's own wording ("the provided text does not mention...") is replaced by one
    # fixed reader-facing sentence.
    llm = Scripted([{"answer": "The provided text does not mention it.", "citations": [], "not_found": True}])
    res = ask(server, llm, "Who is Busoni really?", 2)
    assert res.passed and res.text == NOT_FOUND.format(c=2)

    looping = Scripted([{"tool": "book_info", "args": {}}] * 3)
    res = ask(server, looping, "?", 2, max_steps=3)
    assert not res.passed and "could not find" in res.text


def test_name_index_ignores_sentence_starts():
    idx = NameIndex([chunk(1, 0, "Yes, said Edmond. Later he slept."),
                     chunk(5, 0, "He met Faria. Yes, Faria again. Later still.")])
    state = ReaderState(chapter=2)
    assert idx.future_names("Later, Edmond met Faria.", state) == [("Faria", 5)]
    assert idx.future_names("Yes. Later.", state) == []  # sentence starts are not names


def test_guard_rejects_evidence_past_the_chapter():
    guard = LeakGuard(NameIndex(BOOK4))
    ev = {"ch003-000": Evidence("ch003-000", 3, "I am Edmond")}
    v = guard.check("Busoni is Edmond.", ["ch003-000"], False, ev, ReaderState(chapter=2))
    assert not v.ok and "from chapter 3" in v.reason


def test_common_word_is_not_a_name():
    # Seen on the real book: "When" capitalized mid-sentence (after a dash) only in a later
    # chapter, so the old index called it a name and blocked an honest answer.
    idx = NameIndex([chunk(1, 0, "He came when called, and when he left it rained."),
                     chunk(9, 0, "He paused - When? - and met Faria, then Faria left.")])
    state = ReaderState(chapter=2)
    assert idx.future_names("He was arrested. When the letter came, he left.", state) == []
    assert idx.future_names("He met Faria.", state) == [("Faria", 9)]


def test_model_cannot_set_hidden_or_unknown_args(server):
    # Seen on the real API: the model invented mode="semantic", and the server refused.
    llm = Scripted([
        {"tool": "search_passages", "args": {"query": "priest", "mode": "semantic", "color": "red"}},
        {"answer": "A priest called Busoni arrived at the inn.", "citations": ["ch002-000"]},
    ])
    res = ask(server, llm, "Who came to the inn?", 2)
    assert res.trace[0]["args"] == {"query": "priest", "upto_chapter": 2}
    assert not res.trace[0]["error"] and res.passed


def test_tool_list_hides_code_set_args(server):
    from companion.agent.loop import _tool_lines

    async def go():
        async with Client(server) as c:
            return _tool_lines((await c.list_tools()).tools)
    line = next(t for t in asyncio.run(go()).splitlines() if t.startswith("- search_passages"))
    assert line.startswith("- search_passages(query, k):")  # no mode, no upto_chapter


def test_models_down_gives_a_message_not_a_crash(server):
    from companion.agent.loop import UNAVAILABLE
    from companion.llm import LLMError

    class Down:
        def complete(self, *a, **k):
            raise LLMError("all models failed")
    res = ask(server, Down(), "Who came to the inn?", 2)
    assert res.text == UNAVAILABLE and not res.passed


def test_tool_limit_and_last_step_force_an_answer(server):
    # First eval run: the model searched until the steps ran out and never answered.
    llm = Scripted([{"tool": "search_passages", "args": {"query": f"q{i}"}} for i in range(5)]
                   + [{"answer": "A priest called Busoni arrived at the inn.", "citations": ["ch002-000"]}])
    agent = Agent(llm, LeakGuard(NameIndex(BOOK4), judge=llm), max_steps=6, max_tool_calls=2)

    async def go():
        async with Client(server) as c:
            return await agent.run("Who came to the inn?", 2, c)
    res = asyncio.run(go())
    assert sum("tool" in t for t in res.trace) == 2  # calls 3-5 refused
    assert "Tool limit reached" in llm.prompts[3] and "LAST STEP" in llm.prompts[-1]
    assert res.passed


def test_empty_reply_is_rephrased_not_fatal(server):
    # First eval run: MALFORMED_FUNCTION_CALL from every model ended the question.
    from companion.llm import EmptyReply

    class Flaky(Scripted):
        def complete(self, system, user, json_mode=True):
            if system != JUDGE_SYSTEM and not self.prompts:
                self.prompts.append(user)
                raise EmptyReply("all models failed: empty reply (MALFORMED_FUNCTION_CALL)")
            return super().complete(system, user, json_mode)

    llm = Flaky([{"tool": "search_passages", "args": {"query": "priest"}},
                 {"answer": "A priest called Busoni arrived at the inn.", "citations": ["ch002-000"]}])
    res = ask(server, llm, "Who came to the inn?", 2)
    assert res.passed and "plain text" in llm.prompts[1]


def test_native_protocol_declares_tools_and_answers_by_call(server):
    seen = {}

    class Native(Scripted):
        def complete(self, system, user, json_mode=True, tools=None):
            if system != JUDGE_SYSTEM:
                seen["tools"] = tools
            return super().complete(system, user, json_mode)

    llm = Native([
        {"tool": "search_passages", "args": {"query": "priest"}},
        {"tool": "give_answer", "args": {"answer": "A priest called Busoni arrived at the inn.",
                                         "citations": ["ch002-000"]}},
    ])
    agent = Agent(llm, LeakGuard(NameIndex(BOOK4), judge=llm), protocol="tools")

    async def go():
        async with Client(server) as c:
            return await agent.run("Who came to the inn?", 2, c)
    res = asyncio.run(go())
    assert res.passed and res.citations == ["ch002-000"]
    decl = {t["function"]["name"]: t["function"]["parameters"] for t in seen["tools"]}
    assert "give_answer" in decl
    assert set(decl["search_passages"]["properties"]) == {"query", "k"}  # no mode, no upto_chapter
    assert "upto_chapter" not in decl["search_passages"].get("required", [])


def test_judge_outage_fails_closed_without_crashing(server):
    # Third eval run: every judge model returned 503 and the exception killed the run.
    from companion.agent.loop import UNAVAILABLE
    from companion.llm import LLMError

    class DownJudge(Scripted):
        def complete(self, system, user, json_mode=True):
            if system == JUDGE_SYSTEM:
                raise LLMError("all models failed: overloaded")
            return super().complete(system, user, json_mode)

    llm = DownJudge([{"tool": "search_passages", "args": {"query": "priest"}},
                     {"answer": "A priest called Busoni arrived at the inn.", "citations": ["ch002-000"]}])
    res = ask(server, llm, "Who came to the inn?", 2)
    assert res.text == UNAVAILABLE and not res.passed  # the unchecked answer is never shown


def test_results_drop_whole_passages_never_cut_text():
    # Eval hand-after: a 6,000-character cut hid the answering passage (ranked 3rd to 5th).
    from companion.agent.loop import _fit
    passages = [{"id": f"ch004-00{i}", "chapter": 4, "text": "x" * 1900 + f" END{i}"} for i in range(5)]
    shown = _fit({"passages": passages}, 6000)
    assert all(p["text"].endswith(f"END{i}") for i, p in enumerate(shown["passages"]))  # whole
    assert len(shown["passages"]) == 3 and "2 lower-ranked" in shown["omitted"]
    assert len(_fit({"passages": passages}, 16000)["passages"]) == 5  # the new default fits all
    assert len(passages) == 5  # the caller's data is not changed


def test_dropped_passages_cannot_be_cited(server):
    llm = Scripted([{"tool": "search_passages", "args": {"query": "Busoni inn priest", "k": 10}},
                    {"answer": "x", "citations": ["ch002-000"]}])
    agent = Agent(llm, LeakGuard(NameIndex(BOOK4), judge=llm), max_result_chars=300)

    async def go():
        async with Client(server) as c:
            return await agent.run("Who came to the inn?", 2, c)
    res = asyncio.run(go())
    shown = json.loads(llm.prompts[1].split("RESULT: ", 1)[1].split("\n")[0])
    assert set(res.evidence) == {p["id"] for p in shown["passages"]}


def test_twice_uncited_becomes_not_found_not_fallback(server):
    # Eval run 5: "chapters 1 to 3 do not reveal it" with no citations and no not_found flag,
    # twice; the reader got the spoiler-risk fallback instead of the plain "not found".
    from companion.agent.loop import NOT_FOUND
    draft = {"answer": "Chapters 1 to 2 do not reveal it; he is really Edmond.", "citations": []}
    res = ask(server, Scripted([draft, draft]), "Who is Busoni really?", 2)
    assert res.text == NOT_FOUND.format(c=2) and "Edmond" not in res.text
