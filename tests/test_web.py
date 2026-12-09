"""The web app: what it returns, what it never returns, and the quota protection."""

import asyncio
import json
import socket
import threading
import time

import pytest
from fastapi.testclient import TestClient
from test_agent import BOOK4, Scripted

from companion.agent.loop import Agent
from companion.guard.leak_guard import LeakGuard, NameIndex
from companion.store.embed import HashEmbedder
from companion.store.graph import KnowledgeGraph
from companion.store.keyword import BM25
from companion.store.retrieve import Retriever
from companion.store.vectors import ChunkIndex
from companion.web.app import Limits, create_app


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def __call__(self):
        return self.t


def make_app(tmp_path, replies=None, limits=None, agent=True):
    from test_extractor import run_all

    run_all(tmp_path)
    index = ChunkIndex(HashEmbedder())
    index.build(BOOK4, log=lambda *_: None)
    llm = Scripted(replies or [])
    ag = Agent(llm, LeakGuard(NameIndex(BOOK4), judge=llm)) if agent else None
    app = create_app(Retriever(BM25(BOOK4), index), KnowledgeGraph.from_dir(tmp_path), BOOK4,
                     title="Test Book", agent=ag, limits=limits or Limits(clock=Clock()))
    return app, llm


GOOD = [{"tool": "search_passages", "args": {"query": "SECRETQUERY priest inn"}},
        {"answer": "Busoni is Edmond in disguise.", "citations": ["ch002-000"]},  # rejected draft
        {"answer": "A priest called Busoni arrived at the inn.", "citations": ["ch002-000"]}]


def judge_rejects_disguise(user):
    return {"unsupported": ["Busoni is Edmond in disguise."] if "disguise" in user else []}


def test_health_and_page(tmp_path):
    app, _ = make_app(tmp_path)
    with TestClient(app) as c:
        h = c.get("/api/health").json()
        assert h["ok"] and h["chapters"] == 4 and h["agent"] and h["questions_left_today"] == 60
        assert "<html" in c.get("/").text.lower()


def test_answer_has_citations_but_never_drafts_reasons_or_queries(tmp_path):
    app, llm = make_app(tmp_path, GOOD)
    llm.judge = judge_rejects_disguise
    with TestClient(app) as c:
        r = c.post("/api/ask", json={"question": "Who came to the inn?", "chapter": 2})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "answered"
    assert body["answer"] == "A priest called Busoni arrived at the inn."
    assert body["citations"][0]["chapter"] == 2 and "Busoni" in body["citations"][0]["text"]
    assert body["checks"][0].endswith("failed") and body["checks"][-1] == "passed"
    raw = r.text
    assert "disguise" not in raw and "SECRETQUERY" not in raw  # the spoiler draft, the query


def test_same_question_is_cached_and_costs_nothing(tmp_path):
    app, llm = make_app(tmp_path, GOOD[:1] + GOOD[2:])
    with TestClient(app) as c:
        first = c.post("/api/ask", json={"question": "Who came to the inn?", "chapter": 2}).json()
        calls = len(llm.prompts)
        again = c.post("/api/ask", json={"question": "  who came to THE inn? ", "chapter": 2}).json()
        left = c.get("/api/health").json()["questions_left_today"]
    assert not first["cached"] and again["cached"] and again["answer"] == first["answer"]
    assert len(llm.prompts) == calls and left == 59  # the cache hit did not count


def test_per_visitor_and_daily_caps(tmp_path):
    clock = Clock()
    lim = Limits(daily=3, per_ip=2, window=600, clock=clock)
    assert lim.refuse("a") is None and lim.refuse("a") is None
    assert "wait" in lim.refuse("a")                      # 2 per window for one visitor
    assert lim.refuse("b") is None                        # another visitor: 3rd of the day
    assert "budget" in lim.refuse("c")                    # daily cap reached
    clock.t += 24 * 3600                                  # next Pacific day
    assert lim.refuse("c") is None


def test_rate_limited_request_gets_429_with_reason(tmp_path):
    app, _ = make_app(tmp_path, GOOD[:1] + GOOD[2:], limits=Limits(daily=0, clock=Clock()))
    with TestClient(app) as c:
        r = c.post("/api/ask", json={"question": "Who came to the inn?", "chapter": 2})
    assert r.status_code == 429 and "midnight Pacific" in r.json()["error"]


def test_bad_input_and_missing_key(tmp_path):
    app, _ = make_app(tmp_path)
    with TestClient(app) as c:
        assert c.post("/api/ask", json={"question": "Who?", "chapter": 9}).status_code == 422
        assert c.post("/api/ask", json={"question": "x" * 301, "chapter": 2}).status_code == 422
    app, _ = make_app(tmp_path, agent=False)
    with TestClient(app) as c:
        r = c.post("/api/ask", json={"question": "Who came to the inn?", "chapter": 2})
        assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["error"]


def test_mcp_endpoint_is_served_by_the_same_app(tmp_path):
    """Real HTTP: uvicorn in a thread, then the CI smoke test against /mcp."""
    import uvicorn

    from companion.tools.smoke import check

    app, _ = make_app(tmp_path)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    try:
        assert asyncio.run(check(f"http://127.0.0.1:{port}/mcp")) == []
    finally:
        server.should_exit = True


@pytest.mark.parametrize("bad", [{"question": "hi", "chapter": 1}, {"question": "Who?", "chapter": 0}])
def test_validation(tmp_path, bad):
    app, _ = make_app(tmp_path)
    with TestClient(app) as c:
        assert c.post("/api/ask", content=json.dumps(bad), headers={"content-type": "application/json"}).status_code == 422
