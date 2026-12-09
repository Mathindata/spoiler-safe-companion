"""Monitoring: running stats, and one Langfuse trace tree per question (exported in memory)."""

import pytest
from fastapi.testclient import TestClient
from test_web import GOOD, judge_rejects_disguise, make_app

from companion.monitor import (
    LangfuseMonitor,
    Monitor,
    Stats,
    TracedClient,
    TracedGuard,
    TracedLLM,
    make_monitor,
)


def test_stats_percentiles_rejections_and_cache():
    s = Stats()
    for sec in (1, 2, 3, 4, 100):
        s.record("answered", sec, ["passed"], cached=False)
    s.record("blocked", 9, ["support failed", "support failed"], cached=False)
    s.record("answered", 0, ["passed"], cached=True)
    out = s.summary()
    assert out["questions"] == 7 and out["cache_hits"] == 1
    assert out["status"] == {"answered": 6, "blocked": 1}
    assert out["seconds_p50"] == 4 and out["seconds_p95"] == 100
    assert out["guard_rejected_a_draft"] == round(1 / 6, 2)  # cache hits are not counted


def test_no_keys_means_no_tracing(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    assert not make_monitor().enabled


def test_health_reports_stats_after_a_question(tmp_path):
    app, _ = make_app(tmp_path, GOOD[:1] + GOOD[2:])
    with TestClient(app) as c:
        c.post("/api/ask", json={"question": "Who came to the inn?", "chapter": 2})
        h = c.get("/api/health").json()
    assert h["tracing"] is False
    assert h["stats"]["questions"] == 1 and h["stats"]["status"] == {"answered": 1}


@pytest.fixture
def traced(tmp_path):
    """The web app with the real Langfuse client, exporting spans to memory (no network)."""
    from langfuse import Langfuse
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from test_agent import BOOK4, Scripted

    from companion.agent.loop import Agent
    from companion.guard.leak_guard import LeakGuard, NameIndex

    exporter = InMemorySpanExporter()
    monitor = LangfuseMonitor(Langfuse(public_key="pk-test", secret_key="sk-test",
                                       span_exporter=exporter, flush_at=1))
    llm = Scripted(list(GOOD), judge=judge_rejects_disguise)
    guard = TracedGuard(LeakGuard(NameIndex(BOOK4), judge=TracedLLM(llm, monitor, "judge")), monitor)
    agent = Agent(TracedLLM(llm, monitor, "agent"), guard)
    make_app(tmp_path)  # writes the test knowledge graph into tmp_path
    from companion.store.embed import HashEmbedder
    from companion.store.graph import KnowledgeGraph
    from companion.store.keyword import BM25
    from companion.store.retrieve import Retriever
    from companion.store.vectors import ChunkIndex
    from companion.web.app import create_app
    index = ChunkIndex(HashEmbedder())
    index.build(BOOK4, log=lambda *_: None)
    app = create_app(Retriever(BM25(BOOK4), index), KnowledgeGraph.from_dir(tmp_path), BOOK4,
                     title="Test", agent=agent, monitor=monitor)
    return app, monitor, exporter


def test_one_question_is_one_trace_tree(traced):
    app, monitor, exporter = traced
    with TestClient(app) as c:
        body = c.post("/api/ask", json={"question": "Who came to the inn?", "chapter": 2}).json()
        assert c.get("/api/health").json()["tracing"] is True
    monitor.flush()
    spans = exporter.get_finished_spans()
    kind = {s.context.span_id: s.attributes.get("langfuse.observation.type") for s in spans}
    by_name = {}
    for s in spans:
        by_name.setdefault(s.name, []).append(s)

    root = by_name["question"][0]
    assert kind[root.context.span_id] == "agent" and root.parent is None
    # every model call, tool call and guard check hangs under the question
    for name, typ in [("agent", "generation"), ("search_passages", "tool"), ("leak-guard", "guardrail")]:
        assert by_name[name], name
        assert all(kind[s.context.span_id] == typ for s in by_name[name])
        assert all(s.context.trace_id == root.context.trace_id for s in by_name[name])
    # the judge's model call sits inside a guard check
    guard_ids = {s.context.span_id for s in by_name["leak-guard"]}
    assert all(s.parent.span_id in guard_ids for s in by_name["judge"])
    # the rejected draft is visible to the owner in the trace (WARNING), never in the API body
    levels = [s.attributes.get("langfuse.observation.level") for s in by_name["leak-guard"]]
    assert "WARNING" in levels and body["checks"][-1] == "passed"
    assert "disguise" not in str(body)


def test_wrappers_pass_through_and_record_errors():
    class Boom:
        last_model = "m"
        calls = 3

        def complete(self, system, user, **kw):
            raise RuntimeError("503")

    t = TracedLLM(Boom(), Monitor(), "agent")
    assert t.calls == 3 and t.last_model == "m"  # attributes come from the wrapped client
    with pytest.raises(RuntimeError):
        t.complete("s", "u")
    assert TracedClient(object(), Monitor()).monitor.enabled is False
