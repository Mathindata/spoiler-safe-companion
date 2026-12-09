"""Monitoring: per-question traces (Langfuse) and running totals (in the app).

Two layers, because they answer different questions:

  Stats   (always on, in memory)   "How is the service doing?" Answer statuses, latency
                                   percentiles, how often the guard rejects a draft. Shown in
                                   /api/health. Reset when the server restarts.
  Traces  (Langfuse, optional)     "What happened in THIS question?" One tree per question:
                                   agent -> each model call (generation), each MCP tool call
                                   (tool), each guard check (guardrail), with inputs, outputs
                                   and timings. Kept 30 days on the free Hobby plan.

Tracing is on only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (and optionally
LANGFUSE_BASE_URL, e.g. https://us.cloud.langfuse.com). Otherwise every call here is a no-op.

The wrappers (TracedLLM, TracedClient, TracedGuard) sit around the objects the agent already
uses, so the agent code does not change. Traces are private to the owner, so they may hold
rejected drafts and the model's search words; the public API still never returns those.
"""

from __future__ import annotations

import contextlib
import os
import time
from collections import Counter, deque
from typing import Any

PROMPT_TAIL = 4000  # characters of a prompt kept in a trace (the end holds the newest step)


# --------------------------------------------------------------------------- stats


class Stats:
    """Running totals for /api/health. `window` latest questions for the percentiles."""

    def __init__(self, window: int = 200) -> None:
        self.status = Counter()
        self.seconds: deque[float] = deque(maxlen=window)
        self.questions = 0
        self.rejected_drafts = 0  # questions where the guard rejected at least one draft
        self.cache_hits = 0

    def record(self, status: str, seconds: float, checks: list[str], cached: bool) -> None:
        self.questions += 1
        self.status[status] += 1
        if cached:
            self.cache_hits += 1
            return
        self.seconds.append(seconds)
        if any(c.endswith("failed") for c in checks):
            self.rejected_drafts += 1

    def summary(self) -> dict:
        s = sorted(self.seconds)

        def pct(p: float) -> float | None:
            return round(s[min(len(s) - 1, int(p * len(s)))], 1) if s else None

        answered = self.questions - self.cache_hits
        return {
            "questions": self.questions, "cache_hits": self.cache_hits,
            "status": dict(self.status),
            "seconds_p50": pct(0.5), "seconds_p95": pct(0.95),
            "guard_rejected_a_draft": round(self.rejected_drafts / answered, 2) if answered else None,
        }


# --------------------------------------------------------------------------- tracing


class _Null:
    def update(self, **_: Any) -> None:
        pass


class Monitor:
    """No-op monitor: the interface, used when Langfuse is not configured."""

    enabled = False

    @contextlib.contextmanager
    def observe(self, name: str, as_type: str = "span", root: bool = False, **fields: Any):
        yield _Null()

    def flush(self) -> None:
        pass


class LangfuseMonitor(Monitor):
    enabled = True

    def __init__(self, client=None) -> None:
        if client is None:
            from langfuse import Langfuse  # optional dependency: pip install ".[monitor]"
            client = Langfuse()  # reads LANGFUSE_PUBLIC_KEY / SECRET_KEY / BASE_URL
        self.client = client

    @contextlib.contextmanager
    def observe(self, name: str, as_type: str = "span", root: bool = False, **fields: Any):
        """root=True starts a NEW trace, whatever span happens to be current (a span the
        server opened at startup must not become the parent of every question)."""
        token = None
        if root:
            from opentelemetry import context as otel_context
            token = otel_context.attach(otel_context.Context())
        try:
            with self.client.start_as_current_observation(name=name, as_type=as_type, **fields) as obs:
                yield obs
        finally:
            if token is not None:
                otel_context.detach(token)

    def flush(self) -> None:
        self.client.flush()


def make_monitor() -> Monitor:
    if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        try:
            return LangfuseMonitor()
        except ImportError:
            print("Langfuse keys are set but the package is missing: pip install '.[monitor]'")
    return Monitor()


# --------------------------------------------------------------------------- wrappers


class TracedLLM:
    """A model client whose every call becomes a `generation` in the current trace."""

    def __init__(self, llm, monitor: Monitor, name: str) -> None:
        self.llm, self.monitor, self.name = llm, monitor, name

    def complete(self, system: str, user: str, **kw: Any) -> str:
        with self.monitor.observe(self.name, as_type="generation",
                                  input={"system": system[:PROMPT_TAIL], "user": user[-PROMPT_TAIL:]}) as g:
            t0 = time.monotonic()
            try:
                out = self.llm.complete(system, user, **kw)
            except Exception as err:
                g.update(level="ERROR", status_message=str(err)[:500])
                raise
            g.update(output=out, model=getattr(self.llm, "last_model", None),
                     metadata={"seconds": round(time.monotonic() - t0, 2), "native_tools": "tools" in kw})
            return out

    def __getattr__(self, attr):  # calls, seconds, last_model, cfg ... come from the client
        return getattr(self.llm, attr)


class TracedClient:
    """An MCP client whose tool calls become `tool` observations."""

    def __init__(self, client, monitor: Monitor) -> None:
        self.client, self.monitor = client, monitor

    async def list_tools(self):
        return await self.client.list_tools()

    async def call_tool(self, name: str, args: dict):
        with self.monitor.observe(name, as_type="tool", input=args) as obs:
            r = await self.client.call_tool(name, args)
            text = r.content[0].text if r.content else ""
            obs.update(output=text[:PROMPT_TAIL],
                       level="WARNING" if r.is_error else None)
            return r


class TracedGuard:
    """The leak guard, with each check recorded as a `guardrail` observation."""

    def __init__(self, guard, monitor: Monitor) -> None:
        self.guard, self.monitor = guard, monitor

    def check(self, text, citations, not_found, evidence, state):
        with self.monitor.observe("leak-guard", as_type="guardrail",
                                  input={"answer": text, "citations": citations,
                                         "not_found": not_found, "chapter": state.chapter}) as obs:
            v = self.guard.check(text, citations, not_found, evidence, state)
            obs.update(output={"ok": v.ok, "check": v.check, "reason": v.reason},
                       level=None if v.ok else "WARNING")
            return v

    def __getattr__(self, attr):
        return getattr(self.guard, attr)
