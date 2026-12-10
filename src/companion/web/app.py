"""The web app: the reader page, a JSON API around the agent, and the public MCP endpoint.

    python -m companion.web.app                  http://127.0.0.1:8000  (PORT and HOST env vars)

Routes
    GET  /              the reader page (static/index.html)
    GET  /api/health    is it up, the books, memory used, questions left today
    GET  /api/books     the library: key, title, author, number of sections
    GET  /api/books/{k} one book's section names (1 -> "Part 1, Chapter 1", ...)
    POST /api/ask       {"question": str, "chapter": int, "book": str} -> checked answer
    /mcp                the same MCP server as companion.tools.mcp_server (Streamable HTTP)

What the API returns, and what it never returns
    The answer the reader sees, the passages it cites, and the NAMES of the guard checks.
    Never the rejected drafts, the guard's reasons or the model's own search words: all three
    can hold spoilers (in one eval run the model searched "Villefort letter burn fire" at
    chapter 5, which gives the answer away). Only checked text leaves the server.

Protecting the free API quota (the Gemini key is the owner's free tier)
    - a daily cap on questions that reach the model (DAILY_QUESTIONS, default 60; about
      4-8 model calls each, against 500 a day for the main model), reset at midnight Pacific
      like Google's quota;
    - a per-visitor cap (PER_IP questions per PER_IP_WINDOW seconds, default 5 per 10 min);
    - identical questions at the same place in the same book come from a cache, at no cost;
    - one question runs at a time (the model calls are blocking, and the rate limits are
      per minute anyway); others wait their turn.

Monitoring: /api/health carries running stats (statuses, p50/p95 seconds, guard rejection
rate); with LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY set, every question is also traced in
Langfuse (see companion.monitor).

Environment: GEMINI_API_KEY (without it, /api/ask says so; search and /mcp still work),
QDRANT_URL and QDRANT_API_KEY (the shared library collection; without them, the books
stored on this machine), MAX_BOOKS_LOADED (default 2: memory), AGENT_ROLES, JUDGE_ROLES ("none" to skip), DAILY_QUESTIONS, PER_IP,
PER_IP_WINDOW, ALLOWED_HOSTS (extra Host names for /mcp), RENDER_EXTERNAL_HOSTNAME (set by
Render).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from mcp import Client
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field

from ..agent.loop import Agent
from ..guard.leak_guard import LeakGuard
from ..llm import PACIFIC
from ..monitor import Monitor, Stats, TracedClient, TracedGuard, TracedLLM, make_monitor
from ..store.library import Library, LoadedBook
from ..tools.mcp_server import build_library_server

STATIC = Path(__file__).parent / "static"


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    chapter: int = Field(ge=1)
    book: str | None = Field(default=None, max_length=80)  # None: the only (or first) book


@dataclass
class Limits:
    """Daily cap (Pacific day) plus a sliding window per visitor. Times from `clock`."""

    daily: int = 60
    per_ip: int = 5
    window: float = 600.0
    clock: Callable[[], float] = time.time
    _day: str = ""
    _used: int = 0
    _seen: dict[str, deque] = field(default_factory=dict)

    def _today(self) -> str:
        return datetime.fromtimestamp(self.clock(), PACIFIC).date().isoformat()

    def left_today(self) -> int:
        if self._day != self._today():
            self._day, self._used = self._today(), 0
        return max(0, self.daily - self._used)

    def refuse(self, ip: str) -> str | None:
        """None if this visitor may ask now (and count it); else the reason."""
        if self.left_today() == 0:
            return ("Today's free question budget is used up (the demo runs on a free API "
                    "quota). It resets at midnight Pacific time.")
        now = self.clock()
        q = self._seen.setdefault(ip, deque())
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.per_ip:
            wait = int(self.window - (now - q[0])) + 1
            return f"Please wait {wait} s: each visitor gets {self.per_ip} questions per {int(self.window // 60)} minutes."
        q.append(now)
        self._used += 1
        return None


def _peak_memory_mb() -> float | None:
    try:
        import resource  # not on Windows
    except ImportError:
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)  # KB on Linux


def _transport_security() -> TransportSecuritySettings:
    hosts = ["localhost", "localhost:*", "127.0.0.1", "127.0.0.1:*"]
    hosts += [h for h in os.environ.get("ALLOWED_HOSTS", "").split(",") if h.strip()]
    if os.environ.get("RENDER_EXTERNAL_HOSTNAME"):
        hosts.append(os.environ["RENDER_EXTERNAL_HOSTNAME"])
    return TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=hosts)


def create_app(retriever, graph, chunks, *, title: str, agent: Agent | None, **kw) -> FastAPI:
    """One book already in memory (the tests, and the original one-book setup)."""
    library = Library.single(retriever, graph, list(chunks), title)
    return create_library_app(library, (lambda _b: agent) if agent else None, **kw)


def create_library_app(library: Library, make_agent: Callable[[LoadedBook], Agent] | None, *,
                       limits: Limits | None = None, cache_size: int = 500,
                       monitor: Monitor | None = None) -> FastAPI:
    """`make_agent(book)` gives an agent whose guard knows that book's names (None: no model)."""
    server = build_library_server(library)
    mcp_app = server.streamable_http_app(stateless_http=True, transport_security=_transport_security())
    limits = limits or Limits()
    monitor = monitor or Monitor()
    stats = Stats()
    cache: OrderedDict[tuple[str, str, int], dict] = OrderedDict()
    turn = asyncio.Lock()

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        async with mcp_app.router.lifespan_context(mcp_app):  # MCP session manager
            yield
        monitor.flush()  # send buffered traces before the process exits

    app = FastAPI(title="Spoiler-safe companion", lifespan=lifespan, docs_url="/api/docs",
                  openapi_url="/api/openapi.json")

    def books_json():
        return [{"key": i.key, "title": i.title, "author": i.author, "sections": i.sections}
                for i in library.books()]

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        first = library.info[library.default()]
        return {"ok": True, "title": first.title, "chapters": first.sections, "books": len(library.info),
                "loaded": list(library._loaded), "agent": make_agent is not None,
                "questions_left_today": limits.left_today(), "peak_memory_mb": _peak_memory_mb(),
                "tracing": monitor.enabled, "stats": stats.summary()}

    @app.get("/api/books")
    def books():
        return {"books": books_json(), "default": library.default()}

    @app.get("/api/books/{key}")
    def book(key: str):
        if key not in library.info:
            return JSONResponse({"error": f"unknown book {key!r}"}, 404)
        b = library.get(key)
        return {"key": key, "title": b.info.title, "author": b.info.author, "labels": b.labels,
                "knowledge_graph_upto": b.graph.last_chapter if b.graph else 0}

    @app.post("/api/ask")
    async def ask(body: Ask, request: Request):
        key_book = body.book or library.default()
        if key_book not in library.info:
            return JSONResponse({"error": f"unknown book {key_book!r}"}, 422)
        sections = library.info[key_book].sections
        if body.chapter > sections:
            return JSONResponse({"error": f"chapter must be between 1 and {sections}"}, 422)
        if make_agent is None:
            return JSONResponse({"error": "The model is not configured on this server "
                                          "(no GEMINI_API_KEY)."}, 503)
        key = (key_book, " ".join(body.question.lower().split()), body.chapter)
        if key in cache:
            cache.move_to_end(key)
            hit = {**cache[key], "cached": True}
            stats.record(hit["status"], 0.0, hit["checks"], cached=True)
            return hit
        fwd = request.headers.get("x-forwarded-for", "")  # behind Render's proxy
        ip = fwd.split(",")[0].strip() or (request.client.host if request.client else "?")
        if reason := limits.refuse(ip):
            return JSONResponse({"error": reason}, 429)

        t0 = time.monotonic()
        async with turn:
            b = library.get(key_book)
            label = b.label(body.chapter) if len(library.info) > 1 or b.labels[0] != "Chapter 1" else None
            agent = make_agent(b)
            with monitor.observe("question", as_type="agent", root=True,
                                 input={"question": body.question, "chapter": body.chapter,
                                        "book": key_book}) as root:
                async with Client(server) as client:
                    res = await agent.run(body.question, body.chapter, TracedClient(client, monitor),
                                          book=key_book, label=label)
                status = res.outcome
                root.update(output=res.text, metadata={"status": status, "citations": res.citations,
                                                       "checks": [v.check for v in res.verdicts]})
        out = {
            "answer": res.text,
            "status": status,
            "book": key_book,
            "citations": [{"ref": r, "chapter": res.evidence[r].chapter,
                           "label": b.label(res.evidence[r].chapter), "text": res.evidence[r].text}
                          for r in res.citations if r in res.evidence],
            "checks": [v.check + ("" if v.ok else " failed") for v in res.verdicts],  # names only
            "searches": sum("tool" in s for s in res.trace),
            "seconds": round(time.monotonic() - t0, 1),
            "cached": False,
        }
        stats.record(status, out["seconds"], out["checks"], cached=False)
        if out["status"] != "unavailable":  # an outage is not an answer worth keeping
            cache[key] = out
            if len(cache) > cache_size:
                cache.popitem(last=False)
        return out

    app.mount("/", mcp_app)  # last: serves /mcp; the routes above win
    return app


def create_from_data() -> FastAPI:
    """The real app: the books stored locally or in Qdrant Cloud, models from config/models.toml."""
    from ..agent.ask import _client
    from ..llm import load_env
    from ..store.library import from_environment

    load_env()
    library = from_environment(max_loaded=int(os.environ.get("MAX_BOOKS_LOADED", 2)))
    if not library.info:
        raise SystemExit("no books stored: run `python -m companion.library build` first")
    monitor = make_monitor()
    make_agent = None
    if os.environ.get("GEMINI_API_KEY"):
        judge_roles = os.environ.get("JUDGE_ROLES", "gemma_fast,extractor")
        judge = None if judge_roles == "none" else TracedLLM(_client(judge_roles, 120), monitor, "judge")
        llm = TracedLLM(_client(os.environ.get("AGENT_ROLES", "extractor,extractor_backup"), 60),
                        monitor, "agent")

        def make_agent(b: LoadedBook) -> Agent:  # cheap: the book's name index is already built
            return Agent(llm, TracedGuard(LeakGuard(b.names, judge=judge), monitor),
                         max_steps=8, protocol="tools", graph=b.graph is not None)
    limits = Limits(daily=int(os.environ.get("DAILY_QUESTIONS", 60)),
                    per_ip=int(os.environ.get("PER_IP", 5)),
                    window=float(os.environ.get("PER_IP_WINDOW", 600)))
    return create_library_app(library, make_agent, limits=limits, monitor=monitor)


def main() -> None:
    import uvicorn

    uvicorn.run(create_from_data(), host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", 8000)), proxy_headers=True)


if __name__ == "__main__":
    main()
