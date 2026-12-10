"""Ask the companion a question as a reader at a given place in a book.

    python -m companion.agent.ask "Why was Dantes arrested?" --chapter 8
    python -m companion.agent.ask "Who is Sonya?" --book crime-and-punishment --chapter 12
    python -m companion.agent.ask "Who is Busoni?" --chapter 30 --show-trace
    python -m companion.agent.ask "..." --chapter 8 --url http://127.0.0.1:8000/mcp   (running server)

--chapter is the section number (1..N in reading order); `python -m companion.library list`
and the book_info tool show what each number is called ("Part 2, Chapter 3").

Without --url the MCP server runs in-process (same protocol, no network).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import replace

from mcp import Client

from ..guard.leak_guard import LeakGuard
from ..llm import ChatClient, FallbackClient, load_env, load_model
from ..store.library import from_environment
from ..tools.mcp_server import build_library_server
from .loop import Agent


def _client(roles: str, timeout: float | None = None) -> FallbackClient:
    """A reader is waiting, so a slow model is cut off early and the next one tried."""
    cfgs = [load_model(r.strip()) for r in roles.split(",") if r.strip()]
    if timeout:
        cfgs = [replace(c, timeout=min(c.timeout, timeout)) for c in cfgs]
    # No retry on a 503 or a timeout: with a reader waiting, the next model is the retry.
    return FallbackClient([ChatClient(c, overload_retries=0) for c in cfgs])


async def ask(question: str, chapter: int, book: str, url: str | None, agent_roles: str,
              judge_roles: str | None, max_steps: int, timeout: float = 60, protocol: str = "tools",
              judge_timeout: float = 120):
    library = from_environment(max_loaded=1)
    try:
        return await _ask(library, question, chapter, book, url, agent_roles, judge_roles, max_steps,
                          timeout, protocol, judge_timeout)
    finally:
        library.close()


async def _ask(library, question, chapter, book, url, agent_roles, judge_roles, max_steps, timeout,
               protocol, judge_timeout):
    if book not in library.info:
        raise SystemExit(f"book {book!r} is not stored here; stored: {', '.join(library.info) or 'none'}")
    b = library.get(book)
    if not 1 <= chapter <= b.info.sections:
        raise SystemExit(f"--chapter must be between 1 and {b.info.sections} for {b.info.title}")
    guard = LeakGuard(b.names, judge=_client(judge_roles, judge_timeout) if judge_roles else None)
    agent = Agent(_client(agent_roles, timeout), guard, max_steps=max_steps, protocol=protocol,
                  graph=b.graph is not None)
    server = url or build_library_server(library)
    async with Client(server) as client:
        res = await agent.run(question, chapter, client, book=book, label=b.label(chapter))
    res.labels = b.labels
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--chapter", type=int, required=True, help="last section you have finished (1..N)")
    ap.add_argument("--book", default="monte-cristo", help="book key (python -m companion.library list)")
    ap.add_argument("--url", help="URL of a running MCP server (default: in-process)")
    ap.add_argument("--agent-role", default="extractor,extractor_backup")
    ap.add_argument("--judge-role", default="gemma_fast,extractor",
                    help="model(s) for the support check; 'none' to skip it")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--judge-timeout", type=float, default=120,
                    help="seconds per judge call (Gemma needs more than 60)")
    ap.add_argument("--timeout", type=float, default=60,
                    help="seconds to wait for one model call before trying the next model")
    ap.add_argument("--show-trace", action="store_true")
    ap.add_argument("--protocol", choices=["json", "tools"], default="tools",
                    help="agent actions as JSON text, or as native function calls")
    args = ap.parse_args()

    load_env()
    judge = None if args.judge_role == "none" else args.judge_role
    res = asyncio.run(ask(args.question, args.chapter, args.book, args.url,
                          args.agent_role, judge, args.max_steps, args.timeout,
                          args.protocol, args.judge_timeout))

    print(f"\n{res.text}\n")
    for ref in res.citations:
        ev = res.evidence[ref]
        print(f"  [{ref}] {res.labels[ev.chapter - 1]}: {ev.text[:160]}{'...' if len(ev.text) > 160 else ''}")
    checks = " -> ".join(f"{v.check}" + ("" if v.ok else " FAILED") for v in res.verdicts)
    print(f"\nguard: {checks or 'no answer given'}{'' if res.passed else ' (fallback shown)'}")
    for v in res.verdicts:
        if not v.ok:
            print(f"  rejected ({v.check}): {v.reason}")
    if args.show_trace:
        print("\ntrace:")
        for step in res.trace:
            print("  " + json.dumps(step, ensure_ascii=False)[:300])


if __name__ == "__main__":
    main()
