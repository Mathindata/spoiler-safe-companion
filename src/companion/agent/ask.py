"""Ask the companion a question as a reader at a given chapter.

    python -m companion.agent.ask "Why was Dantes arrested?" --chapter 8
    python -m companion.agent.ask "Who is Busoni?" --chapter 30 --show-trace
    python -m companion.agent.ask "..." --chapter 8 --url http://127.0.0.1:8000/mcp   (running server)

Without --url the MCP server runs in-process (same protocol, no network).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import replace

from mcp import Client

from ..guard.leak_guard import LeakGuard, NameIndex
from ..llm import ChatClient, FallbackClient, load_env, load_model
from ..store.cli import load_chunks, open_graph, open_retriever
from ..tools.mcp_server import build_server
from .loop import Agent


def _client(roles: str, timeout: float | None = None) -> FallbackClient:
    """A reader is waiting, so a slow model is cut off early and the next one tried."""
    cfgs = [load_model(r.strip()) for r in roles.split(",") if r.strip()]
    if timeout:
        cfgs = [replace(c, timeout=min(c.timeout, timeout)) for c in cfgs]
    # No retry on a 503 or a timeout: with a reader waiting, the next model is the retry.
    return FallbackClient([ChatClient(c, overload_retries=0) for c in cfgs])


async def ask(question: str, chapter: int, book: int, url: str | None, agent_roles: str,
              judge_roles: str | None, max_steps: int, timeout: float = 60, protocol: str = "tools",
              judge_timeout: float = 120):
    chunks, _ = load_chunks(book)
    guard = LeakGuard(NameIndex(chunks), judge=_client(judge_roles, judge_timeout) if judge_roles else None)
    agent = Agent(_client(agent_roles, timeout), guard, max_steps=max_steps, protocol=protocol)
    server_retriever = None if url else open_retriever(book)
    server = url or build_server(server_retriever, open_graph(book),
                                 chapters=max(c.chapter for c in chunks))
    try:
        async with Client(server) as client:
            return await agent.run(question, chapter, client)
    finally:
        if not url:  # close Qdrant now, not during interpreter shutdown
            server_retriever.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--chapter", type=int, required=True, help="last chapter you have finished")
    ap.add_argument("--book", type=int, default=1184)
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
        print(f"  [{ref}] chapter {ev.chapter}: {ev.text[:160]}{'...' if len(ev.text) > 160 else ''}")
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
