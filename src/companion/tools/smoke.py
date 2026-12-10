"""Smoke test a running MCP server: it answers, and it never returns a passage past the chapter.

    python -m companion.tools.smoke --url http://127.0.0.1:8000/mcp

Used by CI against the Docker container, and after a deploy against the public URL.
Exits non-zero on any failure.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

from mcp import Client

EXPECTED_TOOLS = {"list_books", "book_info", "search_passages", "resolve_name", "character_profile",
                  "relationship", "timeline"}


QUERIES = {"monte-cristo": "why was Dantes arrested"}
GENERIC = "letter money house door said"  # words every novel has


async def check(url: str) -> list[str]:
    """Every book: search stays inside the book and the bookmark; bad input is refused."""
    problems = []
    async with Client(url) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        if missing := EXPECTED_TOOLS - names:
            problems.append(f"missing tools: {sorted(missing)}")
        books = json.loads((await c.call_tool("list_books", {})).content[0].text)["books"]
        if not books:
            problems.append("the library is empty")
        for book in books:
            key, last = book["key"], book["sections"]
            info = json.loads((await c.call_tool("book_info", {"book": key})).content[0].text)
            if len(info["sections"]) != last:
                problems.append(f"{key}: book_info lists {len(info['sections'])} sections, not {last}")
            for chapter in sorted({min(3, last), min(8, last)}):
                r = await c.call_tool("search_passages", {"query": QUERIES.get(key, GENERIC), "book": key,
                                                          "upto_chapter": chapter, "k": 10})
                if r.is_error:
                    problems.append(f"{key}: search at section {chapter} failed: {r.content[0].text}")
                    continue
                out = json.loads(r.content[0].text)
                got = [p["chapter"] for p in out["passages"]]
                if not got:
                    problems.append(f"{key}: search at section {chapter} returned nothing")
                if any(ch > chapter for ch in got):
                    problems.append(f"SPOILER: {key} search at section {chapter} returned {got}")
                if out.get("book") != key:
                    problems.append(f"{key}: search answered for book {out.get('book')!r}")
            r = await c.call_tool("search_passages", {"query": "x", "book": key, "upto_chapter": last + 1})
            if not r.is_error:
                problems.append(f"{key}: an out-of-range section was accepted")
            print(f"  {key}: {last} sections ok", flush=True)
        if len(books) > 1:
            r = await c.call_tool("search_passages", {"query": "x", "upto_chapter": 1})
            if not r.is_error:
                problems.append("a search with no book was accepted in a library of several books")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000/mcp")
    ap.add_argument("--wait", type=float, default=90, help="seconds to wait for the server to start")
    a = ap.parse_args()

    deadline = time.monotonic() + a.wait
    while True:
        try:
            problems = asyncio.run(check(a.url))
            break
        except Exception as err:  # noqa: BLE001 - not up yet, or down
            if time.monotonic() > deadline:
                sys.exit(f"server at {a.url} not reachable: {err!r}")
            time.sleep(3)
    for p in problems:
        print("FAIL", p)
    if problems:
        sys.exit(1)
    print(f"ok: {a.url} serves all tools, and searches stay within the reader's chapter")


if __name__ == "__main__":
    main()
