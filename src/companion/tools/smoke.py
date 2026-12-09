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

EXPECTED_TOOLS = {"book_info", "search_passages", "resolve_name", "character_profile",
                  "relationship", "timeline"}


async def check(url: str) -> list[str]:
    problems = []
    async with Client(url) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        if missing := EXPECTED_TOOLS - names:
            problems.append(f"missing tools: {sorted(missing)}")
        info = json.loads((await c.call_tool("book_info", {})).content[0].text)
        last = info["chapters"]
        for chapter in sorted({min(3, last), min(8, last)}):
            r = await c.call_tool("search_passages", {"query": "why was Dantes arrested",
                                                      "upto_chapter": chapter, "k": 10})
            if r.is_error:
                problems.append(f"search at chapter {chapter} failed: {r.content[0].text}")
                continue
            got = [p["chapter"] for p in json.loads(r.content[0].text)["passages"]]
            if not got:
                problems.append(f"search at chapter {chapter} returned nothing")
            if any(ch > chapter for ch in got):
                problems.append(f"SPOILER: chapter {chapter} search returned chapters {got}")
        r = await c.call_tool("search_passages", {"query": "x", "upto_chapter": last + 1})
        if not r.is_error:
            problems.append("an out-of-range chapter was accepted")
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
