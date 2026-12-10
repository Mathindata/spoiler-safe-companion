"""Call the MCP server from the terminal, as any MCP client would.

    python -m companion.tools.client                          list the tools
    python -m companion.tools.client list_books
    python -m companion.tools.client search_passages query="why was Dantes arrested" upto_chapter=8 book=monte-cristo
    python -m companion.tools.client character_profile name=Danglars upto_chapter=5

By default it starts the server itself over stdio. With --url it talks to a running
HTTP server instead:  --url http://127.0.0.1:8000/mcp
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from mcp import Client, StdioServerParameters


def parse_args(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        out[key] = int(value) if value.lstrip("-").isdigit() else value
    return out


async def run(server, tool: str | None, args: dict) -> None:
    async with Client(server) as c:
        if tool is None:
            for t in (await c.list_tools()).tools:
                req = ", ".join(t.input_schema.get("required", []))
                print(f"{t.name}({req})\n    {(t.description or '').splitlines()[0]}")
            return
        r = await c.call_tool(tool, args)
        text = r.content[0].text
        print(("TOOL ERROR: " + text) if r.is_error else json.dumps(json.loads(text), indent=1, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tool", nargs="?")
    ap.add_argument("args", nargs="*", help="key=value pairs")
    ap.add_argument("--url", help="URL of a running HTTP server")
    ap.add_argument("--root", help="project folder holding data/ (default: the server's own)")
    a = ap.parse_args()
    server_args = ["-m", "companion.tools.mcp_server"]
    if a.root:
        server_args += ["--root", a.root]
    server = a.url or StdioServerParameters(command=sys.executable, args=server_args)
    try:
        asyncio.run(run(server, a.tool, parse_args(a.args)))
    except Exception:  # noqa: BLE001 - the server's own error is the useful one
        cmd = a.url or f"python {' '.join(server_args)}"
        sys.exit(f"Could not talk to the MCP server. Run it directly to see why:\n  {cmd}")


if __name__ == "__main__":
    main()
