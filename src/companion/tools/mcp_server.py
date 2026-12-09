"""MCP server: the book's search and knowledge graph as tools any MCP client can call.

    python -m companion.tools.mcp_server                      stdio (Claude Desktop, local agent)
    python -m companion.tools.mcp_server --http --port 8000   Streamable HTTP at /mcp (Docker, deployment)

Every content tool REQUIRES `upto_chapter`: the reader's position is part of every call,
so no client, prompt or model can ask for "everything" and skip the spoiler rule. It is
enforced here, in the tool layer, not left to the agent.

Tools
    book_info()                                   title, chapter count, knowledge-graph coverage
    search_passages(query, upto_chapter, k, mode) book text from chapters 1..upto_chapter
    resolve_name(name, upto_chapter)              which known character a name means, other names
    character_profile(name, upto_chapter)         who this is and what is currently true
    relationship(a, b, upto_chapter)              how two characters are connected so far
    timeline(name, upto_chapter)                  events involving a character, in reading order

Errors the caller can fix (bad chapter, empty query) come back as tool errors with the
reason, so an agent can correct itself.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ..ingest.gutenberg import clean_display
from ..models import ReaderState
from ..store.graph import KnowledgeGraph
from ..store.retrieve import Retriever

INSTRUCTIONS = """\
Tools for answering questions about a novel WITHOUT SPOILERS.
Always pass upto_chapter = the last chapter the reader has finished. Every tool returns
only what a reader knows by then. If a tool finds nothing, the answer may simply not be
revealed yet: say so, and never fill the gap from your own knowledge of the book.
Cite chapters for every claim."""

MODES = ("dense", "hybrid", "bm25")
PROJECT_ROOT = Path(__file__).resolve().parents[3]  # src/companion/tools/ -> project folder


def build_server(
    retriever: Retriever, graph: KnowledgeGraph, chapters: int, title: str = "The Count of Monte Cristo",
) -> MCPServer:
    server = MCPServer("spoiler-safe-companion", instructions=INSTRUCTIONS)

    def reader(upto_chapter: int) -> ReaderState:
        if not 1 <= upto_chapter <= chapters:
            raise ToolError(f"upto_chapter must be between 1 and {chapters}, got {upto_chapter}")
        return ReaderState(chapter=upto_chapter)

    def graph_note(state: ReaderState) -> dict:
        if state.chapter > graph.last_chapter:
            return {"coverage_note": f"The knowledge graph covers chapters 1-{graph.last_chapter} "
                                     "only; use search_passages for later chapters."}
        return {}

    @server.tool()
    def book_info() -> dict:
        """The book's title, its number of chapters, and how far the knowledge graph reaches."""
        return {"title": title, "chapters": chapters, "knowledge_graph_upto": graph.last_chapter,
                "search_passages_upto": chapters}

    @server.tool()
    def search_passages(query: str, upto_chapter: int, k: int = 5, mode: str = "hybrid") -> dict:
        """Find passages of the book that answer a question, only from chapters 1..upto_chapter.

        mode: "hybrid" (meaning + exact words; default: best on the agent's own short
        keyword queries, 86% vs 64% for dense), "dense" (meaning; best on full reader
        questions), or "bm25" (exact words only). Returns passages with their chapter numbers.
        """
        state = reader(upto_chapter)
        if not query.strip():
            raise ToolError("query is empty")
        if mode not in MODES:
            raise ToolError(f"mode must be one of {MODES}")
        k = max(1, min(k, 10))
        hits = retriever.search(query, state, k=k, mode=mode)
        return {
            "upto_chapter": upto_chapter,
            "passages": [
                {"chapter": h.chunk.chapter, "id": h.chunk.id,
                 "text": clean_display(h.chunk.text)}
                for h in hits
            ],
        }

    @server.tool()
    def resolve_name(name: str, upto_chapter: int) -> dict:
        """Which known character or place a name refers to by this chapter, and their other names."""
        state = reader(upto_chapter)
        return graph.resolve_name(name, state) | graph_note(state)

    @server.tool()
    def character_profile(name: str, upto_chapter: int) -> dict:
        """Who a character is, their other known names, and the facts currently true about them,
        each with the chapter and the exact quote it comes from."""
        state = reader(upto_chapter)
        return graph.character_profile(name, state) | graph_note(state)

    @server.tool()
    def relationship(a: str, b: str, upto_chapter: int) -> dict:
        """How two characters are connected so far, and whether they are known to be the same person."""
        state = reader(upto_chapter)
        return graph.relationship(a, b, state) | graph_note(state)

    @server.tool()
    def timeline(name: str, upto_chapter: int) -> dict:
        """Everything involving a character so far, in reading order, with chapters and quotes."""
        state = reader(upto_chapter)
        return graph.timeline(name, state) | graph_note(state)

    return server


def main() -> None:
    from ..store.cli import load_chunks, open_graph, open_retriever

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--book", type=int, default=1184)
    ap.add_argument("--http", action="store_true", help="serve Streamable HTTP instead of stdio")
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)),
                    help="default: $PORT (set by Cloud Run and Render), else 8000")
    ap.add_argument("--title", default="The Count of Monte Cristo")
    ap.add_argument("--root", default=str(PROJECT_ROOT),
                    help="project folder holding data/ (default: this checkout)")
    args = ap.parse_args()
    os.chdir(args.root)  # apps such as Claude Desktop start servers in another folder

    chunks, _ = load_chunks(args.book)
    server = build_server(open_retriever(args.book), open_graph(args.book),
                          chapters=max(c.chapter for c in chunks), title=args.title)
    if args.http:
        server.run("streamable-http", host=args.host, port=args.port, stateless_http=True)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
