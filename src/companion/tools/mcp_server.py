"""MCP server: a library of novels, searchable without spoilers, as tools any MCP client can call.

    python -m companion.tools.mcp_server                      stdio (Claude Desktop, local agent)
    python -m companion.tools.mcp_server --http --port 8000   Streamable HTTP at /mcp (Docker, deployment)

Every content tool REQUIRES `upto_chapter`: the reader's position (section 1..N of the book,
in reading order; book_info lists what each number is called, e.g. "Part 2, Chapter 3").
The position is part of every call, so no client, prompt or model can ask for "everything"
and skip the spoiler rule. It is enforced here, in the tool layer, not left to the agent.

Tools
    list_books()                                       the library: key, title, author, sections
    book_info(book)                                    a book's section labels, graph coverage
    search_passages(query, upto_chapter, book, k, mode) text from sections 1..upto_chapter
    resolve_name(name, upto_chapter, book)             which known character a name means
    character_profile(name, upto_chapter, book)        who this is and what is currently true
    relationship(a, b, upto_chapter, book)             how two characters are connected so far
    timeline(name, upto_chapter, book)                 events involving a character, in order

`book` may be left out when the library holds one book. The graph tools exist only for books
with a knowledge graph. Errors the caller can fix (unknown book, bad position, empty query)
come back as tool errors with the reason, so an agent can correct itself.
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
from ..store.library import Library, LoadedBook
from ..store.retrieve import Retriever

INSTRUCTIONS = """\
Tools for answering questions about a novel WITHOUT SPOILERS.
Always pass book (from list_books) and upto_chapter = the reader's position: the number of
the last section they finished (book_info gives each number's name, e.g. "Part 2, Chapter 3").
Every tool returns only what a reader knows by then. If a tool finds nothing, the answer may simply not be
revealed yet: say so, and never fill the gap from your own knowledge of the book.
Cite chapters for every claim."""

MODES = ("dense", "hybrid", "bm25")
PROJECT_ROOT = Path(__file__).resolve().parents[3]  # src/companion/tools/ -> project folder


def build_server(
    retriever: Retriever, graph: KnowledgeGraph | None, chapters: int | None = None,
    title: str = "The Count of Monte Cristo", chunks=None,
) -> MCPServer:
    """One book (the original setup, and the tests). `chunks` gives section labels; without
    them every section is "Chapter n"."""
    from ..models import Chunk

    if chunks is None:
        chunks = [Chunk(id=f"ch{i:03d}-000", chapter=i, position=0, char_start=0, char_end=0, text="")
                  for i in range(1, (chapters or 1) + 1)]
    return build_library_server(Library.single(retriever, graph, list(chunks), title))


def build_library_server(library: Library) -> MCPServer:
    server = MCPServer("spoiler-safe-companion", instructions=INSTRUCTIONS)

    def pick(book: str | None) -> LoadedBook:
        if book is None:
            if len(library.info) == 1:
                return library.get(library.default())
            raise ToolError("book is required: call list_books for the keys")
        if book not in library.info:
            raise ToolError(f"unknown book {book!r}: call list_books for the keys")
        return library.get(book)

    def reader(b: LoadedBook, upto_chapter: int) -> ReaderState:
        n = b.info.sections
        if not 1 <= upto_chapter <= n:
            raise ToolError(f"upto_chapter must be between 1 and {n} for {b.info.title}, got {upto_chapter}")
        return ReaderState(chapter=upto_chapter, book=b.info.key)

    def graph_of(b: LoadedBook) -> KnowledgeGraph:
        if b.graph is None:
            raise ToolError(f"{b.info.title} has no knowledge graph; use search_passages instead")
        return b.graph

    def graph_note(b: LoadedBook, state: ReaderState) -> dict:
        if state.chapter > b.graph.last_chapter:
            return {"coverage_note": f"The knowledge graph covers sections 1-{b.graph.last_chapter} "
                                     "only; use search_passages for later sections."}
        return {}

    @server.tool()
    def list_books() -> dict:
        """The books in the library: key (pass it as `book`), title, author, number of sections."""
        return {"books": [{"key": i.key, "title": i.title, "author": i.author, "sections": i.sections}
                          for i in library.books()]}

    @server.tool()
    def book_info(book: str | None = None) -> dict:
        """A book's title, its sections (number -> name, e.g. 3 -> "Part 1, Chapter 3"), and how
        far its knowledge graph reaches (0 = no graph)."""
        b = pick(book)
        return {"book": b.info.key, "title": b.info.title, "author": b.info.author,
                "chapters": b.info.sections, "sections": {i + 1: lab for i, lab in enumerate(b.labels)},
                "knowledge_graph_upto": b.graph.last_chapter if b.graph else 0,
                "search_passages_upto": b.info.sections}

    @server.tool()
    def search_passages(query: str, upto_chapter: int, book: str | None = None, k: int = 5,
                        mode: str = "hybrid") -> dict:
        """Find passages of the book that answer a question, only from sections 1..upto_chapter.

        mode: "hybrid" (meaning + exact words; default: best on the agent's own short
        keyword queries, 86% vs 64% for dense), "dense" (meaning; best on full reader
        questions), or "bm25" (exact words only). Returns passages with their section numbers
        and names.
        """
        b = pick(book)
        state = reader(b, upto_chapter)
        if not query.strip():
            raise ToolError("query is empty")
        if mode not in MODES:
            raise ToolError(f"mode must be one of {MODES}")
        k = max(1, min(k, 10))
        hits = b.retriever.search(query, state, k=k, mode=mode)
        return {
            "book": b.info.key, "upto_chapter": upto_chapter,
            "passages": [
                {"chapter": h.chunk.chapter, "label": b.label(h.chunk.chapter), "id": h.chunk.id,
                 "text": clean_display(h.chunk.text)}
                for h in hits
            ],
        }

    @server.tool()
    def resolve_name(name: str, upto_chapter: int, book: str | None = None) -> dict:
        """Which known character or place a name refers to by this point, and their other names."""
        b = pick(book)
        state = reader(b, upto_chapter)
        return graph_of(b).resolve_name(name, state) | graph_note(b, state)

    @server.tool()
    def character_profile(name: str, upto_chapter: int, book: str | None = None) -> dict:
        """Who a character is, their other known names, and the facts currently true about them,
        each with the section and the exact quote it comes from."""
        b = pick(book)
        state = reader(b, upto_chapter)
        return graph_of(b).character_profile(name, state) | graph_note(b, state)

    @server.tool()
    def relationship(a: str, b: str, upto_chapter: int, book: str | None = None) -> dict:
        """How two characters are connected so far, and whether they are known to be the same person."""
        bk = pick(book)
        state = reader(bk, upto_chapter)
        return graph_of(bk).relationship(a, b, state) | graph_note(bk, state)

    @server.tool()
    def timeline(name: str, upto_chapter: int, book: str | None = None) -> dict:
        """Everything involving a character so far, in reading order, with sections and quotes."""
        b = pick(book)
        state = reader(b, upto_chapter)
        return graph_of(b).timeline(name, state) | graph_note(b, state)

    return server


def main() -> None:
    from ..store.library import from_environment

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--http", action="store_true", help="serve Streamable HTTP instead of stdio")
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)),
                    help="default: $PORT (set by Cloud Run and Render), else 8000")
    ap.add_argument("--root", default=str(PROJECT_ROOT),
                    help="project folder holding data/ and config/ (default: this checkout)")
    ap.add_argument("--book", help=argparse.SUPPRESS)  # old one-book flag: every book is served now
    args = ap.parse_args()
    os.chdir(args.root)  # apps such as Claude Desktop start servers in another folder

    server = build_library_server(from_environment())
    if args.http:
        server.run("streamable-http", host=args.host, port=args.port, stateless_http=True)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
