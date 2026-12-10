"""The MCP server, tested through a real MCP client connected in-process."""

import asyncio
import json

import pytest
from mcp import Client
from test_store import BOOK

from companion.store.embed import HashEmbedder
from companion.store.graph import KnowledgeGraph
from companion.store.keyword import BM25
from companion.store.retrieve import Retriever
from companion.store.vectors import ChunkIndex
from companion.tools.mcp_server import build_server


@pytest.fixture
def server(tmp_path):
    from test_extractor import run_all  # toy book: Busoni revealed as Edmond in chapter 3

    run_all(tmp_path)
    index = ChunkIndex(HashEmbedder())
    index.build(BOOK, log=lambda *_: None)
    return build_server(Retriever(BM25(BOOK), index), KnowledgeGraph.from_dir(tmp_path), chapters=3)


def call(server, tool, **args):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(tool, args)
    r = asyncio.run(go())
    return r.is_error, (r.content[0].text if r.is_error else json.loads(r.content[0].text))


def test_every_content_tool_requires_the_chapter(server):
    async def go():
        async with Client(server) as c:
            return (await c.list_tools()).tools
    tools = {t.name: t for t in asyncio.run(go())}
    assert set(tools) == {"list_books", "book_info", "search_passages", "resolve_name",
                          "character_profile", "relationship", "timeline"}
    for name, t in tools.items():
        if name not in ("book_info", "list_books"):
            assert "upto_chapter" in t.input_schema["required"], name


def test_search_passages_respects_the_chapter(server):
    for c in (1, 2, 3):
        err, out = call(server, "search_passages", query="Busoni Edmond dead", upto_chapter=c, k=10)
        assert not err and out["passages"]
        assert all(p["chapter"] <= c for p in out["passages"])


def test_bad_input_returns_a_reason_the_agent_can_use(server):
    err, msg = call(server, "search_passages", query="x", upto_chapter=99)
    assert err and "between 1 and 3" in msg
    err, msg = call(server, "search_passages", query="x", upto_chapter=1, mode="magic")
    assert err and "mode must be one of" in msg


def test_graph_tools_hide_the_reveal_until_its_chapter(server):
    _, before = call(server, "character_profile", name="Busoni", upto_chapter=2)
    _, after = call(server, "character_profile", name="Busoni", upto_chapter=3)
    assert before["also_known_as"] == [] and after["also_known_as"] == ["Edmond"]
    _, rel = call(server, "relationship", a="Busoni", b="Edmond", upto_chapter=2)
    assert rel["same_person"] is False
    _, unseen = call(server, "resolve_name", name="Busoni", upto_chapter=1)
    assert unseen["matches"] == []


def test_book_info(server):
    _, info = call(server, "book_info")
    assert info["chapters"] == 3 and info["knowledge_graph_upto"] == 3


def test_search_defaults_to_hybrid(server):
    # Chosen by evals/agent_queries.jsonl (Dec 8): hybrid 12/14, dense 9/14 at k=5.
    async def go():
        async with Client(server) as c:
            return {t.name: t for t in (await c.list_tools()).tools}
    schema = asyncio.run(go())["search_passages"].input_schema
    assert schema["properties"]["mode"]["default"] == "hybrid"
