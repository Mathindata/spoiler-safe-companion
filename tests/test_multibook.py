"""Many books in one shared collection: the book is a filter key, set by code like the chapter."""

import asyncio
import json

import pytest
from mcp import Client
from test_agent import BOOK4, Scripted

from companion.agent.loop import Agent
from companion.guard.leak_guard import LeakGuard
from companion.models import ReaderState
from companion.store.embed import HashEmbedder
from companion.store.library import BookInfo, Library, labels_from, load
from companion.store.vectors import ChunkIndex
from companion.tools.mcp_server import build_library_server

# Book "b" is an exact copy of book "a" with section labels: identical text is the hardest
# case for the book filter (equal scores), so any leak across books would show.
BOOK_B = [c.model_copy(update={"label": f"Part 1, Chapter {c.chapter}"}) for c in BOOK4]


@pytest.fixture
def shared():
    index = ChunkIndex(HashEmbedder(), multi_book=True, collection="library")
    index.add_book("a", BOOK4, log=lambda *_: None)
    index.add_book("b", BOOK_B, log=lambda *_: None)
    return index


@pytest.fixture
def library(shared):
    loads = []
    infos = {"a": BookInfo("a", "Book A", "Author A", 4), "b": BookInfo("b", "Book B", "Author B", 4)}

    def loader(key):
        loads.append(key)
        return load(infos[key], shared.scroll(key), shared, graph=None)
    lib = Library(infos, loader, max_loaded=1)
    lib.loads = loads
    return lib


def test_book_filter_holds_even_for_identical_text(shared):
    for book in ("a", "b"):
        hits = shared.search("Busoni Edmond dead priest inn", ReaderState(chapter=4, book=book), k=20)
        assert hits and {c.book for c, _ in hits} == {book}


def test_add_book_replaces_one_book_only(shared):
    assert shared.count("a") == shared.count("b") == len(BOOK4)
    shared.add_book("a", BOOK4[:2], log=lambda *_: None)
    assert shared.count("a") == 2 and shared.count("b") == len(BOOK4)
    assert shared.books() == {"a": 2, "b": len(BOOK4)}


def test_scroll_returns_reading_order_with_the_book_set(shared):
    chunks = shared.scroll("b")
    assert [c.id for c in chunks] == [c.id for c in sorted(BOOK4, key=lambda c: (c.chapter, c.position))]
    assert {c.book for c in chunks} == {"b"} and chunks[0].label == "Part 1, Chapter 1"


def test_labels_default_and_gaps_are_errors():
    assert labels_from(BOOK4)[0] == "Chapter 1"
    with pytest.raises(ValueError, match="incomplete"):
        labels_from([c for c in BOOK4 if c.chapter != 2])


def test_least_recently_used_book_is_dropped(library):
    library.get("a")
    library.get("a")
    library.get("b")
    library.get("a")
    assert library.loads == ["a", "b", "a"]  # max_loaded=1: "a" was evicted by "b", then reloaded


def call(server, tool, **args):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(tool, args)
    r = asyncio.run(go())
    return r.is_error, (r.content[0].text if r.is_error else json.loads(r.content[0].text))


def test_mcp_tools_take_the_book(library):
    server = build_library_server(library)
    err, out = call(server, "list_books")
    assert not err and [b["key"] for b in out["books"]] == ["a", "b"]
    err, out = call(server, "book_info", book="b")
    assert out["sections"]["3"] == "Part 1, Chapter 3" and out["knowledge_graph_upto"] == 0
    err, out = call(server, "search_passages", query="Busoni", upto_chapter=2, book="b", k=10)
    assert not err and all(p["chapter"] <= 2 for p in out["passages"])
    assert out["passages"][0]["label"].startswith("Part 1, Chapter")


def test_mcp_book_errors_are_reasons(library):
    server = build_library_server(library)
    err, msg = call(server, "search_passages", query="Busoni", upto_chapter=2)
    assert err and "book is required" in msg
    err, msg = call(server, "search_passages", query="Busoni", upto_chapter=2, book="zzz")
    assert err and "unknown book" in msg
    err, msg = call(server, "search_passages", query="Busoni", upto_chapter=9, book="a")
    assert err and "between 1 and 4" in msg
    err, msg = call(server, "character_profile", name="Busoni", upto_chapter=2, book="a")
    assert err and "no knowledge graph" in msg


def test_agent_sets_the_book_itself(library):
    server = build_library_server(library)
    llm = Scripted([{"tool": "search_passages", "args": {"query": "priest", "book": "a"}},
                    {"answer": "A priest called Busoni arrived at the inn.", "citations": ["ch002-000"]}])
    agent = Agent(llm, LeakGuard(library.get("b").names, judge=llm))

    async def go():
        async with Client(server) as c:
            return await agent.run("Who came to the inn?", 2, c, book="b")
    res = asyncio.run(go())
    assert res.trace[0]["args"]["book"] == "b"  # the model asked for "a"; the code decided
    assert res.passed


def test_web_api_serves_books_and_keeps_answers_apart(library):
    from fastapi.testclient import TestClient

    from companion.web.app import create_library_app

    def make_agent(b):
        llm = Scripted([{"tool": "search_passages", "args": {"query": "priest"}},
                        {"answer": "A priest called Busoni arrived at the inn.", "citations": ["ch002-000"]}])
        return Agent(llm, LeakGuard(b.names, judge=llm))

    app = create_library_app(library, make_agent)
    with TestClient(app) as c:
        assert [b["key"] for b in c.get("/api/books").json()["books"]] == ["a", "b"]
        assert c.get("/api/books/b").json()["labels"][1] == "Part 1, Chapter 2"
        assert c.get("/api/books/zzz").status_code == 404
        r = c.post("/api/ask", json={"question": "Who came to the inn?", "chapter": 2, "book": "b"}).json()
        assert r["status"] == "answered" and r["book"] == "b"
        assert r["citations"][0]["label"] == "Part 1, Chapter 2"
        # same words, other book: not served from book b's cache
        r2 = c.post("/api/ask", json={"question": "Who came to the inn?", "chapter": 2, "book": "a"}).json()
        assert not r2["cached"] and r2["book"] == "a"
        assert c.post("/api/ask", json={"question": "Who came?", "chapter": 2, "book": "zzz"}).status_code == 422
        assert c.post("/api/ask", json={"question": "Who came?", "chapter": 9, "book": "a"}).status_code == 422


def test_labels_name_the_position_in_the_reply(library):
    server = build_library_server(library)
    llm = Scripted([{"answer": "Not revealed yet.", "citations": [], "not_found": True}])
    agent = Agent(llm, LeakGuard(library.get("b").names, judge=llm))

    async def go():
        async with Client(server) as c:
            return await agent.run("Who is the count?", 3, c, book="b", label="Part 1, Chapter 3")
    res = asyncio.run(go())
    assert res.outcome == "not_found" and "up to Part 1, Chapter 3" in res.text


def test_from_environment_finds_what_is_stored(tmp_path, monkeypatch):
    """A manifest of three books: the legacy one (own index), a new one (shared local
    collection) and one not built yet, which must not be offered."""
    import json as _json

    from companion.store.library import from_environment

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "books.toml").write_text(
        '[[book]]\nkey = "old"\ntitle = "Old"\nauthor = "A"\ngutenberg = 7\nlegacy = true\n\n'
        '[[book]]\nkey = "new"\ntitle = "New"\nauthor = "B"\nlevels = ["part"]\n\n'
        '[[book]]\nkey = "later"\ntitle = "Later"\nauthor = "C"\n', encoding="utf-8")
    (tmp_path / "config" / "library.lock.json").write_text(_json.dumps({"new": {"sections": 4}}))
    chunks_dir = tmp_path / "data" / "chunks"
    chunks_dir.mkdir(parents=True)
    dump = lambda cs: _json.dumps({"embedder": "hash", "chunks": [c.model_dump() for c in cs]})  # noqa: E731
    (chunks_dir / "7.json").write_text(dump(BOOK4))
    ChunkIndex(HashEmbedder(), path=str(tmp_path / "data" / "qdrant" / "7")).build(BOOK4, log=lambda *_: None)
    shared = ChunkIndex(HashEmbedder(), path=str(tmp_path / "data" / "qdrant" / "library"),
                        collection="library", multi_book=True)
    shared.add_book("new", BOOK_B, log=lambda *_: None)
    shared.close()

    lib = from_environment(embedder=HashEmbedder())
    try:
        assert [(b.key, b.sections) for b in lib.books()] == [("old", 4), ("new", 4)]
        old, new = lib.get("old"), lib.get("new")
        assert old.labels[0] == "Chapter 1" and new.labels[0] == "Part 1, Chapter 1"
        state = ReaderState(chapter=2, book="new")
        hits = new.retriever.search("Busoni priest", state, k=5, mode="hybrid")
        assert hits and all(h.chunk.book == "new" and h.chunk.chapter <= 2 for h in hits)
        hits = old.retriever.search("Busoni priest", ReaderState(chapter=2, book="old"), k=5, mode="dense")
        assert hits and all(h.chunk.chapter <= 2 for h in hits)
    finally:
        lib.close()


def test_agent_is_not_offered_graph_tools_a_book_lacks(library):
    server = build_library_server(library)
    seen = {}

    class Spy(Scripted):
        def complete(self, system, user, json_mode=True):
            seen.setdefault("system", system)
            return super().complete(system, user, json_mode)
    llm = Spy([{"answer": "Not revealed yet.", "citations": [], "not_found": True}])
    agent = Agent(llm, LeakGuard(library.get("a").names, judge=llm), graph=False)

    async def go():
        async with Client(server) as c:
            return await agent.run("Who?", 2, c, book="a")
    asyncio.run(go())
    assert "search_passages" in seen["system"]
    assert not any(t in seen["system"] for t in ("character_profile", "timeline", "list_books"))


def test_vector_matrix_masks_before_ranking(tmp_path):
    from companion.store.matrix import VectorMatrix

    emb = HashEmbedder()
    both = [c.model_copy(update={"book": "a"}) for c in BOOK4] + \
           [c.model_copy(update={"book": "b"}) for c in BOOK_B]
    path = tmp_path / "v.npz"
    VectorMatrix.save(path, both, VectorMatrix.embed(emb, both, log=lambda *_: None), "hash")
    m = VectorMatrix.load(path, emb, both)
    for chapter in (1, 2, 3, 4):
        hits = m.search("Busoni Edmond dead priest inn", ReaderState(chapter=chapter, book="b"), k=50)
        assert hits and all(c.chapter <= chapter and c.book == "b" for c, _ in hits)
    # same ranking as Qdrant's exact search would give: scores descending
    scores = [s for _, s in m.search("Busoni", ReaderState(chapter=4, book="a"), k=10)]
    assert scores == sorted(scores, reverse=True)
    with pytest.raises(ValueError, match="does not match"):
        VectorMatrix.load(path, emb, both[:-1])


def test_from_environment_prefers_vector_files(tmp_path, monkeypatch):
    import json as _json

    from companion.store.library import from_environment
    from companion.store.matrix import VectorMatrix

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "books.toml").write_text('[[book]]\nkey = "new"\ntitle = "New"\nauthor = "B"\n')
    (tmp_path / "config" / "library.lock.json").write_text(_json.dumps({"new": {"sections": 4}}))
    (tmp_path / "data" / "chunks").mkdir(parents=True)
    (tmp_path / "data" / "chunks" / "new.json").write_text(
        _json.dumps({"embedder": "hash", "chunks": [c.model_dump() for c in BOOK_B]}))
    chunks = [c.model_copy(update={"book": "new"}) for c in BOOK_B]
    emb = HashEmbedder()
    VectorMatrix.save(tmp_path / "data" / "vectors" / "new.npz", chunks,
                      VectorMatrix.embed(emb, chunks, log=lambda *_: None), "hash")
    lib = from_environment(embedder=emb)
    b = lib.get("new")
    assert isinstance(b.retriever.index, VectorMatrix)
    hits = b.retriever.search("Busoni priest", ReaderState(chapter=2, book="new"), k=5, mode="dense")
    assert hits and all(h.chunk.chapter <= 2 for h in hits)
