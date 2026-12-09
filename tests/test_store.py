import pytest

from companion.models import Chunk, ReaderState
from companion.store.embed import HashEmbedder
from companion.store.graph import KnowledgeGraph
from companion.store.keyword import BM25, tokenize
from companion.store.retrieve import RRF_K, Retriever, SpoilerError
from companion.store.vectors import ChunkIndex


def chunk(ch, pos, text):
    return Chunk(id=f"ch{ch:03d}-{pos:03d}", chapter=ch, position=pos, char_start=0,
                 char_end=len(text), text=text)


BOOK = [
    chunk(1, 0, "Edmond came home to the harbour of Marseilles on the ship Pharaon."),
    chunk(1, 1, "He was to marry Mercedes within the week, the lovely Catalan girl."),
    chunk(2, 0, "A priest called Busoni arrived at the inn and asked many questions."),
    chunk(3, 0, "I am not Busoni, he said. I am Edmond, come back from the dead."),
    chunk(3, 1, "Busoni Busoni Busoni: the name was everywhere in the city now."),
]


def test_tokenize_drops_accents_and_stopwords():
    assert tokenize("The priest Dantès' was AT the inn") == ["priest", "dantes", "inn"]


def test_bm25_finds_names_and_respects_the_chapter():
    bm = BM25(BOOK)
    hits = bm.search("Busoni priest", ReaderState(chapter=2), k=5)
    assert hits[0][0].id == "ch002-000"
    assert all(c.chapter <= 2 for c, _ in hits)
    assert bm.search("Busoni", ReaderState(chapter=1), k=5) == []  # nothing before chapter 2


def test_bm25_statistics_ignore_unread_chapters():
    # Same scores for a chapter-2 reader whether or not chapter 3 exists:
    # later mentions of "Busoni" must not lower its idf today.
    q, state = "Busoni priest", ReaderState(chapter=2)
    with_future = BM25(BOOK).search(q, state, k=5)
    without = BM25([c for c in BOOK if c.chapter <= 2]).search(q, state, k=5)
    assert [(c.id, round(s, 9)) for c, s in with_future] == [(c.id, round(s, 9)) for c, s in without]


def test_bm25_saturates_repeated_words():
    bm = BM25(BOOK)
    scores = dict((c.id, s) for c, s in bm.search("Busoni", ReaderState(chapter=3), k=5))
    # Three mentions score higher than one, but far less than three times higher.
    assert scores["ch003-001"] > scores["ch002-000"]
    assert scores["ch003-001"] < 2 * scores["ch002-000"]


def test_dense_index_filters_inside_the_search():
    index = ChunkIndex(HashEmbedder())
    index.build(BOOK, log=lambda *_: None)
    assert index.count() == len(BOOK)
    hits = index.search("Edmond come back from the dead", ReaderState(chapter=2), k=10)
    assert hits and all(c.chapter <= 2 for c, _ in hits)
    assert index.search("anything", ReaderState(chapter=3), k=10)[0][0].chapter <= 3


def test_hybrid_rrf_rewards_agreement():
    index = ChunkIndex(HashEmbedder())
    index.build(BOOK, log=lambda *_: None)
    r = Retriever(BM25(BOOK), index)
    hits = r.search("priest Busoni inn questions", ReaderState(chapter=3), k=3, mode="hybrid")
    top = hits[0]
    assert top.chunk.id == "ch002-000" and set(top.ranks) == {"bm25", "dense"}
    assert top.score == pytest.approx(sum(1 / (RRF_K + n) for n in top.ranks.values()))


def test_retriever_never_returns_unread_chapters():
    index = ChunkIndex(HashEmbedder())
    index.build(BOOK, log=lambda *_: None)
    r = Retriever(BM25(BOOK), index)
    for c in (1, 2, 3):
        for q in ["Busoni", "Edmond", "dead", "Mercedes marry", "city name"]:
            assert all(h.chunk.chapter <= c for h in r.search(q, ReaderState(chapter=c), k=5))


def test_spoiler_guard_trips_if_a_store_misbehaves():
    class LeakyBM25(BM25):
        def search(self, query, state, k=10):
            return [(BOOK[-1], 1.0)]  # ignores the filter
    with pytest.raises(SpoilerError):
        Retriever(LeakyBM25(BOOK)).search("x", ReaderState(chapter=1), mode="bm25")


# ------------------------------------------------------------- knowledge graph

@pytest.fixture
def graph(tmp_path):
    from test_extractor import run_all  # the toy book: Busoni is revealed as Edmond in ch 3
    run_all(tmp_path)
    return KnowledgeGraph.from_dir(tmp_path)


def test_profile_before_and_after_the_reveal(graph):
    before = graph.character_profile("Busoni", ReaderState(chapter=2))
    assert before["found"] and before["also_known_as"] == []
    assert [f["statement"] for f in before["facts"]] == ["Busoni arrived at the inn"]
    after = graph.character_profile("Busoni", ReaderState(chapter=3))
    assert after["also_known_as"] == ["Edmond"]
    statements = [f["statement"] for f in after["facts"]]
    assert "Edmond to marry Mercedes" in statements  # Edmond's facts now count for Busoni


def test_unknown_or_unseen_names(graph):
    assert graph.character_profile("Busoni", ReaderState(chapter=1))["found"] is False
    assert graph.resolve_name("Busoni", ReaderState(chapter=1))["matches"] == []
    r = graph.resolve_name("Busoni", ReaderState(chapter=3))
    assert r["matches"][0]["also_known_as"] == ["Edmond"]


def test_relationship_and_timeline(graph):
    rel = graph.relationship("Busoni", "Edmond", ReaderState(chapter=2))
    assert rel["same_person"] is False
    assert graph.relationship("Busoni", "Edmond", ReaderState(chapter=3))["same_person"] is True
    t = graph.timeline("Edmond", ReaderState(chapter=3))
    assert [e["chapter"] for e in t["events"]] == sorted(e["chapter"] for e in t["events"])
    assert any("same as" in e["statement"] for e in t["events"])
    assert graph.last_chapter == 3


def test_bm25_variants_stem_and_question_words():
    assert tokenize("He was arrested", stem=True) == ["arrest"]
    docs = [chunk(1, 0, "The magistrate came to arrest him at the wedding."),
            chunk(1, 1, "Where shall we go, asked the sailor, where indeed.")]
    q, state = "Where was he arrested?", ReaderState(chapter=1)
    plain = BM25(docs).search(q, state, k=2)
    assert plain[0][0].position == 1  # "where" matches, "arrested" does not
    tuned = BM25(docs, stem=True, question_words=True).search(q, state, k=2)
    assert tuned[0][0].position == 0 and len(tuned) == 1
