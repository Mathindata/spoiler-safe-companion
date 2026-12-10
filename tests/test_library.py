"""The library: splitting many heading styles, the catalog lookup, the manifest."""

import pytest

from companion.library.catalog import find, read_catalog
from companion.library.fetch import candidate_urls
from companion.library.manifest import MANIFEST, load_manifest
from companion.library.sections import SplitError, split_sections, to_int

WORDS = "He walked along the street and thought about everything that had happened that day. " * 4


def body(tag):
    return f"{tag} {WORDS}\n\n{WORDS}"


def test_numbers_in_every_spelling():
    assert [to_int(t) for t in ["12", "XII", "xii", "twelve", "Twenty-Three", "forty one"]] == [12, 12, 12, 12, 23, 41]


def test_parts_restart_chapters_and_contents_is_skipped():
    # Crime and Punishment style: a contents list first, then PART / CHAPTER, numbers restart.
    toc = "CONTENTS\n\nPART I\nCHAPTER I\nCHAPTER II\nPART II\nCHAPTER I\n\n"
    text = (toc + "PART I\n\nCHAPTER I\n\n" + body("p1c1") + "\n\nCHAPTER II\n\n" + body("p1c2")
            + "\n\nPART II\n\nCHAPTER I\n\n" + body("p2c1") + "\n")
    out = split_sections(text, levels=["part"])
    assert [s.label for s in out.sections] == ["Part 1, Chapter 1", "Part 1, Chapter 2", "Part 2, Chapter 1"]
    assert [s.index for s in out.sections] == [1, 2, 3]
    assert out.sections[0].text.startswith("p1c1")
    assert "PART II" not in out.sections[1].text  # a container heading ends the section before it


def test_nested_containers_and_epilogue():
    # Karamazov style: Part > Book > Chapter, books numbered across parts, then an epilogue.
    text = ("PART I\n\nBook I. The History of a Family\n\nChapter I. Fyodor\n\n" + body("a")
            + "\n\nChapter II. He Gets Rid\n\n" + body("b")
            + "\n\nPART II\n\nBook II. An Unfortunate Gathering\n\nChapter I. They Arrive\n\n" + body("c")
            + "\n\nEPILOGUE\n\nChapter I. Plans\n\n" + body("d") + "\n")
    out = split_sections(text, levels=["part", "book"], epilogue=True)
    assert [s.label for s in out.sections] == ["Part 1, Book 1, Chapter 1", "Part 1, Book 1, Chapter 2",
                                               "Part 2, Book 2, Chapter 1", "Epilogue, Chapter 1"]
    assert out.sections[0].title == "Fyodor"


def test_bare_numerals_and_word_numbers():
    meta = "I\n\n" + body("one") + "\n\nII\n\n" + body("two") + "\n\nIII\n\n" + body("three") + "\n"
    assert [s.label for s in split_sections(meta, chapter="bare").sections] == ["Chapter 1", "Chapter 2", "Chapter 3"]
    anna = "PART ONE\n\nChapter 1\n\n" + body("x") + "\n\nChapter 2\n\n" + body("y") + "\n"
    assert len(split_sections(anna, levels=["part"]).sections) == 2


def test_bare_needs_a_blank_line_after_so_the_pronoun_never_counts():
    text = "I\n\n" + body("one") + "\n\nI\nsaid nothing at all that evening.\n\nII\n\n" + body("two") + "\n"
    assert [s.text[:3] for s in split_sections(text, chapter="bare").sections] == ["one", "two"]


def test_either_style_mixes_chapter_words_and_bare_numerals():
    text = ("PART I\n\nCHAPTER I\n\n" + body("a") + "\n\nEPILOGUE\n\nI\n\n" + body("b")
            + "\n\nII\n\n" + body("c") + "\n")
    out = split_sections(text, levels=["part"], chapter="either", epilogue=True)
    assert [s.label for s in out.sections] == ["Part 1, Chapter 1", "Epilogue, Chapter 1", "Epilogue, Chapter 2"]


def test_gaps_stop_the_split_instead_of_guessing():
    text = "CHAPTER I\n\n" + body("a") + "\n\nCHAPTER III\n\n" + body("c") + "\n"
    with pytest.raises(SplitError, match="1..n"):
        split_sections(text)


def test_confirmed_count_must_match_and_short_sections_are_flagged():
    text = "CHAPTER I\n\n" + body("a") + "\n\nCHAPTER II\n\nToo short.\n"
    with pytest.raises(SplitError, match="expected 3"):
        split_sections(text, expected=3)
    assert any("only 2 words" in w for w in split_sections(text).warnings)


def test_no_headings_is_an_error_not_an_empty_book():
    with pytest.raises(SplitError, match="no section headings"):
        split_sections(WORDS)


def test_catalog_lookup_by_title_words_and_author():
    csv_text = ("Text#,Type,Issued,Title,Language,Authors,Subjects,LoCC,Bookshelves\n"
                "2554,Text,2006-03-28,Crime and Punishment,en,\"Dostoyevsky, Fyodor, 1821-1881\",,,\n"
                "9999,Text,2010-01-01,\"Crime and Punishment: A Study\",en,\"Someone, Else\",,,\n"
                "1111,Sound,2008-01-01,Crime and Punishment,en,\"Dostoyevsky, Fyodor, 1821-1881\",,,\n"
                "2222,Text,2009-01-01,Crime and Punishment,de,\"Dostoyevsky, Fyodor, 1821-1881\",,,\n")
    hits = find(read_catalog(csv_text), "Crime and Punishment", "Dostoyevsky")
    assert [e.id for e in hits] == [2554]  # not the audio book, not German, not another author


def test_catalog_with_unknown_headers_fails_clearly():
    with pytest.raises(ValueError, match="no column"):
        read_catalog("Number,Name\n1,X\n")


def test_mirror_layouts():
    urls = candidate_urls(1184, "https://example.org/gutenberg/")
    assert urls == ["https://example.org/gutenberg/1184/pg1184.txt",
                    "https://example.org/gutenberg/1/1/8/1184/1184-0.txt",
                    "https://example.org/gutenberg/1/1/8/1184/1184.txt"]
    assert candidate_urls(5, "https://m")[1] == "https://m/0/5/5-0.txt"


def test_the_shipped_manifest_loads_and_keys_are_unique():
    books = load_manifest(MANIFEST)
    assert len(books) == 12 and books["monte-cristo"].legacy and books["monte-cristo"].gutenberg == 1184
    for spec in books.values():
        if not spec.legacy:
            assert spec.chapter in ("chapter", "bare", "either")


def test_spaced_contents_list_loses_to_the_real_headings():
    # Contents entries separated by blank lines look exactly like headings: the last
    # occurrence of each key must win, so the contents never become (empty) sections.
    toc = "CONTENTS\n\nCHAPTER I. Arrival\n\nCHAPTER II. Departure\n\n"
    text = toc + "CHAPTER I. Arrival\n\n" + body("real1") + "\n\nCHAPTER II. Departure\n\n" + body("real2") + "\n"
    out = split_sections(text)
    assert [s.text[:5] for s in out.sections] == ["real1", "real2"] and not out.warnings


def test_cli_builds_only_what_was_verified(tmp_path, monkeypatch, capsys):
    """inspect -> verify (a wrong count is refused) -> build -> check, offline: the text is
    already in the cache, so nothing is downloaded."""
    import json
    import sys

    from companion.library.__main__ import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "books.toml").write_text(
        '[[book]]\nkey = "toy"\ntitle = "Toy"\nauthor = "N"\ngutenberg = 99\nlevels = ["part"]\n'
        'chapter = "bare"\n', encoding="utf-8")
    para = "The old man walked to the river and spoke with Raskolnikov about the money. " * 6
    body = "".join(f"\n\nPART {p}\n\n" + "".join(f"\n{r}\n\n{para}\n" for r in ("I", "II"))
                   for p in ("I", "II"))
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "pg99.txt").write_text(
        "*** START OF THE PROJECT GUTENBERG EBOOK TOY ***\n" + body + "\n*** END OF THE PROJECT GUTENBERG EBOOK TOY ***\n")

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["library", *argv])
        try:
            main()
        except SystemExit as e:
            return str(e.code)
        return capsys.readouterr().out

    assert "not verified" in run("build", "--embedder", "hash", "--no-upload")
    assert "4 sections" in run("inspect", "toy")
    assert "expected 3" in run("verify", "toy", "--sections", "3")
    run("verify", "toy", "--sections", "4")
    lock = json.loads((tmp_path / "config" / "library.lock.json").read_text())
    assert lock["toy"]["sections"] == 4 and lock["toy"]["hash"]
    out = run("build", "--embedder", "hash")
    assert "4 sections" in out and "vectors -> data/vectors/toy.npz" in out
    assert "vectors in data/qdrant/library" in run("build", "--embedder", "hash", "--qdrant")
    chunks = json.loads((tmp_path / "data" / "chunks" / "toy.json").read_text())["chunks"]
    assert chunks[2]["label"] == "Part 2, Chapter 1" and {c["book"] for c in chunks} == {"toy"}
    assert "ok  toy" in run("check", "--embedder", "hash")
    # the text changes after verification: build refuses it
    raw = tmp_path / "data" / "raw" / "pg99.txt"
    raw.write_text(raw.read_text().replace("river", "sea"))
    assert "differs from the verified" in run("build", "--embedder", "hash", "--no-upload")


def test_catalog_falls_back_to_the_next_url_and_unzips(tmp_path, monkeypatch):
    import gzip
    import urllib.error

    from companion.library import catalog

    tried = []

    class Resp:
        def __init__(self, data): self.data = data
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return self.data

    def fake(req, timeout):
        tried.append(req.full_url)
        if len(tried) == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Response object too large", {}, None)
        return Resp(gzip.compress(b"Text#,Title\\n1,X\\n"))
    monkeypatch.setattr(catalog.net, "urlopen", fake)
    path = catalog.download_catalog(tmp_path)
    assert tried == catalog.CATALOG_URLS[:2]
    assert path.read_bytes().startswith(b"Text#,Title")


def test_missing_first_container_heading_is_inferred():
    """Resurrection's text prints BOOK II. and BOOK III. but not BOOK I."""
    from companion.library.sections import split_sections

    para = "Nekhludoff thought about the prison and the trial and the peasants. " * 8
    text = "".join(f"\n\nCHAPTER {r}.\n\n{para}\n" for r in ("I", "II"))
    for b in ("II", "III"):
        text += f"\n\nBOOK {b}.\n\n" + "".join(f"\n\nCHAPTER {r}.\n\n{para}\n" for r in ("I", "II"))
    labels = [s.label for s in split_sections(text, levels=["book"]).sections]
    assert labels == ["Book 1, Chapter 1", "Book 1, Chapter 2", "Book 2, Chapter 1",
                      "Book 2, Chapter 2", "Book 3, Chapter 1", "Book 3, Chapter 2"]
