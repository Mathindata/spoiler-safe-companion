import pytest

from companion.ingest.chapters import SplitError, split_chapters
from companion.ingest.chunker import chunk_book, chunk_chapter
from companion.ingest.gutenberg import strip_boilerplate

RAW = """﻿The Project Gutenberg eBook of A Toy Novel\r
\r
*** START OF THE PROJECT GUTENBERG EBOOK A TOY NOVEL ***\r
\r
Contents\r
\r
 Chapter 1. The Harbour\r
 Chapter 2. The Priest\r
 Chapter 3. The Reveal\r
\r
VOLUME ONE\r
\r
Chapter 1. The Harbour\r
\r
Edmond came home to the harbour on a bright morning.\r
He was to marry Mercedes within the week.\r
\r
His father waited at the small house by the sea.\r
\r
Chapter 2. The Priest\r
\r
A priest called Busoni arrived at the inn and asked many questions.\r
\r
Nobody knew where he came from.\r
\r
VOLUME TWO\r
\r
Chapter 3. The Reveal\r
\r
"I am not Busoni," he said. "I am Edmond, come back from the dead."\r
\r
*** END OF THE PROJECT GUTENBERG EBOOK A TOY NOVEL ***\r
License text that must not survive.\r
"""


@pytest.fixture
def book():
    return strip_boilerplate(RAW)


def test_strip_boilerplate(book):
    assert "START OF" not in book and "END OF" not in book
    assert "License text" not in book
    assert "\r" not in book and not book.startswith("﻿")


def test_split_skips_contents_and_volumes(book):
    chapters = split_chapters(book, expected=3)
    assert [c.number for c in chapters] == [1, 2, 3]
    assert chapters[1].title == "The Priest"
    assert chapters[0].text.startswith("Edmond came home")
    assert all("VOLUME" not in c.text for c in chapters)
    assert "Contents" not in chapters[0].text


def test_split_rejects_gaps():
    with pytest.raises(SplitError):
        split_chapters("Chapter 1. A\n\ntext\n\nChapter 3. C\n\ntext\n")


def test_split_rejects_wrong_count(book):
    with pytest.raises(SplitError):
        split_chapters(book, expected=4)


def test_roman_numerals():
    chapters = split_chapters("CHAPTER I\n\none\n\nCHAPTER II\n\ntwo\n\nCHAPTER III\n\nthree\n")
    assert [c.number for c in chapters] == [1, 2, 3]


def test_chunks_stay_inside_chapters(book):
    chapters = split_chapters(book)
    chunks = chunk_book(chapters, max_tokens=12, overlap=1)
    by_number = {c.number: c for c in chapters}
    for ch in chunks:
        source = by_number[ch.chapter].text
        # Exact slice of its own chapter, so citations can be checked.
        assert source[ch.char_start : ch.char_end].rstrip("\n") == ch.text
    # Positions restart at 0 in every chapter and count up.
    for n in by_number:
        assert [c.position for c in chunks if c.chapter == n] == list(
            range(sum(c.chapter == n for c in chunks))
        )


def test_overlap_and_progress():
    from companion.ingest.chapters import Chapter

    body = "\n\n".join(f"Short paragraph number {i} here." for i in range(6))
    chapter = Chapter(number=1, title="t", text=body)
    chunks = chunk_chapter(chapter, max_tokens=14, overlap=1)  # about two paragraphs each
    assert len(chunks) >= 3
    # Each chunk starts after the previous one starts: the loop always moves on.
    starts = [c.char_start for c in chunks]
    assert starts == sorted(set(starts))
    # Neighbours overlap by a paragraph.
    assert chunks[1].char_start < chunks[0].char_end


def test_clean_display_drops_page_markers_only():
    from companion.ingest.gutenberg import clean_display
    # Seen in the real book: "0093m" at the start of a passage.
    assert clean_display("0093m  “True; but that gentleman") == "“True; but that gentleman"
    assert clean_display("In 1815, 300 men and 12m of rope") == "In 1815, 300 men and 12m of rope"
