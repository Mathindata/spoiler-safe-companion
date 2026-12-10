"""Find Gutenberg ebook numbers from the official catalog, instead of typing them from memory.

The catalog (pg_catalog.csv, "an Excel-compatible CSV spreadsheet of eBook metadata",
updated weekly) is offered for machine use and its data is public domain. It is downloaded
once to data/raw/ on your machine. Its columns are not documented, so they are found by
header name, and a change in the headers stops with a clear error.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import net

CATALOG_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
# Tried in order: gzipped first (several times smaller; some caches and proxies refuse a
# large uncompressed file with "503 Response object too large"), then a mirror, then plain.
CATALOG_URLS = [CATALOG_URL + ".gz",
                "https://gutenberg.pglaf.org/cache/epub/feeds/pg_catalog.csv.gz",
                CATALOG_URL]
USER_AGENT = "spoiler-safe-companion/0.2 (personal research project)"


@dataclass(frozen=True)
class Entry:
    id: int
    title: str
    authors: str
    language: str


def download_catalog(cache_dir: str | Path = "data/raw") -> Path:
    """data/raw/pg_catalog.csv, downloaded once. A copy saved by hand from a browser, as
    pg_catalog.csv or pg_catalog.csv.gz in data/raw, is used as it is."""
    folder = Path(cache_dir)
    path = folder / "pg_catalog.csv"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    gz = folder / "pg_catalog.csv.gz"
    if not gz.exists():
        errors = []
        for url in CATALOG_URLS:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with net.urlopen(req, timeout=180) as resp:
                    data = resp.read()
            except urllib.error.URLError as err:  # HTTPError included
                errors.append(f"{url}: {err}")
                continue
            if url.endswith(".gz"):
                gz.write_bytes(data)
            else:
                path.write_bytes(data)
                return path
            break
        else:
            raise SystemExit(
                "Could not download the Gutenberg catalog:\n  " + "\n  ".join(errors) +
                f"\nDownload it in your browser instead:\n  {CATALOG_URLS[0]}\n"
                f"save it as {gz}, and run the command again.")
    path.write_bytes(gzip.decompress(gz.read_bytes()))
    return path


def _column(header: list[str], *names: str) -> int:
    low = [h.strip().lower() for h in header]
    for name in names:
        if name in low:
            return low.index(name)
    raise ValueError(f"catalog has no column named any of {names}; header is {header}")


def read_catalog(text: str) -> list[Entry]:
    rows = csv.reader(io.StringIO(text))
    header = next(rows)
    i_id = _column(header, "text#", "text #", "id", "etext number")
    i_title = _column(header, "title")
    i_auth = _column(header, "authors", "author")
    i_lang = _column(header, "language", "languages")
    try:
        i_type = _column(header, "type")
    except ValueError:
        i_type = None
    out = []
    for r in rows:
        if len(r) <= max(i_id, i_title, i_auth, i_lang):
            continue
        if i_type is not None and r[i_type].strip().lower() != "text":
            continue
        try:
            out.append(Entry(int(r[i_id]), r[i_title], r[i_auth], r[i_lang]))
        except ValueError:
            continue
    return out


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z]+", s.lower())


def find(entries: list[Entry], title: str, author: str, language: str = "en") -> list[Entry]:
    """Catalog entries in `language` whose title contains every title word and whose authors
    mention the author's name. Exact title matches first, then lower numbers (older and
    usually the main edition)."""
    want = set(_words(title)) - {"the", "a", "an", "of", "and"}
    hits = [e for e in entries
            if language in e.language.lower()
            and want <= set(_words(e.title))
            and author.lower() in e.authors.lower()]

    def rank(e: Entry):
        main = e.title.split("\n")[0].split(";")[0].split(":")[0].strip().lower()
        return (main != title.lower(), e.id)
    return sorted(hits, key=rank)
