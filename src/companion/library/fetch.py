"""Download book texts from a Project Gutenberg mirror, politely, on your own machine.

Gutenberg asks that many books be downloaded from a mirror, not the main site, and that
nobody access it from hosted servers. So this runs on your laptop only, never in CI or on
the deployed service; it waits between downloads; and each text is cached in data/raw/
(the same cache the one-book pipeline uses), so a book is fetched once.

Mirror layouts are not documented on the mirror list, so the known ones are tried in
order and the first that answers is used:
    <base>/<id>/pg<id>.txt                      the "cache/epub" layout (gutenberg-epub mirrors)
    <base>/<d1>/<d2>/<d3>/<id>/<id>-0.txt       the classic layout, UTF-8 file
    <base>/<d1>/<d2>/<d3>/<id>/<id>.txt         the classic layout, plain file
Set GUTENBERG_MIRROR to choose another mirror.
"""

from __future__ import annotations

import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import net

MIRRORS = [
    "https://mirror.cs.odu.edu/gutenberg-epub",  # Old Dominion University, cache/epub layout
    "https://gutenberg.pglaf.org",               # Project Gutenberg, San Diego, classic layout
]
USER_AGENT = "spoiler-safe-companion/0.2 (personal research project)"
PAUSE = 2.0  # seconds between requests, as in Gutenberg's own robot example


def candidate_urls(book_id: int, base: str) -> list[str]:
    base = base.rstrip("/")
    digits = str(book_id)
    if len(digits) == 1:
        classic = f"{base}/0/{digits}"
    else:
        classic = f"{base}/{'/'.join(digits[:-1])}/{digits}"
    return [f"{base}/{digits}/pg{digits}.txt", f"{classic}/{digits}-0.txt", f"{classic}/{digits}.txt"]


def fetch(book_id: int, cache_dir: str | Path = "data/raw", log=print) -> Path:
    path = Path(cache_dir) / f"pg{book_id}.txt"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    mirrors = [os.environ["GUTENBERG_MIRROR"]] if os.environ.get("GUTENBERG_MIRROR") else MIRRORS
    tried = []
    for base in mirrors:
        for url in candidate_urls(book_id, base):
            time.sleep(PAUSE)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with net.urlopen(req, timeout=60) as resp:
                    data = resp.read()
            except (urllib.error.URLError, TimeoutError) as err:
                tried.append(f"{url}: {err}")
                continue
            path.write_bytes(data)
            log(f"  pg{book_id}: {len(data) // 1024} KB from {url}")
            return path
    raise RuntimeError(f"could not download ebook {book_id} from any mirror:\n  " + "\n  ".join(tried))
