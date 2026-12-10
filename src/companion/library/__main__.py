"""Grow the library one checked book at a time. Run on your own machine (Gutenberg asks that
nobody download from hosted servers), then push config/library.lock.json.

    python -m companion.library list                 every book: id, fetched, verified, built
    python -m companion.library resolve              find Gutenberg numbers in the catalog
    python -m companion.library resolve --pick the-trial=7849    choose another edition
    python -m companion.library fetch                download the resolved texts (cached)
    python -m companion.library inspect the-idiot    the outline the manifest's styles find
    python -m companion.library verify the-idiot --sections 50   record a checked split
    python -m companion.library build                chunk and embed verified books
    python -m companion.library check                stored chunks and vectors agree with the lock?

The rule behind the order: a book is built only after a person has looked at its outline
and typed the number of sections. A wrong split moves the spoiler line (chapter 12's text
filed under chapter 11 is a spoiler for a reader at 11), so it is checked by eye once, and
the text's hash is recorded so a changed download cannot slip past that check.

Where vectors go: data/vectors/<key>.npz, one small numpy file per book, searched exactly in
memory with no server. Commit them with the chunk files. With --qdrant, build also uploads
to a Qdrant collection (Qdrant Cloud when QDRANT_URL and QDRANT_API_KEY are set, else the
local folder data/qdrant/library), for anyone who prefers a vector server.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from ..ingest.chunker import chunk_book
from ..ingest.gutenberg import strip_boilerplate
from ..models import Chunk
from .catalog import download_catalog, find, read_catalog
from .fetch import fetch
from .manifest import BookSpec, gutenberg_id, load_lock, load_manifest, save_lock, text_hash
from .sections import Outline, SplitError, split_sections


def _pick(specs: dict[str, BookSpec], keys: list[str]) -> list[BookSpec]:
    unknown = [k for k in keys if k not in specs]
    if unknown:
        sys.exit(f"not in config/books.toml: {', '.join(unknown)}")
    return [specs[k] for k in keys] if keys else list(specs.values())


def _text(spec: BookSpec, lock: dict) -> str:
    gid = gutenberg_id(spec, lock)
    if not gid:
        sys.exit(f"{spec.key}: no Gutenberg number yet; run `resolve` first")
    path = fetch(gid)
    return strip_boilerplate(path.read_text(encoding="utf-8"))


def _split(spec: BookSpec, text: str, expected: int | None = None) -> Outline:
    return split_sections(text, levels=spec.levels, chapter=spec.chapter, epilogue=spec.epilogue,
                          expected=expected)


def section_chunks(spec: BookSpec, outline: Outline) -> list[Chunk]:
    """Chunks with the book and each section's label set (the one-book chunker, per section)."""
    labels = {s.index: s.label for s in outline.sections}
    chunks = chunk_book(s.as_chapter() for s in outline.sections)
    return [c.model_copy(update={"book": spec.key, "label": labels[c.chapter]}) for c in chunks]


def _embedder(kind: str):
    from ..store.cli import make_embedder
    return make_embedder(kind)


def _index(kind: str):
    from ..llm import load_env
    from ..store.library import shared_index
    from ..store.vectors import ChunkIndex

    load_env()  # QDRANT_URL / QDRANT_API_KEY may live in .env
    idx = shared_index(_embedder(kind))
    if idx is None:  # no cloud and no local collection yet: create the local one
        from ..store.library import COLLECTION, DATA
        idx = ChunkIndex(_embedder(kind), path=str(DATA / "qdrant" / COLLECTION), collection=COLLECTION,
                         multi_book=True)
    return idx


# ------------------------------------------------------------------------------- commands


def cmd_list(specs, lock, args) -> None:
    from ..store.library import chunk_file

    print(f"{'key':<24} {'gutenberg':>9}  {'fetched':<7}  {'sections':>8}  {'built':<5}  title")
    for spec in specs.values():
        gid = gutenberg_id(spec, lock)
        fetched = gid and (fetch.__globals__["Path"]("data/raw") / f"pg{gid}.txt").exists()
        sections = lock.get(spec.key, {}).get("sections", "legacy" if spec.legacy else "-")
        built = chunk_file(spec).exists()
        print(f"{spec.key:<24} {gid or '?':>9}  {'yes' if fetched else 'no':<7}  {sections!s:>8}  "
              f"{'yes' if built else 'no':<5}  {spec.title} ({spec.author})")


def cmd_resolve(specs, lock, args) -> None:
    picks = dict(p.split("=", 1) for p in args.pick or [])
    for key, gid in picks.items():
        if key not in specs:
            sys.exit(f"--pick: {key!r} is not in config/books.toml")
        lock.setdefault(key, {})["gutenberg"] = int(gid)
        lock[key].pop("sections", None)  # another edition: the old check no longer holds
        lock[key].pop("hash", None)
        print(f"{key}: set to ebook {gid} (verify it again)")
    if picks:
        save_lock(lock)
        return
    entries = read_catalog(download_catalog().read_text(encoding="utf-8"))
    for spec in _pick(specs, args.keys):
        if gutenberg_id(spec, lock):
            print(f"{spec.key}: ebook {gutenberg_id(spec, lock)} (already set)")
            continue
        hits = find(entries, spec.title, spec.author)
        if not hits:
            print(f"{spec.key}: NOTHING found for {spec.title!r} by {spec.author!r}; "
                  "fix the title or author in the manifest, or --pick key=id")
            continue
        lock.setdefault(spec.key, {})["gutenberg"] = hits[0].id
        print(f"{spec.key}: ebook {hits[0].id}  {hits[0].title.splitlines()[0][:70]}")
        for e in hits[1:5]:
            print(f"      or {e.id:>6}  {e.title.splitlines()[0][:70]}  ({e.authors[:40]})")
    save_lock(lock)
    print("\nCheck each choice (a translation, not a volume or a collection), then `fetch`.")


def cmd_fetch(specs, lock, args) -> None:
    for spec in _pick(specs, args.keys):
        gid = gutenberg_id(spec, lock)
        if not gid:
            print(f"{spec.key}: skipped, no Gutenberg number (run `resolve`)")
            continue
        fetch(gid)
        print(f"{spec.key}: data/raw/pg{gid}.txt")


def cmd_inspect(specs, lock, args) -> None:
    spec = _pick(specs, [args.key])[0]
    text = _text(spec, lock)
    print(f"{spec.title}: {len(text.split()):,} words. The text begins:\n")
    print("   " + "\n   ".join(text.strip().splitlines()[:8]) + "\n")
    try:
        outline = _split(spec, text)
    except SplitError as err:
        sys.exit(f"split failed: {err}\nChange levels/chapter/epilogue for {spec.key} in config/books.toml.")
    secs = outline.sections
    print(f"{len(secs)} sections with levels={spec.levels} chapter={spec.chapter!r} "
          f"epilogue={spec.epilogue}:")
    per = Counter(", ".join(s.label.split(", ")[:-1]) or "(no container)" for s in secs)
    for container, n in per.items():
        print(f"   {container:<28} {n:>3} chapter{'' if n == 1 else 's'}")
    show = secs if args.all or len(secs) <= 12 else secs[:5] + [None] + secs[-5:]
    print()
    for s in show:
        if s is None:
            print("   ...")
            continue
        words = len(s.text.split())
        first = " ".join(s.text.split()[:9])
        print(f"   {s.index:>3}  {s.label:<28} {words:>6} words  {s.title[:30]!r}  {first[:60]}")
    for w in outline.warnings:
        print(f"   WARNING: {w}")
    print(f"\nIf this matches the book's real contents, record it:\n"
          f"   python -m companion.library verify {spec.key} --sections {len(secs)}")


def cmd_verify(specs, lock, args) -> None:
    spec = _pick(specs, [args.key])[0]
    if spec.legacy:
        sys.exit(f"{spec.key} is a legacy book: its split was verified by the one-book pipeline")
    text = _text(spec, lock)
    try:
        outline = _split(spec, text, expected=args.sections)
    except SplitError as err:
        sys.exit(f"not verified: {err}")
    entry = lock.setdefault(spec.key, {})
    entry.update(gutenberg=gutenberg_id(spec, lock), sections=len(outline.sections), hash=text_hash(text),
                 style={"levels": spec.levels, "chapter": spec.chapter, "epilogue": spec.epilogue})
    save_lock(lock)
    print(f"{spec.key}: {len(outline.sections)} sections recorded in config/library.lock.json")


def cmd_build(specs, lock, args) -> None:
    from ..store.library import chunk_file, read_chunk_file

    todo = []
    for spec in _pick(specs, args.keys):
        entry = lock.get(spec.key, {})
        if spec.legacy:
            path = chunk_file(spec)
            if not path.exists():
                print(f"{spec.key}: skipped, {path.as_posix()} not found (build it with companion.store.cli)")
                continue
            chunks, kind = read_chunk_file(path)
            if kind != args.embedder:
                print(f"{spec.key}: skipped, its chunks were embedded with {kind!r}, not {args.embedder!r}")
                continue
            chunks = [c.model_copy(update={"book": spec.key, "label": c.label or f"Chapter {c.chapter}"})
                      for c in chunks]
            todo.append((spec, chunks))  # its chunk file stays as it is
            continue
        if "sections" not in entry:
            print(f"{spec.key}: skipped, not verified (inspect it, then verify)")
            continue
        text = _text(spec, lock)
        if text_hash(text) != entry.get("hash"):
            print(f"{spec.key}: skipped, the text differs from the verified one (inspect and verify again)")
            continue
        outline = _split(spec, text, expected=entry["sections"])
        chunks = section_chunks(spec, outline)
        path = chunk_file(spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"book": spec.key, "embedder": args.embedder,
                                    "chunks": [c.model_dump() for c in chunks]}, ensure_ascii=False),
                        encoding="utf-8")
        print(f"{spec.key}: {len(outline.sections)} sections, {len(chunks)} chunks -> {path.as_posix()}")
        todo.append((spec, chunks))
    if args.no_upload or not todo:
        return
    from ..store.library import vector_file
    from ..store.matrix import VectorMatrix

    embedder = _embedder(args.embedder)
    for spec, chunks in todo:
        vecs = VectorMatrix.embed(embedder, chunks, log=lambda m: print(m, end="\r", flush=True))
        VectorMatrix.save(vector_file(spec.key), chunks, vecs, args.embedder)
        print(f"{spec.key}: {len(chunks)} vectors -> {vector_file(spec.key).as_posix()}            ")
    if not args.qdrant:
        return
    index = _index(args.embedder)
    where = "Qdrant Cloud" if index.remote else "data/qdrant/library"
    try:
        for spec, chunks in todo:
            index.add_book(spec.key, chunks, log=lambda m: print(m, end="\r", flush=True))
            print(f"{spec.key}: {index.count(spec.key)} vectors in {where}            ")
    finally:
        index.close()


def cmd_check(specs, lock, args) -> None:
    from ..store.library import chunk_file, labels_from, read_chunk_file, vector_file
    from ..store.matrix import VectorMatrix

    index = _index(args.embedder) if args.qdrant else None
    embedder = _embedder(args.embedder)
    try:
        stored = index.books() if index else {}
        bad = 0
        for spec in specs.values():
            path = chunk_file(spec)
            if not path.exists():
                continue
            chunks = read_chunk_file(path)[0]
            chunks = [c.model_copy(update={"book": spec.key}) for c in chunks]
            sections = len(labels_from(chunks))
            want = lock.get(spec.key, {}).get("sections", sections if spec.legacy else None)
            problems = []
            if want != sections:
                problems.append(f"{sections} sections, lock says {want}")
            if not vector_file(spec.key).exists():
                problems.append("no vector file (run build)")
            else:
                try:
                    VectorMatrix.load(vector_file(spec.key), embedder, chunks)
                except ValueError as err:
                    problems.append(str(err))
            if index is not None and stored.get(spec.key, 0) != len(chunks):
                problems.append(f"{len(chunks)} chunks, {stored.get(spec.key, 0)} vectors in Qdrant")
            bad += bool(problems)
            print(f"{'BAD ' if problems else 'ok  '}{spec.key:<24} {sections:>4} sections  "
                  f"{len(chunks):>5} chunks  {'; '.join(problems)}")
    finally:
        if index:
            index.close()
    if bad:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m companion.library", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("resolve")
    p.add_argument("keys", nargs="*")
    p.add_argument("--pick", action="append", metavar="KEY=ID", help="set a book's ebook number")
    p = sub.add_parser("fetch")
    p.add_argument("keys", nargs="*")
    p = sub.add_parser("inspect")
    p.add_argument("key")
    p.add_argument("--all", action="store_true", help="list every section")
    p = sub.add_parser("verify")
    p.add_argument("key")
    p.add_argument("--sections", type=int, required=True, help="the count you checked against the book")
    p = sub.add_parser("build")
    p.add_argument("keys", nargs="*")
    p.add_argument("--no-upload", action="store_true", help="write chunk files only, no vectors")
    p.add_argument("--qdrant", action="store_true", help="also upload to a Qdrant collection")
    p.add_argument("--embedder", default="fast", choices=["fast", "hash"])
    p = sub.add_parser("check")
    p.add_argument("--qdrant", action="store_true", help="also compare a Qdrant collection")
    p.add_argument("--embedder", default="fast", choices=["fast", "hash"])
    args = ap.parse_args()

    specs, lock = load_manifest(), load_lock()
    {"list": cmd_list, "resolve": cmd_resolve, "fetch": cmd_fetch, "inspect": cmd_inspect,
     "verify": cmd_verify, "build": cmd_build, "check": cmd_check}[args.cmd](specs, lock, args)


if __name__ == "__main__":
    main()
