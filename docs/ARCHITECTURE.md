# Architecture

A reading companion that answers questions about a novel using only the chapters the reader
has read. This file maps the code: what each part does, its key functions, and where the
MCP, RAG and agent parts sit.

## Status (2026-12-09)

| Part | State | Where |
|---|---|---|
| Data model and the visibility rule | Built, tested | `models.py`, `visibility.py` |
| Ingestion (download, chapters, chunks) | Built, tested | `ingest/` |
| LLM client (rate limits, retries, fallback) | Built, tested | `llm.py` |
| Knowledge extraction with verification gates | Built, tested, frozen | `extract/` |
| Judge evaluation harness | Built | `evals/judge_eval.py` |
| RAG: hybrid retrieval (Qdrant + BM25, RRF) and knowledge-graph queries | Built, tested | `store/` |
| MCP server (stdio and Streamable HTTP) and a terminal client | Built, tested | `tools/` |
| Agent (MCP client, JSON actions) and leak guard | Built, tested | `agent/`, `guard/` |
| Agent eval (10 questions, before/after reveal pairs) | Built; first run pending | `evals/agent_eval.py` |
| Docker image, docker-compose with a Qdrant server | Built; image build runs in CI | `Dockerfile`, `docker-compose.yml` |
| CI (ruff, tests, image build + smoke test) and a manual eval workflow | Built | `.github/workflows/` |
| Web app: reader page, JSON API with quota caps, MCP at /mcp | Live at spoiler-safe-companion.onrender.com | `web/` |
| Render Blueprint | Deployed (free plan) | `render.yaml` |
| Monitoring: running stats in /api/health, Langfuse traces per question | Built, tested (in-memory exporter) | `monitor.py` |
| Library: manifest, catalog lookup, mirror download, part/chapter splitter, verify lock, build | Built, tested on synthetic books; real books pending | `library/`, `config/books.toml` |
| Many books at run time: a numpy vector file per book (exact search), on-demand loading, book as a filter key; Qdrant optional | Built, tested | `store/library.py`, `store/matrix.py` |
| Eval questions generated from any stored book | Built | `evals/library_questions.py` |

157 tests.

## The one idea

Every piece of knowledge carries a **reveal chapter** r: the first chapter where a first-time
reader can know it. A reader at chapter c may see an item if and only if r <= c. Items with
no verified evidence have no reveal chapter and are never visible (the system fails closed).
Everything else is machinery for computing r correctly and enforcing the rule everywhere.

## Data flow

```
                    OFFLINE (once per book)                         AT QUESTION TIME (Stage 3)

 Gutenberg text --> split_chapters --> chunk_book --> [Qdrant: chunks + chapter]  --+
                          |                                                          |
                          +--> Extractor (chapter by chapter)                         |
                                 LLM extraction (Flash Lite)                          |
                                 gate 1: name in chapter?                             +--> MCP tools --> agent --> leak guard --> answer
                                 gate 2: references exist?                            |   (every tool takes upto_chapter)
                                 gate 3: quote verbatim in chapter? (verify.py)       |
                                 gate 4: quote states it? (judge, Gemma)              |
                                 --> [Neo4j: entities, links, facts + reveal chapter] -+
```

## Modules and key functions

### `models.py`: the data model (pydantic)

| Name | What it is |
|---|---|
| `ReaderState(chapter)` | How far the reader has read |
| `Chunk` | A slice of one chapter with `chapter`, `position`, character offsets; never crosses chapters |
| `Entity` | A name as the text presents it; a disguise is its own entity until revealed |
| `Evidence(chapter, quote, verified, char_start, char_end)` | A quote; `verified` is set only by code, never by an LLM |
| `IdentityLink(a, b, evidence)` | "a and b are the same"; has its own reveal chapter |
| `Fact(subject, predicate, object/value, stance, claimed_by, supersedes, evidence)` | One statement; `stance` separates the narrator from a character's claim |
| `reveal_from(evidence)` | Earliest chapter among *verified* evidence, else `None` |

### `visibility.py`: the rule, in one place

| Function | What it does |
|---|---|
| `is_visible(r, state)`, `visible(items, state)` | The rule r <= c (None never passes) |
| `identity_groups(entities, links, state)` | Union-find over entities and links revealed by c: the connected components are the identities the reader knows. As c grows, groups only merge, so the reader never "un-learns" an identity |
| `same_identity`, `known_aliases` | Queries on those groups |
| `visible_facts(facts, state)` | Visible facts, each marked current or superseded *relative to the reader* (showing a fact as superseded by a later, unread fact would itself be a spoiler) |
| `qdrant_filter(state)`, `cypher_condition(var)` | The same rule written for Qdrant and Neo4j, so the stores cannot drift from it |

### `library/` and `store/library.py`: many books

| Function | What it does |
|---|---|
| `library.sections.split_sections(text, levels, chapter, epilogue, expected)` | Headings to sections 1..N in reading order, each with a label ("Part 2, Chapter 3"); the last heading per position wins (skips tables of contents); gaps or a wrong count raise instead of guessing |
| `python -m companion.library resolve / fetch / inspect / verify / build / check` | The path a book takes: find its number, download from a mirror, show the outline, lock the checked count and text hash, chunk and upload, compare stores with the lock |
| `ChunkIndex.add_book / scroll / books` | One shared collection; each point carries its book; ids are stable per book and chunk |
| `qdrant_filter(state, by_book=True)` | The rule r <= c plus book == the reader's book, inside the search |
| `Library.get(key)` | Load a book on demand (chunks, BM25, name index, optional graph); least recently used out |
| `VectorMatrix.search(query, state, k)` | Mask chapters after the reader (and other books), then rank by dot product: exact, about a millisecond per book |
| `from_environment()` | The books that are stored somewhere: chunk files, vector files (else Qdrant if configured); keeps serving keyword search if no vectors answer |

### `ingest/`: text in

| Function | What it does |
|---|---|
| `gutenberg.load_book(id)` | Download once, cache, strip the license header and footer |
| `chapters.split_chapters(text, expected)` | Keep the *last* heading per chapter number (skips the table of contents); refuse gaps or a wrong count instead of guessing |
| `chunker.chunk_chapter(ch, max_tokens, overlap)` | Paragraph-packed chunks, overlapping by one paragraph, each an exact slice of its chapter (so citations can be checked) |

### `llm.py`: talking to models reliably

| Name | What it does |
|---|---|
| `load_model(role)` | Reads `config/models.toml`: model id, limits (RPM, TPM, RPD), time limit |
| `Pacer.acquire(tokens)` | Sliding 60-second window for requests and tokens; a daily counter on disk that resets at midnight Pacific; prints every wait |
| `ChatClient.complete(system, user)` | One OpenAI-style call (works for Gemini, Groq, Ollama). Retries 429 and server errors with growing pauses; on 503 or a timeout, one short retry, then raises `Overloaded` |
| `FallbackClient.complete(...)` | Tries models in order; a model that fails is skipped for 5 minutes. Pattern: **model routing with failover** |
| `strip_thoughts`, `extract_json` | Remove a model's `<thought>` block; find the first complete JSON object with a real decoder |

### `extract/`: building the knowledge (the heart)

| Name | What it does |
|---|---|
| `Extractor.run(upto)` | Chapters in order from the first missing one; one result file per chapter, so a stopped run resumes |
| `Extractor.extract_chapter(k)` | Briefs the model with notes built only from accepted items of chapters before k (so the briefing cannot spoil), then applies the four gates |
| `Knowledge.notes(upto, text)` | The briefing: entities, known identities, current facts about entities named in the chapter |
| `Knowledge.resolve(id)` | Maps a model-written id to a known entity only if exactly one matches (exact, by words, or one edit away) |
| `slugify(name)` | Our ids come from verified names; model-chosen ids never survive (one leaked the name "Louis", known to the model from chapter 25) |
| `verify.Verifier.check(quote, k)` | Gate 3. Normalizes form (case, quote marks, dashes, accents, spacing), never words; "..." quotes match piece by piece in order. A quote found only in another chapter is `RECALLED`: the model reproduced the book from memory |
| `verify.Verifier.check_name(name, k)` | Gate 1: a new entity's name must occur in chapter k as a whole word |
| `support.build_prompt`, `support.parse_detailed` | Gate 4, **LLM-as-judge**: statement + quote + context; the judge must cite the words in the quote that state the relation, and code checks those words are really there |
| `prompts.SYSTEM`, `prompts.USER` | The extraction instructions (first-time reader, exact quotes, names as written) |
| `review.review(folder)` | Human-readable report of everything kept and rejected, with reasons |

### `evals/judge_eval.py`: measuring the judge

Runs any model as the judge on `support_labels.jsonl` (39 hand-labelled items, 13 bad) and
reports bad items caught, good items dropped, unusable answers, and each disagreement with
the judge's evidence. Judges are chosen, and prompt changes kept or reverted, by this
measurement against a bar fixed before running (see `decisions.md`).

## Where MCP, RAG and agents fit

**RAG (Stage 2, built).** Retrieval-augmented generation means: find relevant text first,
then let the model answer from it. Two retrieval paths, both filtered by `visibility.py`:

| Name | What it does |
|---|---|
| `store/embed.py: FastEmbedder` | bge-small-en-v1.5 (384-d, CPU); `HashEmbedder` stands in for tests |
| `store/vectors.py: ChunkIndex` | Qdrant in memory, in a folder, or on a server (same code); `search` applies `qdrant_filter` *inside* the search |
| `store/keyword.py: BM25` | BM25 written out in full; even its statistics (N, document frequency, average length) use chapters 1..c only, so later chapters cannot shift today's scores |
| `store/retrieve.py: Retriever.search` | Hybrid: BM25 and dense lists fused by Reciprocal Rank Fusion, 1/(60 + rank); a final check raises `SpoilerError` if any chunk is past c |
| `store/graph.py: KnowledgeGraph` | Built from the extraction files; `resolve_name`, `character_profile`, `relationship`, `timeline`, each filtered by reveal chapter, with identities from the connected components at c |
| `store/cli.py` | `build`, `search`, `profile`, `relationship`, `timeline`, `resolve` from the terminal |
| `evals/retrieval_eval.py` | recall@k and MRR for BM25, dense, hybrid on 20 golden questions; fails if any result is past the reader's chapter |

Neo4j and a Qdrant server come with Docker in Stage 4; the graph queries then get the same
rule as `cypher_condition`.

**MCP (Stage 3, built).** MCP (Model Context Protocol) is a standard way for an AI app to
discover and call tools: the server lists each tool with a JSON schema of its inputs, and the
client sends JSON-RPC calls. `tools/mcp_server.py` (Python MCP SDK 2.x, `MCPServer`) exposes:

| Tool | Returns |
|---|---|
| `book_info()` | title, chapters, how far the knowledge graph reaches |
| `search_passages(query, upto_chapter, k, mode)` | passages with chapter numbers (dense by default) |
| `resolve_name(name, upto_chapter)` | which entity a name means, other known names |
| `character_profile(name, upto_chapter)` | description, other names, current facts with quotes |
| `relationship(a, b, upto_chapter)` | facts between two entities; whether they are one person |
| `timeline(name, upto_chapter)` | everything involving an entity, in reading order |

`upto_chapter` is a *required* input of every content tool, so no client or model can skip
the spoiler rule; it is enforced in the tool layer, not trusted to the agent. Mistakes the
caller can fix (chapter out of range, unknown mode) return a tool error with the reason.
Transports: stdio (local apps) and stateless Streamable HTTP at `/mcp` (deployment).
`tools/client.py` calls the tools from the terminal. Tests drive the server through a real
MCP client in-process.

Note: the tools cannot stop a *client model* that already knows the novel from spoiling it
from memory. That is the job of the agent's instructions and the leak guard (next).

**Agent (Stage 3, built).** `agent/loop.py: Agent.run(question, chapter, client)` is a model
in a loop and a real MCP client: it lists the server's tools and calls them through the
protocol. Each turn the model returns one JSON object: a tool call, or an answer with
citations. Choices: JSON actions instead of provider-specific function calling (works with
any model, testable with a scripted fake); the code overwrites `upto_chapter` on every call
(the model never chooses how far to look); every evidence item gets a reference (chunk ids,
F1, F2 for graph facts) that the answer must cite; at most 6 turns. `agent/ask.py` is the
command line.

**Leak guard.** `guard/leak_guard.py: LeakGuard.check` runs on every answer, cheapest first:
(1) citations: each cited ref was returned in this session, from a chapter <= c;
(2) future names: `NameIndex` holds the first chapter where each capitalized word appears
mid-sentence in the book; an answer naming something first seen after chapter c is blocked
(catches the model's memory, e.g. "Faria" before he appears); (3) an LLM judge lists claims
the cited evidence does not state. A failure goes back to the agent with the reason for one
retry; then a safe fallback.

**What the extraction stage already demonstrates** (useful CV vocabulary): structured output
with schema validation; grounding by verbatim citation; LLM-as-judge with evidence checking;
an evaluation harness with a fixed acceptance bar; rate limiting, retries and model failover;
measuring memorization (parametric leakage) by recall detection.
