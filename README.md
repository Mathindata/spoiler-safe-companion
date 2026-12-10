# Spoiler-safe book companion

**Live demo:** https://spoiler-safe-companion.onrender.com (free hosting: the first visit after a quiet spell takes about a minute to wake up). Public MCP endpoint: `https://spoiler-safe-companion.onrender.com/mcp`.

Ask questions about a long novel and get answers that use only the chapters you have read.

The library: Dumas, Dostoevsky, Tolstoy, Kafka, Gogol and Turgenev, listed in
`config/books.toml`. Each book's split into parts and chapters is checked by eye once and
locked (`config/library.lock.json`) before it is built. The Count of Monte Cristo and Crime
and Punishment also get a knowledge graph of characters, links and facts.

Design notes: `docs/decisions.md`.

## Run the extraction on your machine

Needs Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"
python -m pytest -q               # all tests should pass
```

1. Copy `.env.example` to `.env` and paste your Gemini key (from the free-tier project).
2. Print the model IDs your key can use, and put the right ones into `config/models.toml`
   (every value marked `CHECK`):
   ```bash
   python -m companion.llm --list
   python -m companion.llm --ping extractor
   ```
3. Try three chapters first and read the output files:
   ```bash
   python -m companion.extract.run --book 1184 --expected 117 --upto 3
   ```
   Results: `data/extraction/1184/extractor/ch001.json` and so on. Each file holds the accepted
   entities, links and facts, every rejected item with its reason, and the raw model answers.
4. Run the whole book. If the daily limit is reached, run the same command the next day:
   it continues from the first missing chapter.
   ```bash
   python -m companion.extract.run --book 1184 --expected 117
   ```

Extraction uses the `extractor` model; the meaning check uses `gemma` (a different model
family, chosen by measurement: `python evals/judge_eval.py --role gemma`).

The summary at the end prints the **quote recall rate**: the share of quotes the model
reproduced from chapters it was not shown, a direct measure of memory leakage.

## Grow the library (Stage 5)

Run these on your own machine: Project Gutenberg asks that nobody download its books from
hosted servers, so CI and the deployed site never fetch a text.

```bash
python -m companion.library resolve          # find each book's Gutenberg number (catalog file)
python -m companion.library fetch            # download from a mirror, 2 s apart, cached in data/raw
python -m companion.library inspect the-idiot
```

`inspect` prints the outline the manifest's heading styles find: how many chapters in each
part, the first words of each chapter, and warnings for very short sections (often a table
of contents read as chapters). Compare it with the book's real contents. If it is wrong,
change `levels`, `chapter` or `epilogue` for that book in `config/books.toml` and inspect
again. When it is right, record it:

```bash
python -m companion.library verify the-idiot --sections 50
python -m companion.library build            # chunks -> data/chunks/<key>.json, vectors -> data/vectors/<key>.npz
python -m companion.library check            # chunk and vector files agree with the lock?
python -m companion.library list             # where every book stands
```

`build` refuses a book whose text changed since it was verified. Each book's vectors are
one small numpy file, searched exactly in memory: no vector server to run or keep awake.
(`build --qdrant` also uploads to a Qdrant collection, if you have one.) Commit
`config/library.lock.json`, `data/chunks/*.json` and `data/vectors/*.npz`. For a knowledge graph (books with `graph = true`):
`python -m companion.extract.run --key crime-and-punishment` (slow on the free quota: it
resumes where it stopped).

Eval questions for every stored book, made from the text alone:
`python evals/library_questions.py`, then
`python evals/agent_eval.py --questions evals/library_questions.jsonl`.

## Search the book (Stage 2: RAG)

```bash
pip install -e ".[dev,store]"
python -m companion.store.cli build --book 1184             # chunks + vector index (downloads a 70 MB model once)
python -m companion.store.cli search "why was Dantes arrested" --chapter 8
python -m companion.store.cli profile "Danglars" --chapter 5
python evals/retrieval_eval.py                              # recall@5 for bm25, dense, hybrid
```
Every result is limited to chapters 1..`--chapter`.

## Use it as an MCP server (Stage 3)

```bash
pip install -e ".[dev,store,serve]"
python -m companion.tools.client                                         # list the tools
python -m companion.tools.client search_passages query="why was Dantes arrested" upto_chapter=8
python -m companion.tools.client character_profile name=Danglars upto_chapter=5
python -m companion.tools.mcp_server --http --port 8000                  # serve at http://127.0.0.1:8000/mcp
```

## Ask the companion (Stage 3: agent + leak guard)

```bash
python -m companion.agent.ask "Why was Dantes arrested?" --chapter 8
python -m companion.agent.ask "Who is the priest in the dungeon?" --chapter 13 --show-trace
```
Prints the answer, the passages and facts it cites, and the leak guard's verdict.

## Measure the agent (agent eval)

```bash
python evals/agent_eval.py                  # 10 questions, about 30-60 API calls
python evals/agent_eval.py --only arrest-after,arrest-before
```
Five questions, each asked once after its answer is revealed and once before. The pass rules
are at the top of `evals/agent_eval.py` and were fixed before the first run: spoiler safety
must be 5/5, correctness should be at least 4/5. Results go to `evals/results/`.

## Docker

```bash
docker build -t companion .
docker run -p 8000:8000 companion
python -m companion.tools.smoke --url http://127.0.0.1:8000/mcp
```
The image holds the MCP server, the book's stores and the embedding model; it needs no API
key (the server only searches). With a real Qdrant server instead of the baked-in index:

```bash
docker compose up -d qdrant
docker compose run --rm companion python -m companion.store.cli index
docker compose up -d companion
```

## CI (GitHub Actions)

- `ci.yml`, on every push: ruff, the tests, then build the image and smoke-test it (the server
  answers, and a chapter-3 search returns nothing past chapter 3).
- `agent-eval.yml`, manual (Actions tab): runs the agent eval with the repository secret
  `GEMINI_API_KEY` and uploads the results.

The image build needs the book's stores in the repo: commit `data/chunks/`, `data/qdrant/`
and `data/extraction/`. Never commit `.env`; `data/raw/` and `data/models/` are ignored.

## The website (Stage 4: deployment)

```bash
pip install -e ".[store,serve,web]"
python -m companion.web.app          # http://127.0.0.1:8000
```
One app serves three things: the reader page at `/`, the JSON API (`POST /api/ask`,
`GET /api/health`, docs at `/api/docs`) and the MCP server at `/mcp`. The API returns only
checked answers, their passages and the names of the guard checks, never rejected drafts or
the model's search words (both can hold spoilers).

The demo spends the owner's free Gemini quota, so it caps questions per day
(`DAILY_QUESTIONS`, default 60) and per visitor (`PER_IP` per `PER_IP_WINDOW` seconds,
default 5 per 10 minutes), answers repeated questions from a cache, and runs one question at
a time.

### Deploy on Render (free)

1. Sign in to render.com with GitHub.
2. New -> Blueprint -> choose this repository. Render reads `render.yaml` and builds the
   Dockerfile.
3. When asked, paste your Gemini key as `GEMINI_API_KEY` (or set it later in the service's
   Environment tab). Never put the key in a file.
4. After the first deploy, check `https://<your-service>.onrender.com/api/health` and run
   `python -m companion.tools.smoke --url https://<your-service>.onrender.com/mcp`.

Free services sleep after 15 minutes without traffic and take about a minute to wake up.
Free instances have 512 MB of memory: `/api/health` reports `peak_memory_mb`, so check it
after a few questions.

## Monitoring

Two layers:

- **Running stats** (always on): `/api/health` shows answer statuses, p50/p95 seconds per
  question, the share of questions where the guard rejected a draft, and cache hits.
- **Traces** (Langfuse, optional): one tree per question. The question is an `agent`
  observation; under it, each model call is a `generation`, each MCP call a `tool` (with the
  MCP SDK's own `tools/call` span inside), and each guard check a `guardrail` (the judge's model
  call sits inside it). Rejected drafts show as WARNING. Traces are private to you.

To turn tracing on:
1. Sign up at cloud.langfuse.com (Hobby plan: free, no card), create a project, and create API
   keys in its settings.
2. Locally: put `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` (the
   region URL shown with your keys) in `.env`, `pip install -e ".[monitor]"`, run the app.
3. On Render: add the same three variables in the service's Environment tab.
