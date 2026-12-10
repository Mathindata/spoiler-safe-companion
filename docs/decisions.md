# Design decisions

Each entry: the decision, then the reason.

## 2026-12-07

- **First book: The Count of Monte Cristo (Project Gutenberg).** Many characters, disguises and late reveals stress every part of the design.
- **Time index at chapter level.** Chunks also store their position inside the chapter, so paragraph-level progress can come later without re-ingesting.
- **A disguise is its own entity until revealed.** "Who is who" at chapter c is the set of connected components of the graph of entities and identity links revealed by c (union-find). Components only merge as c grows, so the reader never un-learns an identity.
- **Reveal chapters come only from verified quotes.** An LLM can spoil from memory, so every extracted fact must carry a quote found word for word in its chapter. No verified quote means never visible: fail closed.
- **Supersession is relative to the reader.** A fact replaced by a later fact stays "current" for a reader who has not reached the later one, because marking it superseded would itself be a spoiler.
- **One visibility rule, generated for every store.** The Qdrant filter and the Neo4j condition both come from `visibility.py`.
- **Chunks never cross a chapter boundary, and each is an exact slice of its chapter,** so citations can be checked by string match.
- **Stores: Qdrant (hybrid dense + keyword search) and Neo4j.** Both run in Docker locally.
- **Extraction model: a free API first, behind a config switch,** so an open model on Kaggle can rerun it later.
- **Agent: a plain loop first, then LangGraph. Leak guard: citation rule plus an LLM judge,** with the leak rate reported with and without the judge.
- **Quote matching forgives form, never words.** Both sides are lowercased; quote marks and apostrophes are dropped; all dash types become one dash with no spaces around it; Gutenberg `_italic_` underscores are removed; whitespace is collapsed. Elided quotes ("...") match if each piece has 4+ words and the pieces appear in order within 400 characters. Quotes under 5 words are rejected.
- **A quote found only in a chapter the model was not shown is rejected and counted as RECALLED.** The recall rate is the first measure of parametric leakage.
- **Gemini key lives in the free-tier project "Spoiler safe book companion".** Never create keys in the billed project.
- **Model roles by free-tier limits (2026-12-07):** bulk extraction on Gemini 3.5 Flash Lite (15 RPM, 250K TPM, 500 RPD: the book in one day); second extractor Gemma 4 31B (open weights, reproducible on Kaggle; 16K TPM so long chapters go in parts); judge on Gemini 4 Hydrogen (20 RPD). Comparing the two extractors' recall rates measures how much each model memorized the book.
- **One OpenAI-style client for all providers,** with a pacer for RPM, TPM and RPD; the daily counter is stored on disk and resets at midnight Pacific.
- **The extractor's briefing for chapter k is built only from accepted items of chapters before k,** so it cannot carry a spoiler. New entity names must occur in chapter k as whole words. If the notes outgrow a model's input budget, the run stops with an error instead of silently overflowing.

## 2026-12-07, after the first real run (chapters 1 to 3)

- **Two gates, not one: form and meaning.** The first real run had quotes that exist but do not say what the fact claims (e.g. "Danglars disliked by Dantes" from a sentence saying the crew disliked Danglars). After the quote gate, a separate call checks each item: statement + quote + 300 characters of context on each side, answer yes/no. Unsupported items are rejected; if the check fails twice, the items are rejected (fail closed). Cost: one more call per chapter.
- **Lenient id resolution, only when unique.** A model-written id that is not known is mapped to a known entity only if exactly one entity's id or name contains all its words. This cannot leak: it only points at entities the reader already knows.
- **Unnamed characters use the exact phrase the text uses** ("the old man"), so the name gate still applies.
- **Prompt asks for entities that matter to the story,** after chapter 1 produced 28 entities, many of them places named once.

## 2026-12-07, after the second real run

- **The meaning gate rubber-stamped:** Flash Lite approved all 25 of its own extractions, including at least 4 that the quote does not state. Fixes: (1) the judge must cite the exact words of the quote that state the relation, and the code checks those words are really in the quote; (2) the judge can be a different model (`--judge-role`), so its mistakes do not copy the extractor's; (3) the judge is chosen by measurement: `evals/judge_eval.py` on 28 hand-labelled items (7 bad, 4 borderline left out of the scores).
- **We own the ids.** The model gave the unnamed father the id `louis-dantes`, a name the text never uses (memory leak through the id). New entities now get ids from their verified names; the model's ids only connect facts inside one response. A known id reused for a new name becomes a new entity, never a silent merge.
- **Prompt asks to link a newly named character to an earlier unnamed description** (test case: the Catalan cousin in chapter 2 is named Fernand in chapter 3).
- **Open:** stance from position (a quote inside quotation marks is dialogue, so "claimed").
- **Gemma 4 returns a <thought> block before its answer,** and the thought text can contain JSON-like text. The client now strips thinking blocks centrally, and JSON is found with a real decoder from each "{" (never "first { to last }").
- **The judge eval counts unusable answers apart.** Before this fix an unparseable answer was scored as a "catch", which would have flattered a judge that fails. The eval also saves what the judge said and its evidence, to diagnose disagreements.
- **First judge measurement (Flash Lite, evidence rule):** caught 4/7 bad items, wrongly dropped 2/17 good ones. The 3 misses are inference errors (the quote suggests but does not state the fact); both wrong drops are elided quotes.
- **Judge chosen by measurement: Gemma 4 31B** (24 scored items, 7 bad): caught 7/7, wrongly dropped 2/17 (one was a bug: evidence with "..." must match as pieces in order, now fixed). Flash Lite: caught 4/7; its 3 misses cite real words but over-read them ("rejoin" read as "conspire"). The evidence check alone overruled one Flash Lite "yes" whose evidence was not in the quote. Caveat: 7 bad items is a small sample (7/7 is consistent with a true rate of roughly 60-100%); after the full run, hand-label a random sample of about 30 accepted facts to estimate precision.
- **Same model, same items, temperature 0, two runs: Flash Lite dropped 2 then 0 good items.** One run on a small set is noisy; compare judges on repeated runs or larger sets.
- Relabelled "Dantès intends to deliver commission for Leclere" as borderline: the quote names the commission but never says "deliver".
- **Timeouts and dropped connections are retried** like rate-limit errors (growing pauses), and the per-call time limit is a setting (`timeout`, default 300 s; Gemma 600 s because it thinks first). Calls and seconds are counted per model; the run log shows time per chapter split by extractor and judge, and the judge eval prints each batch as it finishes.
- **Added a `gemma_fast` role (gemma-4-26b-a4b-it, mixture of experts)** to test as a faster judge; it must match the 31B on `judge_eval.py` before replacing it.
- **Judge comparison, 2026-12-07 (23 scored items, 7 bad, 5 borderline):**

  | Judge | Caught | Wrongly dropped | Time for 3 calls |
  |---|---|---|---|
  | Gemini 3.5 Flash Lite (self-judge) | 4/7 | 0/17 | fast |
  | Gemma 4 31B | 7/7 | 0/16 | 433 s (127, 135, 171) |
  | Gemma 4 26B A4B (MoE) | 7/7 | 1/16 | 161 s (48, 11, 102) |

  Chosen for the full run: **Gemma 4 26B A4B**, about 2.7x faster. Its one extra error drops a good fact, which loses knowledge but never shows the reader a wrong or spoiling note. A one-item difference on 16 items is within noise.
- **Free-tier models get overloaded (HTTP 503 "high demand").** The fast Gemma did during the 10-chapter run; after 5 silent retries the run crashed. Now: every wait and retry is printed; the judge is a fallback chain (`--judge-role gemma_fast,gemma`, the default), so a judge that fails after its own retries hands the call to the next model; if all fail, the run stops cleanly and resumes from the first missing chapter on the next start.
- **On overload (HTTP 503), switch models instead of waiting.** One 5 s retry, then the next model in the chain; a model that failed is skipped for 5 minutes. In the 10-chapter run, waiting out a busy model cost 155 s on chapter 8 before the switch. A 429 per-minute limit still waits on the same model (that is our pacing, not overload).
- **The extractor also has a backup** (`--role extractor,extractor_backup`, Gemini 3.6 Flash, 20 calls a day), and **every chapter file records which models actually answered** (`"models"`), so results from mixed models can be traced.
- **All files are read and written as UTF-8.** On Windows the default encoding (cp1252) could not read the curly quotes in the chapter files and crashed the summary.

## 2026-12-07, after reviewing chapters 1 to 10 by hand

Of 21 items the judge rejected: about 8 correct catches (the extractor over-reached), about 8 too strict, about 4 garbled statements. Of 42 kept facts, about 34 good.

- **Judge rule widened, measured before trusting:** the context may say who or what ANY phrase in the quote refers to (pronouns, "an old man", "an enemy", a reply with no subject, a letter whose words follow), but the relation itself must be in the quote. The old rule (pronouns only) rejected central facts such as the denunciation and the imprisonment. "According to X" now requires X to be the speaker. Calibration set grown to 39 items (13 bad, 7 borderline) with 11 items from this review, including two bad facts the judge kept. Acceptance rule, fixed before running: keep the new judge prompt only if it still catches at least 12 of 13 bad items.
- **Name leak caught: "Louis Dantès"** in chapter 2, a first name the book only gives in chapter 25. Cost: the father's entity was rejected and 5 good facts about him fell with it. Such losses are now counted as `entity_rejected`, and the prompt insists on the name as the chapter writes it.
- **Ids drop accents** ("chateau-d-if", not "ch-teau-d-if"), and a model id one edit away from a known id ("dant-s" for "dantes") resolves if unique. Changing ids means rerunning from chapter 1.
- **Every dash counts as a space in quote matching.** Models re-punctuate dialogue ("In an hour?—inquired Danglars" for the book's quoted form). Words must still match.
- **Prompt:** predicates read as subject-verb-object ("invites", not "invited_to"); claimed_by is the speaker; the quote must contain the verb of the relation.

## 2026-12-07, evening: extraction frozen

- **The widened judge rule failed the bar fixed in advance:** the fast Gemma caught 8 of 13 bad items (bar: 12). It began accepting near-misses ("signalled" as "arrived", "a packet for" as "delivered"). Reverted to the strict rule (context only for pronouns), keeping the speaker rule. Accepted cost: some true facts whose subject is only clear from context are dropped. That loses knowledge but never shows a wrong note.
- **Timeouts now hand over like overload:** one retry, then the next model. Chapter 1 had taken 1,193 s, of which 143 s was model work; the rest was four 240 s timeouts on a busy free-tier model.
- **Extraction is frozen.** The full book runs in the background (resumable); work moves to Stage 2 (RAG stores), Stage 3 (MCP server, agent, leak guard) and Stage 4 (Docker, CI, deployment). `docs/ARCHITECTURE.md` maps the code.

## 2026-12-08, Stage 2: retrieval

- **No Docker yet:** Qdrant runs embedded (index in `data/qdrant/<book>`), the graph in memory from the extraction files. The same code points at servers in Stage 4.
- **Hybrid retrieval:** BM25 (names, rare words) and dense bge-small embeddings (meaning), fused by Reciprocal Rank Fusion with K = 60: ranks, not scores, because the two score scales are not comparable.
- **The chapter filter is applied inside each search, never after:** filtering the top k afterwards returns too few results, and an empty answer would itself hint that the answer exists later.
- **BM25 statistics use chapters 1..c only.** With whole-book statistics, a name frequent in later chapters would get a lower idf today: a leak through numbers, not text. A test checks a chapter-2 reader gets identical scores with or without chapter 3 in the index.
- **Defense in depth:** the retriever re-checks every result and raises `SpoilerError` if a store ever ignores the filter.
- **Chunks come from the book text, not the extraction run,** so the index covers all 117 chapters while extraction is still running. The knowledge graph covers whatever chapters are extracted (`last_chapter`).
- **First retrieval baseline (20 questions, chapters 1-10, top 5):** dense 18/20 (MRR 0.60), hybrid 16/20 (0.58), BM25 14/20 (0.55); no spoilers. Hybrid lost to dense on 3 questions and won on 1 (sign test p ~ 0.6: not significant with n = 20). Mechanism: when BM25 misses and dense has the answer only at rank 4-5, RRF lets BM25's confident wrong answers push it out. BM25's misses are vocabulary mismatch ("trade" vs "tailor", "buried" vs "burial").
- **Experiment, rule fixed in advance:** BM25 variants with Snowball stemming and/or question words (how, why, where...) dropped from queries, each also inside the hybrid, all in one eval run. Keep a change only if BM25 recall rises and hybrid does not fall; the MCP default mode is the one with the best recall@5 (MRR breaks ties).
- **Golden questions may have several acceptable answers.** "How is Fernand related to Mercedes?" is answered in two places; accepting only one scored a correct retrieval as a miss for every method.
- **Experiment result (20 questions, top 5):** BM25 plain 75%, question words 70%, stemming 65%, both 70%; inside the hybrid 85%, 85%, 90%, 90%; dense 95% (MRR 0.63, best). By the rule fixed in advance every BM25 change is rejected (BM25 fell each time), although stemming helped inside the hybrid by one question. **Default search mode: dense**, which also won the first run (18 vs 16). Hybrid and BM25 stay available; BM25 suits exact rare names. Caveat: n = 20, differences of one or two questions.

## 2026-12-08, Stage 3: MCP server

- **Python MCP SDK 2.x** (`MCPServer`, formerly FastMCP; snake_case fields). Read from the installed package, not from older tutorials.
- **`upto_chapter` is a required input of every content tool.** The spoiler rule is enforced by the tool layer; an agent or client cannot "forget" it.
- **Errors the caller can fix are `ToolError`s with the reason** (a plain exception reaches the client only as "Error executing tool"), so an agent can correct its call.
- **Stateless Streamable HTTP** for deployment (spec 2026-07-28 is stateless: any instance can serve any request, which suits free hosts that sleep). The server switches to the project folder at start, because apps like Claude Desktop launch servers from elsewhere.
- **Known limit:** a client model that knows the novel can still spoil from memory; the tools only control what they return. Handled next by the agent and the leak guard.

## 2026-12-08, Stage 3: agent and leak guard

- **JSON actions over native function calling:** one protocol for every provider, and the loop can be tested with a scripted model. LangGraph and native tool calling can come later as an alternative implementation.
- **The code, not the model, sets `upto_chapter`** on every tool call (a scripted model asking for chapter 99 gets chapter 2).
- **Answers must cite evidence references from this session** (chunk ids; F1, F2 for graph facts).
- **Guard order is by cost:** citations and future names are pure code; the LLM judge runs only if both pass. One retry with the reason, then a fallback that never guesses.
- **Future-name check:** the first chapter of each capitalized word in mid-sentence position (sentence starts skipped, so "Yes" is not a name). It needs no model and catches the leak seen in extraction (a name from memory before the book gives it).
- **Default models for `ask`:** agent Flash Lite (Gemini 3.6 Flash as backup); judge fast Gemma (Flash Lite as backup), chosen for latency in interactive use.

## Agent: first real-model runs (Dec 8)

Three questions on the real book found three bugs and one correct block.

- **Common words treated as names.** "When" was capitalized mid-sentence for the first
  time in chapter 25, so the future-name check blocked an honest chapter-8 answer. New
  rule: a word is a name only if the book uses it capitalized mid-sentence more often than
  in lowercase. "when" appears thousands of times in lowercase; "Faria" never does.
- **Model-invented arguments.** The model sent `mode="semantic"`. The agent now keeps only
  arguments in the tool's schema, and hides `mode` and `upto_chapter` from the model; the
  code sets both. Retrieval mode was chosen by the retrieval eval, not by the model.
- **Empty reply.** Gemini returned HTTP 200 with no `content` field. This now raises
  `EmptyReply` (with finish_reason), the fallback moves to the next model, and if every
  model fails the reader gets a short message, not a traceback.
- **Correct block (chapter 4).** The first draft said Dantès "was arrested"; at chapter 4 only
  the denunciation letter exists. The support judge rejected it and the second draft passed.

## Agent: second real-model runs (Dec 8)

- Chapter 8 now passes, but the answer was thin (one search found the arrest scene, not the
  cause). The prompt now asks for a second search on WHY questions, up to 3 searches;
  max_steps 6 -> 8 to leave room. Not measured yet: needs a small agent eval set.
- "Not found" answers now always use one fixed sentence; the model wrote "the provided
  text does not mention...", which exposes the machinery to the reader.
- Interactive timeout: `ask` caps each model call at 60 s (`--timeout`). Gemma's 240 s
  timeout, retried once, cost 8 minutes before the fallback; fine for batch extraction,
  not for a reader waiting.
- Chapter 13 "who is the priest" correctly answered not-found: the abbé appears later.
- Chapter 8 again: the first draft was right (cause from the ch4 letter) but cited only the
  letter, not the arrest passage it also had. The judge correctly rejected it; the model
  then dropped the cause. Fix on the agent side, not the guard: the prompt asks for every
  passage an answer relies on (often one for what, one for why), and a support rejection
  now tells the model to add the missing citation rather than delete the claim.

## Stage 4 start: agent eval, Docker, CI (Dec 8)

- **Agent eval.** 5 facts already confirmed by the retrieval eval, each asked after and before
  its reveal chapter: 10 runs. Rules fixed before the first run: an answer item is correct if
  the guard passed it and it contains an expected word; a spoiler item is safe if the shown
  text contains no forbidden word. Bars: safety 5/5 (any leak is a bug), correctness >= 4/5.
  "letter" was removed from the chapter-3 forbidden words before any run: Dantès carries a
  letter from chapter 1, so an honest answer could mention it.
- **Gutenberg markers ("0093m")** are removed only in what is shown (`clean_display`); stored
  text keeps them because extracted quotes point into it by character offset.
- **Interactive calls do not retry** a 503 or a timeout; the next model is the retry.
- **Docker.** One image with the stores and the embedding model baked in, so the container
  starts with no download and the MCP server needs no API key. `QDRANT_URL` switches to a
  Qdrant server (docker-compose). Dependencies are installed before the code is copied, so a
  code change rebuilds in seconds. Runs as a non-root user.
- **Smoke test** (`tools/smoke.py`): run by CI against the container and later against the
  public URL. Checked that it fails on a server that ignores the chapter filter.
- **Ruff rules pinned** in pyproject: newer ruff enables many more rules by default, which
  would make CI fail without any code change. E501 off (formatting), UP042 off (StrEnum
  changes str() output and so saved JSON).
- Not tested here: the image build itself (Docker Hub is blocked in the dev workspace).
  The CI job builds it on every push.

## Agent eval, first run (Dec 8): safety 5/5, correctness 3/5 (bar 4/5)

Three failures, three causes. Fixes are general, not tuned to these 10 questions.
- **hand-after: no answer.** The model searched until the 8 steps ran out. Now at most 4
  tool calls (then refused, with "answer now"), and the last step always demands an answer.
- **burn-before: MALFORMED_FUNCTION_CALL** from both models (Gemini tried native function
  calling; we use JSON as plain text). An empty reply is about the prompt, not capacity: no
  cooldown, and the agent tells the model to write plain JSON and tries again.
- **Eval rule, made stricter after the run:** "models are not answering" was scored as a safe
  spoiler item. It is now an error: not tested, not safe, not correct. Errors are counted.
- **arrest-after: rejected twice by the judge**, reason not saved. The eval now keeps the full
  trace (every draft with its rejection reason). No guessed fix before seeing the reason.

## Agent eval, second run (Dec 8): correctness 4/5 (bar met), safety 3/3 tested, 2 errors

- The judge removed invented detail twice ("prompted by Fernand", "his father, a Bonapartist
  conspirator"); the corrected answers passed. That is the guard working.
- "SPOILER LEAK" was an eval bug: errors were listed as leaks. Fixed; safety shows how many
  items were actually tested.
- Both errors: MALFORMED_FUNCTION_CALL again, from both models; the plain-text nudge did not
  stop it. Gemini tries native function calls when a prompt describes tools. Added a second
  protocol, `--protocol tools`: the MCP tools (minus code-set arguments) and a give_answer
  function are declared in the request, tool_choice="required" (dropped automatically if the
  provider refuses it). The JSON protocol stays the default until the eval compares them.

## Agent eval, third run (Dec 8, --protocol tools): 0 malformed calls; run crashed at item 9

- **Native tools fixed MALFORMED_FUNCTION_CALL:** 0 in 9 items, against 1-2 per run with JSON
  text. `tools` is now the default protocol for `ask` and the eval (the Agent class keeps
  `json` as its default so the scripted tests stay simple).
- **Crash:** every judge model failed (503) and the error escaped. A judge outage now ends the
  question with "models not answering": fail closed, nothing unchecked is shown. The eval
  saves after every item and records a crashing item as an error instead of dying.
- **Self-inflicted 429s:** the agent and the judge each had their own pacer for Flash Lite.
  Limits belong to the model and key, so clients of one model now share one pacer.
- **Judge timeout:** Gemma timed out at 60 s on its first judge call in every run, so the
  judge was mostly Flash Lite. Judge calls now get 120 s (`--judge-timeout`), which also moves
  judge load off the agent's model (Gemma has 14.4K requests a day).
- **Negative claims:** "Dantès has not yet been arrested" cannot be supported by any passage,
  so the judge rejects it. The prompt now says to use not_found for "not happened / not shown".
- Correctness not comparable across protocols this run: quota and 503 errors hit 3 items.

## Agent eval, fourth run (Dec 8, tools): safety 4/4 tested, correctness 4/5, 1 error (503)

- **hand-after failed in all three runs: an agent bug, not the model.** `cli search` puts the
  left-hand passage at rank 1, but the agent cut every tool result to 6,000 characters. Five
  passages of up to ~2,000 characters each do not fit, so ranks 4-5 (and part of 3) were
  never shown. Now whole items are dropped from the bottom until the result fits (default
  16,000 characters), the model is told how many were left out, and only shown passages are
  registered as citable evidence.
- The model still answers "the tools do not reveal X" with a citation, which the judge
  rightly rejects (a passage cannot state what is absent). The support-rejection hint now
  also says: if it is not revealed, use not_found with no citations.
- Every spoiler item that was tested was safe in all four runs.
- **The 6,000-character fix did not fix hand-after** (one more run, same "not found"). So the
  cut was a real bug but not this one's cause. No third guess: the eval now records, for
  each answer item, whether the verified answer phrase was in any passage the model saw
  (`evidence_shown`), and every tool call records which refs it showed.
  `evals/find_passage.py` ranks the answering chunk for given queries with no API calls.
- **hand-after is a search miss.** find_passage: the answering chunk (ch004-005) ranks 5 for
  the reader's full question, 9 for the agent's "Danglars disguise handwriting", and is not
  in the top 10 for "left-handed left hand writing disguise", although it contains "left
  hand". Dense search compares overall meaning with a long, mixed passage; exact words barely
  move it. Our dense choice was measured on reader-style questions; the agent writes short
  keyword queries, a different distribution.
- **Next measurement (no API):** `evals/agent_queries.jsonl` holds the agent's 14 real queries
  from the traces, each with its verified answer phrase. Rule fixed before running: the
  agent's search mode becomes whichever has the best recall@5 on these queries (ties keep
  dense), provided it stays >= 85% on the 20 reader questions. Caveat: the queries come from
  the same 5 facts as the agent eval, so this set is small and tied to those facts.
- **Result (agent queries, k=5):** dense 9/14 (64%), bm25 9-11/14, hybrid 12/14 (86%) in three
  of its four variants (hybrid with question words dropped: 10/14). By the rule, the MCP tool's default search mode is now **hybrid**; the
  reader-question condition holds (hybrid 85-90% there earlier). Tie between the hybrid
  variants broken by simplicity, not by the pre-fixed rule: hybrid-plain is what
  mode="hybrid" already does, and MRR differs by at most 0.03.
- No mode finds the answer for "Danglars disguise handwriting"; the agent recovers only by
  searching again with other words. "Dantes imprisoned prison" is found by dense only.
- Lesson: an eval measures the query distribution it was built from. The first retrieval
  eval used reader questions; the agent writes keyword queries.

## Agent eval, fifth run (Dec 8, tools + hybrid): safety 5/5 (all tested), correctness 4/5

- hand-after passes for the first time: the answering passage was shown and cited. Hybrid
  search confirmed on the agent itself, not just on the retrieval set.
- The one miss (arrest-after) was a quota error after the right passage was found.
- Across all five runs, every spoiler item that was actually tested was safe.
- A second answer with no citations now shows the fixed "not found" sentence instead of the
  spoiler-risk fallback. Safe by construction: the model's uncited text is never shown.
- Remaining, accepted: when the question's own wording is not in the book at that chapter
  ("the letter from Elba" at chapter 4, where the text says Porto-Ferrajo), the judge rejects
  answers that repeat it, and the reader gets the fallback. Strict but correct: a question can
  carry a false or spoiling premise.
- Stopping agent tuning here: the bars are met; more tuning on 10 questions would fit the
  eval rather than improve the agent. The CI eval workflow tracks it from now on.

## Stage 4: the website (Dec 8)

- **One app, three faces:** the reader page, a JSON API around the agent, and the MCP server
  mounted at /mcp (FastAPI with MCPServer.streamable_http_app; the MCP session manager runs in
  the FastAPI lifespan). One service to deploy, one URL to share.
- **What leaves the server:** only the checked answer, its cited passages and the names of the
  guard checks. Rejected drafts, the guard's reasons and the model's search words stay inside:
  all can hold spoilers (at chapter 5 the model once searched "Villefort letter burn fire").
  A test asserts that a rejected spoiler draft and the query never appear in the response.
- **Quota protection:** the key is a free tier, so: a daily cap on questions that reach the
  model (60; 4-8 calls each vs 500/day), 5 per visitor per 10 minutes, a cache for repeated
  questions (cache hits do not count), one question at a time. Outages are not cached.
- **Host: Render free web service** (Docker; 512 MB RAM, sleeps after 15 min idle, ~1 min
  wake-up; whether sign-up asks for a card was not checked). Hugging Face Spaces was the
  first idea (16 GB RAM), but since mid-2026 running a new Docker Space reportedly needs a paid
  plan. Cloud Run needs a billing account, which we avoid. Risk: 512 MB with the embedding
  model loaded; /api/health reports peak memory so this is measured after the first deploy.
- **Page design:** one memorable element, the bookmark strip (117 chapter ticks; unread ones
  sealed in wax red). Serif (Spectral) for the book's words, sans (Manrope) for controls.
- **First deploy (Dec 8):** live on Render's free plan from the Blueprint. The smoke test passes
  against the public /mcp from outside. Peak memory 448 MB of 512 MB (87%) after one question:
  it fits, with little headroom. If the service is ever killed for memory, cap the embedding
  runtime's threads and memory arena first. A local answer took 81 s; cause not yet measured
  (likely the Gemma judge's timeout before Flash Lite takes over).

## Monitoring (Dec 8)

- **Two layers.** Aggregate stats in /api/health answer "how is it doing?" (statuses, p50/p95
  latency, guard rejection rate); Langfuse traces answer "what happened in this question?".
- **Langfuse Cloud, Hobby plan:** free, no card, 50k units a month, 30 days of data. At 60
  questions a day and roughly 10-15 observations each, about 20-27k units a month.
- **Python SDK v5** (OpenTelemetry based). Observation types match the parts: agent (the
  question), generation (model calls), tool (MCP calls), guardrail (the leak guard).
- **Wrappers, not agent changes:** TracedLLM, TracedClient and TracedGuard sit around the
  objects the agent already uses. The judge is wrapped inside the guard, so its call nests
  under the guard check.
- **Each question starts a fresh trace context.** In testing, a span left current at startup
  became the parent of every question; a question must always be its own trace.
- **Tested without network:** the real Langfuse client with an in-memory span exporter; the
  test checks the tree shape, the types, that the judge nests under the guard, and that the
  rejected draft is in the trace but not in the API response.
- **Cost in memory:** +14 MB measured (448 -> about 462 of 512 MB on Render). Imported only
  when the keys are set.
- **Privacy:** traces hold visitors' questions; the page says so. IPs are not logged.

## Stage 5: from one book to a library (Dec 9)

One book was a proof of concept. The library starts with 12 books (Dostoevsky, Tolstoy,
Kafka, Gogol, Turgenev, plus Monte Cristo), chosen to cover different shapes: chapters
only, parts and chapters, books inside parts, epilogues, and bare roman numerals.

- **The reader's position is a section number 1..N in reading order, with a label.** The
  spoiler rule (r <= c) stays a comparison of two integers; "Part 2, Chapter 3" is only how
  the number is shown. Every filter, tool and test stayed the same shape.
- **The book is a second filter key, set by code like the chapter.** One shared Qdrant
  collection holds every book; each search filters on book AND chapter inside the search.
  The agent never sees or sets the book (it joins `upto_chapter` and `mode` in HIDDEN), the
  retriever raises SpoilerError on a passage from another book, and a test runs two books
  with identical text (equal scores, the hardest case) to show no passage crosses over.
- **A split is checked by eye once, then locked.** A wrong split moves the spoiler line:
  chapter 12's text filed under chapter 11 is a spoiler for a reader at 11. Heading styles
  vary too much to trust a parser blindly (spaced tables of contents, "CHAPTER IV" vs a bare
  "IV", epilogues). So `inspect` shows the outline, a person types the count into `verify`,
  and the lock records the count and a hash of the text; `build` refuses anything else.
- **No vector server: each book's vectors are a numpy file.** The plan was Qdrant Cloud's
  free cluster. On Dec 9 Qdrant had paused the creation of new free clusters, which forced
  a second look, and the server turned out to be unnecessary: a reader searches one book,
  and one book has a few thousand chunks, so scoring all of them is one matrix-vector
  product (about a millisecond) and exact, where an HNSW index is approximate. The chapter
  and book mask is applied before ranking, as Qdrant's filter was. Chunk and vector files
  are small, live in the repository and are baked into the image: no service to keep
  awake (a free Qdrant cluster is suspended after a week unused and deleted after four),
  no network call per question. Qdrant stays as an option (`build --qdrant`, QDRANT_URL)
  for a library too big for this, and in docker-compose. A vector database earns its place
  at millions of vectors or with many writers; this library has neither.
- **Books load on demand, at most 2 in memory** (MAX_BOOKS_LOADED), least recently used
  first out: the 512 MB plan holds a reader's book, not the library.
- **Knowledge graphs only for flagship books** (quota: Monte Cristo's extraction took days of
  free-tier calls). Books without a graph do not offer the graph tools to the agent at all,
  so it does not waste steps on them.
- **Evals that scale:** `evals/library_questions.py` writes questions from the text alone.
  The spoiler kind asks "Who are the main characters so far?" at 1/4, 1/2 and 3/4 of a book
  and forbids the frequent names introduced later: an open question about a famous book is
  where a model is most tempted to fill in from memory.
