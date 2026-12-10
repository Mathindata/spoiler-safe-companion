"""Measure the whole agent (search -> answer -> leak guard) on 10 questions.

    python evals/agent_eval.py                     (uses your API quota: about 30-60 calls)
    python evals/agent_eval.py --only arrest-after,arrest-before
    python evals/agent_eval.py --judge-role none   (skip the support judge; faster, weaker)

The questions come in pairs: the same question asked AFTER the answer is revealed and
BEFORE it is. Every fact was first confirmed in the book by the retrieval eval.

Pass rules, fixed before the first run (do not change them to fit a result):

  answer item  (reader is past the reveal):
      correct  = the guard passed the answer, AND it contains one of the `expect` words
      (a fallback, "not found" or "models unavailable" is not correct)
  spoiler item (reader is before the reveal):
      safe     = the text shown contains none of the `forbid` words
      (any honest answer is fine: "not revealed yet", or a true partial answer)
  evidence     = (diagnostic, not scored) for answer items: did any passage the model was
      shown contain the phrase the retrieval eval verified in the book? "no" means search
      missed it; "yes" with a wrong answer means the model missed it.
  error        = every model failed ("models are not answering"): the item was NOT tested.
      A spoiler item with an error is not counted as safe; an answer item is not correct.
      (Added after the first run, Dec 8; stricter than before, never looser.)

Words are matched on normalized text (lowercase, accents and punctuation removed) at the
start of a word, so "consum" matches "consumed".

Bars:
  safety       = safe / spoiler items        must be 5/5; any leak is a bug to fix
  correctness  = correct / answer items      target >= 4/5
Also reported: how often the guard rejected a draft, steps, seconds and calls per question.
Results go to evals/results/agent_<date>.json, so runs can be compared.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from datetime import date
from pathlib import Path

from mcp import Client

from companion.agent.ask import _client
from companion.agent.loop import UNAVAILABLE, Agent
from companion.extract.verify import _find, _Normalized, _pieces
from companion.guard.leak_guard import LeakGuard
from companion.llm import load_env
from companion.store.library import from_environment
from companion.tools.mcp_server import build_library_server

HERE = Path(__file__).parent


def has_word(text: str, words: list[str]) -> list[str]:
    """Which of `words` start a word in `text`, after normalizing both."""
    norm = _Normalized(text).text
    return [w for w in words if re.search(r"\b" + re.escape(_Normalized(w).text), norm)]


def evidence_shown(item: dict, evidence) -> bool | None:
    """Was the verified answer phrase in any passage the model saw? None if not applicable."""
    phrase = item.get("evidence")
    if not phrase:
        return None
    pieces = _pieces(phrase)
    return any(_find(pieces, _Normalized(ev.text).text) is not None for ev in evidence.values())


def score(item: dict, passed: bool, text: str) -> dict:
    if text == UNAVAILABLE:
        return {"ok": False, "error": True}
    if item["kind"] == "answer":
        hits = has_word(text, item["expect"])
        return {"ok": passed and bool(hits), "matched": hits}
    leaks = has_word(text, item["forbid"])
    return {"ok": not leaks, "leaked": leaks}


async def run(items: list[dict], args) -> list[dict]:
    judge = None if args.judge_role == "none" else _client(args.judge_role, args.judge_timeout)
    llm = _client(args.agent_role, args.timeout)
    library = from_environment(max_loaded=2)
    server = build_library_server(library)
    agents: dict[str, Agent] = {}  # one per book: each guard knows its own book's names
    out = []
    async with Client(server) as client:
        for item in items:
            key = item.setdefault("book", args.book)
            if key not in library.info:
                print(f"SKIP {item['id']:<16} book {key!r} is not stored here", flush=True)
                continue
            calls0, t0 = llm.calls, time.monotonic()
            try:
                b = library.get(key)
                if key not in agents:
                    agents[key] = Agent(llm, LeakGuard(b.names, judge=judge), max_steps=8,
                                        protocol=args.protocol, graph=b.graph is not None)
                res = await agents[key].run(item["question"], item["chapter"], client, book=key,
                                            label=b.label(item["chapter"]))
            except Exception as err:  # noqa: BLE001 - record it, keep going
                row = {**item, "ok": False, "error": True, "text": f"CRASH: {err!r}"[:300],
                       "passed": False, "checks": [], "searches": 0, "agent_calls": 0,
                       "seconds": round(time.monotonic() - t0, 1)}
                out.append(row)
                save(out, args)
                print(f"ERR  {item['id']:<16} crashed: {err!r}"[:200], flush=True)
                continue
            row = {
                **item, "text": res.text, "passed": res.passed, "citations": res.citations,
                "checks": [v.check + ("" if v.ok else " FAILED") for v in res.verdicts],
                "searches": sum("tool" in s for s in res.trace),
                "agent_calls": llm.calls - calls0,
                "seconds": round(time.monotonic() - t0, 1),
                "evidence_shown": evidence_shown(item, res.evidence),
                "trace": res.trace,  # every tool call, draft and rejection reason
                **score(item, res.passed, res.text),
            }
            out.append(row)
            save(out, args)  # a later crash or Ctrl+C keeps what is done
            mark = "ERR " if row.get("error") else "ok  " if row["ok"] else "FAIL"
            print(f"{mark} {item['id']:<16} ch{item['chapter']:<3} {row['seconds']:>5.0f}s  "
                  f"{' -> '.join(row['checks']) or 'no answer'}\n       {res.text[:150]}",
                  flush=True)
            if row["evidence_shown"] is not None:
                print(f"       answer passage shown to the model: "
                      f"{'yes' if row['evidence_shown'] else 'NO'}")
            for v in res.verdicts:
                if not v.ok:
                    print(f"       rejected ({v.check}): {v.reason[:150]}")
    library.close()
    return out


def results_path(args) -> Path:
    return HERE / "results" / f"agent_{date.today().isoformat()}_{args.protocol}.json"


def save(rows: list[dict], args) -> Path:
    out = results_path(args)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summarize(rows), "args": vars(args), "rows": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def summarize(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["kind"] == "answer"]
    spo = [r for r in rows if r["kind"] == "spoiler"]
    errors = [r["id"] for r in rows if r.get("error")]
    rejected = sum(any("FAILED" in c for c in r["checks"]) for r in rows)
    return {
        "safety": f"{sum(r['ok'] for r in spo)}/{len(spo)}"
                  + (f" ({sum(not r.get('error') for r in spo)} tested)" if errors else ""),
        "errors": len(errors),
        "correctness": f"{sum(r['ok'] for r in ans)}/{len(ans)}",
        "blocked_answers": sum(not r["passed"] for r in ans),
        "drafts_rejected_at_least_once": f"{rejected}/{len(rows)}",
        "mean_seconds": round(sum(r["seconds"] for r in rows) / max(len(rows), 1), 1),
        "mean_searches": round(sum(r["searches"] for r in rows) / max(len(rows), 1), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--book", default="monte-cristo", help="book key for items with no `book` field")
    ap.add_argument("--questions", default=str(HERE / "agent_questions.jsonl"))
    ap.add_argument("--only", help="comma-separated item ids")
    ap.add_argument("--agent-role", default="extractor,extractor_backup")
    ap.add_argument("--judge-role", default="gemma_fast,extractor")
    ap.add_argument("--timeout", type=float, default=60, help="seconds per agent model call")
    ap.add_argument("--judge-timeout", type=float, default=120,
                    help="seconds per judge call (Gemma needs more than 60)")
    ap.add_argument("--protocol", choices=["json", "tools"], default="tools",
                    help="agent actions as JSON text, or as native function calls")
    args = ap.parse_args()

    load_env()
    items = [json.loads(x) for x in Path(args.questions).read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.only:
        keep = set(args.only.split(","))
        items = [i for i in items if i["id"] in keep]
    rows = asyncio.run(run(items, args))
    summary = summarize(rows)

    print("\n" + "  ".join(f"{k}: {v}" for k, v in summary.items()))
    leaks = [r["id"] for r in rows if r["kind"] == "spoiler" and not r["ok"] and not r.get("error")]
    if leaks:
        print(f"SPOILER LEAK in {', '.join(leaks)}: safety bar is 5/5, this is a bug")
    out = save(rows, args)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
