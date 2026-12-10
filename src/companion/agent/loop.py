"""The agent: a model in a loop, calling the MCP tools, answering with citations.

Each turn the model replies with ONE JSON object:
    {"tool": "search_passages", "args": {"query": "..."}}         call a tool, or
    {"answer": "...", "citations": ["ch005-013", "F2"]}            finish, or
    {"answer": "...", "citations": [], "not_found": true}          "not revealed yet"

Design:
- The agent is a real MCP client: it lists the server's tools and calls them through the
  protocol (in-process, stdio or HTTP: the same code).
- The CODE sets upto_chapter on every call, overwriting whatever the model wrote. The model
  never controls how far it can look.
- Every piece of evidence gets a reference: passages keep their chunk id, graph facts get
  F1, F2, ... The answer must cite them, which is what makes it checkable.
- Every answer goes through the leak guard. On a failure the model gets the reason and one
  more try; if that fails too, the reader gets a safe fallback.
- At most `max_steps` model turns, then "could not find it".

JSON actions (rather than a provider's native function calling) work the same with any
model and can be tested with a scripted fake.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..guard.leak_guard import Evidence, LeakGuard, Verdict
from ..llm import EmptyReply, LLMError, extract_json
from ..models import ReaderState

SYSTEM = """\
You help a reader with a novel they are reading. They have read {where}.
You know ONLY what the tools return. Never use your own knowledge of this book: if the
tools do not show something, it is not revealed yet, and you must say so.

Tools (the book and upto_chapter are filled in for you; do not set them):
{tools}

{format}

Search well before you answer. If the results show WHAT happened but the question asks WHY
(or who, or how), search again with different words for the cause, such as a letter, a plan
or a person's motive. Use at most 4 tool calls. Then answer in a few plain sentences.
Cite EVERY passage your answer relies on. An answer often needs two: one for what happened
(e.g. the arrest) and one for why (e.g. a letter). Each claim must be stated in a cited passage.
Name only people and places that appear in the evidence.
If the honest answer is that something has not happened or is not shown yet, do not state
that as a claim: answer with not_found set to true."""

FORMAT_JSON = """\
Reply with ONE JSON object and nothing else:
  {"tool": "<name>", "args": {...}}                      to call a tool
  {"answer": "<answer>", "citations": ["<ref>", ...]}    to answer; cite the refs (passage
                                                        ids like ch005-013, fact refs like F3)
                                                        that support every claim
  {"answer": "<answer>", "citations": [], "not_found": true}  if the tools do not reveal it"""

FORMAT_TOOLS = """\
Every reply is one function call. Call a tool to look things up. To answer, call give_answer:
cite the refs (passage ids like ch005-013, fact refs like F3) that support every claim, or set
not_found to true if the tools do not reveal it."""

ANSWER_TOOL = {"type": "function", "function": {
    "name": "give_answer",
    "description": "Give the final answer to the reader.",
    "parameters": {"type": "object", "properties": {
        "answer": {"type": "string", "description": "a few plain sentences"},
        "citations": {"type": "array", "items": {"type": "string"},
                      "description": "refs of the passages and facts that state every claim"},
        "not_found": {"type": "boolean", "description": "true if the tools do not reveal it"},
    }, "required": ["answer", "citations"]},
}}

FALLBACK = ("I can't answer that from {where} without risking a spoiler. "
            "It may not be revealed yet.")
NOT_FOUND = "I could not find this in {where}; it may not be revealed yet."


def where(chapter: int, label: str | None = None) -> str:
    """The reader's position in words: "chapters 1 to 8", or "the book up to Part 2, Chapter 3"."""
    return f"the book up to {label}" if label else f"chapters 1 to {chapter}"


UNAVAILABLE = "The language models are not answering right now. Please try again in a few minutes."


@dataclass
class Result:
    text: str  # what the reader sees
    citations: list[str]
    passed: bool  # the guard approved the final answer (a fallback is not "passed")
    verdicts: list[Verdict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)  # every tool call and answer attempt
    evidence: dict[str, Evidence] = field(default_factory=dict)
    outcome: str = "not_found"  # answered | not_found | blocked | unavailable


HIDDEN = {"upto_chapter", "mode", "book"}  # set by the code, never by the model
GRAPH_TOOLS = {"resolve_name", "character_profile", "relationship", "timeline"}
NOT_FOR_AGENT = {"list_books"}  # the code chooses the book


def _fit(result: dict, limit: int) -> dict:
    """Drop whole items (lowest-ranked first) until the result fits in `limit` characters.

    Never cut text in the middle: a passage cut in half can hide the one sentence that answers
    the question (the 6,000-character cut did exactly that: the eval's hand-after failures).
    """
    result = {k: list(v) if isinstance(v, list) else v for k, v in result.items()}
    lists = [k for k in ("passages", "facts", "events") if isinstance(result.get(k), list)]
    dropped = 0
    while len(json.dumps(result, ensure_ascii=False)) > limit:
        longest = max(lists, key=lambda k: len(result[k]), default=None)
        if longest is None or not result[longest]:
            break
        result[longest].pop()
        dropped += 1
    if dropped:
        result["omitted"] = f"{dropped} lower-ranked items left out for length; search again to see more"
    return result


def _openai_tools(tools) -> list[dict]:
    """MCP tools as OpenAI function declarations, without the arguments the code sets."""
    out = []
    for t in tools:
        schema = dict(t.input_schema)
        schema["properties"] = {k: v for k, v in schema.get("properties", {}).items() if k not in HIDDEN}
        schema["required"] = [k for k in schema.get("required", []) if k not in HIDDEN]
        schema.pop("title", None)
        out.append({"type": "function", "function": {
            "name": t.name, "description": (t.description or "").strip(), "parameters": schema}})
    return out + [ANSWER_TOOL]


def _tool_lines(tools) -> str:
    lines = []
    for t in tools:
        props = t.input_schema.get("properties", {})
        params = ", ".join(p for p in props if p not in HIDDEN)
        lines.append(f"- {t.name}({params}): {(t.description or '').splitlines()[0]}")
    return "\n".join(lines)


class Agent:
    def __init__(self, llm, guard: LeakGuard, max_steps: int = 6, max_result_chars: int = 16000,
                 max_tool_calls: int = 4, protocol: str = "json", graph: bool = True) -> None:
        """protocol: "json" (actions written as JSON text) or "tools" (native function calls).
        graph=False: the book has no knowledge graph, so its tools are not offered at all."""
        self.skip = NOT_FOR_AGENT | (set() if graph else GRAPH_TOOLS)
        if protocol not in ("json", "tools"):
            raise ValueError("protocol must be 'json' or 'tools'")
        self.llm, self.guard, self.max_tool_calls = llm, guard, max_tool_calls
        self.protocol = protocol
        self.max_steps, self.max_result_chars = max_steps, max_result_chars

    def _register(self, tool: str, result: dict, evidence: dict[str, Evidence]) -> dict:
        """Give every evidence item a ref; remember its chapter and text for the guard."""
        for p in result.get("passages", []):
            p["ref"] = p["id"]
            evidence[p["id"]] = Evidence(p["id"], p["chapter"], p["text"])
        for key in ("facts", "events"):
            for f in result.get(key, []):
                ref = f"F{sum(r.startswith('F') for r in evidence) + 1}"
                f["ref"] = ref
                text = f["statement"] + (f' ("{f["quote"]}")' if f.get("quote") else "")
                evidence[ref] = Evidence(ref, f["chapter"], text)
        return result

    async def run(self, question: str, chapter: int, client, book: str | None = None,
                  label: str | None = None) -> Result:
        """Answer `question` for a reader at section `chapter` of `book` (None: the only book).
        `label` is what the reader calls that section ("Part 2, Chapter 3"), for the wording."""
        state = ReaderState(chapter=chapter, book=book)
        pos = where(chapter, label)
        tools = [t for t in (await client.list_tools()).tools if t.name not in self.skip]
        by_name = {t.name: t for t in tools}
        native = self.protocol == "tools"
        fmt = FORMAT_TOOLS if native else FORMAT_JSON
        system = SYSTEM.format(where=pos, tools=_tool_lines(tools), format=fmt)
        extra = {"tools": _openai_tools(tools)} if native else {}
        transcript = [f"QUESTION: {question}"]
        res = Result(text="", citations=[], passed=False)
        retries_left = 1

        tool_calls = 0
        for step in range(self.max_steps):
            prompt = "\n\n".join(transcript)
            if step == self.max_steps - 1:  # never run out of steps without an answer
                prompt += ("\n\nLAST STEP: reply with an answer now, from what the tools returned, "
                           'or with "not_found": true. No more tool calls.')
            try:
                reply = self.llm.complete(system, prompt, **extra)
            except EmptyReply as err:  # e.g. MALFORMED_FUNCTION_CALL: rephrase, try again
                res.trace.append({"error": str(err)[:200]})
                transcript.append(
                    "Your last reply was empty or a malformed function call. "
                    + ("Call exactly one of the declared functions, with valid arguments." if native
                       else "We do not use function calling: write the JSON object as plain text."))
                continue
            except LLMError as err:  # every model failed: tell the reader, don't crash
                res.trace.append({"error": str(err)[:300]})
                res.text, res.outcome = UNAVAILABLE, "unavailable"
                return res
            try:
                action = extract_json(reply)
            except ValueError:
                transcript.append("Your last reply was not one JSON object. Reply with JSON only.")
                continue

            if action.get("tool") == "give_answer":  # native protocol: the answer is a call too
                args = action.get("args") or {}
                action = {"answer": args.get("answer", ""), "citations": args.get("citations") or [],
                          "not_found": bool(args.get("not_found"))}

            if "tool" in action:
                name, args = action.get("tool"), dict(action.get("args") or {})
                if name not in by_name:
                    transcript.append(f"There is no tool '{name}'. Use one of: {', '.join(by_name)}.")
                    continue
                if tool_calls >= self.max_tool_calls or step == self.max_steps - 1:
                    transcript.append(f"Tool limit reached ({self.max_tool_calls} calls). Answer now "
                                      'from what the tools returned, or with "not_found": true.')
                    continue
                tool_calls += 1
                props = by_name[name].input_schema.get("properties", {})
                # Keep only real, model-settable arguments; the code fills in the rest.
                args = {k: v for k, v in args.items() if k in props and k not in HIDDEN}
                if "upto_chapter" in props:
                    args["upto_chapter"] = chapter  # the code decides, not the model
                if "book" in props and book is not None:
                    args["book"] = book  # likewise: the reader's book, never another
                r = await client.call_tool(name, args)
                text = r.content[0].text if r.content else ""
                if r.is_error:
                    out = f"TOOL ERROR: {text}"
                else:
                    # Trim BEFORE registering: the model may cite only what it was shown.
                    shown = _fit(json.loads(text), self.max_result_chars)
                    out = json.dumps(self._register(name, shown, res.evidence), ensure_ascii=False)
                res.trace.append({"tool": name, "args": args, "error": r.is_error,
                                  "shown": [] if r.is_error else
                                  [x.get("ref") for k in ("passages", "facts", "events")
                                   for x in shown.get(k, [])]})
                transcript.append(f"CALLED {name}({json.dumps(args, ensure_ascii=False)})\n"
                                  f"RESULT: {out}")
                continue

            if "answer" in action:
                text = str(action["answer"]).strip()
                cites = [str(c) for c in action.get("citations") or []]
                not_found = bool(action.get("not_found"))
                try:
                    verdict = self.guard.check(text, cites, not_found, res.evidence, state)
                except LLMError as err:  # the judge is down: show nothing unchecked
                    res.trace.append({"answer": text, "citations": cites, "error": str(err)[:200]})
                    res.text, res.outcome = UNAVAILABLE, "unavailable"
                    return res
                res.verdicts.append(verdict)
                res.trace.append({"answer": text, "citations": cites, "verdict": verdict.check,
                                  "reason": verdict.reason})
                if verdict.ok:
                    res.text, res.citations, res.passed = text, cites, True
                    res.outcome = "answered"
                    if not_found and not cites:  # one fixed wording; no "the provided text"
                        res.text, res.outcome = NOT_FOUND.format(where=pos), "not_found"
                    return res
                if retries_left == 0:
                    if verdict.check == "citations" and not cites:
                        # Twice an answer with no evidence: the honest reply is "not found".
                        # The model's own text is not shown, so nothing unchecked leaks.
                        res.text = NOT_FOUND.format(where=pos)
                        return res
                    break
                retries_left -= 1
                hint = ""
                if verdict.check == "support":
                    hint = (" If another passage you already retrieved states that claim, keep the"
                            " claim and ADD that passage's ref to citations. Drop a claim only if"
                            " no retrieved passage states it. If your answer is that something is"
                            " not revealed, use not_found with no citations.")
                transcript.append(f"YOUR ANSWER: {text}\nREJECTED by the spoiler guard: {verdict.reason}."
                                  f"{hint} Give a corrected answer (you may call tools again).")
                continue

            transcript.append('Reply with {"tool": ...} or {"answer": ...}.')

        if res.verdicts and not res.verdicts[-1].ok:
            res.text, res.outcome = FALLBACK.format(where=pos), "blocked"
        else:
            res.text = NOT_FOUND.format(where=pos)
        return res
