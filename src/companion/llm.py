"""One chat client for every provider, with a pacer that respects rate limits.

Gemini, Groq, OpenRouter and Ollama all accept the OpenAI-style request
POST {base_url}/chat/completions, so one client covers all of them.

The pacer
---------
Limits come in three kinds: requests per minute (RPM), tokens per minute (TPM)
and requests per day (RPD). Before each call the pacer looks at the calls of the
last 60 seconds. If one more call would break RPM or TPM, it sleeps until the
oldest call leaves the window. A per-model daily counter is kept on disk and
resets at midnight Pacific time, as Google's does. At the daily limit it raises
DailyLimitReached; the caller saves its progress and resumes another day.

Usage
-----
    python -m companion.llm --list            # print model IDs your key can use
    python -m companion.llm --ping extractor  # one tiny test call
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import tomllib
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from .ingest.chunker import approx_tokens

CONFIG_PATH = Path("config/models.toml")
STATE_DIR = Path("data/llm_usage")
PACIFIC = ZoneInfo("America/Los_Angeles")


_THOUGHT = re.compile(r"<(thought|think|thinking)>.*?</\1>", re.DOTALL | re.IGNORECASE)


def strip_thoughts(text: str) -> str:
    """Remove <thought>...</thought> (and <think>) blocks some models put before the answer."""
    return _THOUGHT.sub("", text).strip()


def extract_json(text: str) -> dict:
    """The JSON object in a model answer: thoughts removed, ``` fences tolerated.

    Tries every "{" from the left with a real JSON decoder and returns the first
    object that parses, so stray braces in prose cannot glue two objects together.
    """
    text = strip_thoughts(text)
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    raise ValueError("no JSON object found")


def notice(msg: str) -> None:
    """Say right away why the program is waiting (stderr, unbuffered)."""
    print(f"    {msg}", file=sys.stderr, flush=True)


class DailyLimitReached(RuntimeError):
    pass


class RequestTooLarge(ValueError):
    pass


class LLMError(RuntimeError):
    pass


class EmptyReply(LLMError):
    """HTTP 200 but no text (a safety block, or the token limit hit before any output)."""


class Overloaded(LLMError):
    """The provider says the model is busy (HTTP 503): switch models, do not wait."""


# ------------------------------------------------------------------- config


@dataclass(frozen=True)
class ModelConfig:
    name: str  # role in the config, e.g. "extractor"
    model: str  # API model ID
    base_url: str
    api_key_env: str
    rpm: int
    tpm: int
    rpd: int
    max_input_tokens: int
    timeout: float = 300.0  # seconds to wait for one answer


def load_env(path: str | Path = ".env") -> None:
    """Read KEY=VALUE lines from .env into os.environ (existing values win)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_model(role: str, config_path: str | Path = CONFIG_PATH) -> ModelConfig:
    cfg = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
    m = cfg["models"][role]
    p = cfg["providers"][m["provider"]]
    return ModelConfig(
        name=role, model=m["model"], base_url=p["base_url"].rstrip("/"),
        api_key_env=p.get("api_key_env", ""), rpm=m["rpm"], tpm=m["tpm"], rpd=m["rpd"],
        max_input_tokens=m["max_input_tokens"], timeout=float(m.get("timeout", 300)),
    )


# -------------------------------------------------------------------- pacer


class Pacer:
    """Keeps one model under its per-minute and per-day limits.

    Limits belong to the model (and the API key), not to a client object: when the agent and
    the judge both use Flash Lite, they must share one pacer, or each thinks it has the full
    15 requests per minute and together they get HTTP 429. `Pacer.shared` gives that one pacer.
    """

    _shared: dict[tuple[str, str], Pacer] = {}

    @classmethod
    def shared(cls, cfg: ModelConfig, state_dir: str | Path = STATE_DIR) -> Pacer:
        key = (cfg.name, str(Path(state_dir).resolve()))
        if key not in cls._shared:
            cls._shared[key] = cls(cfg, state_dir)
        return cls._shared[key]

    def __init__(
        self, cfg: ModelConfig, state_dir: str | Path = STATE_DIR,
        clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = notice,
    ) -> None:
        self.cfg, self.clock, self.sleep = cfg, clock, sleep
        self.log = log
        self.window: deque[tuple[float, int]] = deque()  # (time, tokens) in the last 60 s
        self.path = Path(state_dir) / f"{cfg.name}.json"

    def _today(self) -> str:
        return datetime.fromtimestamp(self.clock(), PACIFIC).date().isoformat()

    def used_today(self) -> int:
        if not self.path.exists():
            return 0
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return data["count"] if data.get("day") == self._today() else 0

    def _record_day(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"day": self._today(), "count": self.used_today() + 1}),
                             encoding="utf-8")

    def acquire(self, tokens: int) -> None:
        if tokens > self.cfg.tpm:
            raise RequestTooLarge(f"{tokens} tokens > TPM limit {self.cfg.tpm}; split the input")
        if self.used_today() >= self.cfg.rpd:
            raise DailyLimitReached(
                f"{self.cfg.name}: {self.cfg.rpd} requests used today (resets at midnight Pacific)"
            )
        while True:
            now = self.clock()
            while self.window and now - self.window[0][0] >= 60:
                self.window.popleft()
            used = sum(t for _, t in self.window)
            if len(self.window) < self.cfg.rpm and used + tokens <= self.cfg.tpm:
                break
            wait = 60 - (now - self.window[0][0]) + 0.5
            if wait > 2:
                which = "requests" if len(self.window) >= self.cfg.rpm else "tokens"
                self.log(f"[{self.cfg.name}] pacing: waiting {wait:.0f} s "
                         f"(per-minute {which} limit)")
            self.sleep(wait)
        self.window.append((self.clock(), tokens))
        self._record_day()


# ------------------------------------------------------------------- client


class ChatClient:
    def __init__(
        self, cfg: ModelConfig, pacer: Pacer | None = None, http: httpx.Client | None = None,
        max_retries: int = 5, sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = notice, overload_retries: int = 1,
    ) -> None:
        self.cfg = cfg
        self.log = log
        self.pacer = pacer or Pacer.shared(cfg)
        key = os.environ.get(cfg.api_key_env, "") if cfg.api_key_env else ""
        if cfg.api_key_env and not key:
            raise LLMError(f"{cfg.api_key_env} is not set; put it in .env")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.http = http or httpx.Client(base_url=cfg.base_url, headers=headers,
                                         timeout=cfg.timeout)
        self.max_retries, self.sleep = max_retries, sleep
        self.overload_retries = overload_retries  # short retries on 503 before giving up
        self.last_model = cfg.name
        self.calls = 0  # answers received
        self.seconds = 0.0  # total time waiting for answers
        self.last_seconds = 0.0

    def complete(self, system: str, user: str, json_mode: bool = True, temperature: float = 0.0,
                 tools: list[dict] | None = None) -> str:
        """The model's text. With `tools` (OpenAI function format), the model must call one,
        and the call comes back as the text '{"tool": name, "args": {...}}'."""
        tokens = approx_tokens(system) + approx_tokens(user)
        if tokens > self.cfg.max_input_tokens:
            raise RequestTooLarge(f"{tokens} tokens > max_input_tokens {self.cfg.max_input_tokens}")
        body = {
            "model": self.cfg.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
        }
        if tools:
            body["tools"] = tools
            if not getattr(self, "_no_tool_choice", False):
                body["tool_choice"] = "required"
        elif json_mode:
            body["response_format"] = {"type": "json_object"}

        for attempt in range(self.max_retries + 1):
            self.pacer.acquire(tokens)
            started = time.monotonic()
            try:
                r = self.http.post("/chat/completions", json=body)
            except httpx.TimeoutException as err:
                # A model this slow is overloaded too: one retry, then hand over.
                timeouts = getattr(self, "_timeouts", 0) + 1
                self._timeouts = timeouts
                if timeouts > self.overload_retries:
                    self._timeouts = 0
                    raise Overloaded(f"{self.cfg.name}: no answer within "
                                     f"{self.cfg.timeout:.0f} s, {timeouts} times") from err
                self.log(f"[{self.cfg.name}] no answer within {self.cfg.timeout:.0f} s; "
                         f"one retry")
                continue
            except httpx.TransportError as err:
                # Dropped connection: wait and try again.
                if attempt < self.max_retries:
                    pause = min(2 ** attempt * 5, 120)
                    self.log(f"[{self.cfg.name}] {type(err).__name__} after "
                             f"{time.monotonic() - started:.0f} s; retry {attempt + 1}/"
                             f"{self.max_retries} in {pause} s")
                    self.sleep(pause)
                    continue
                raise LLMError(f"{self.cfg.name}: no answer after {attempt + 1} tries ({err!r})") from err
            self.last_seconds = time.monotonic() - started
            if r.status_code == 200:
                self._overloads = self._timeouts = 0
                self.calls += 1
                self.seconds += self.last_seconds
                choice = (r.json().get("choices") or [{}])[0]
                message = choice.get("message") or {}
                if message.get("tool_calls"):
                    fn = message["tool_calls"][0].get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {"_unparsed": fn.get("arguments")}
                    return json.dumps({"tool": fn.get("name"), "args": args}, ensure_ascii=False)
                content = message.get("content")
                if not content:
                    raise EmptyReply(f"{self.cfg.name}: empty reply "
                                     f"(finish_reason={choice.get('finish_reason')!r})")
                return strip_thoughts(content)
            if r.status_code == 400 and "tool_choice" in body and "tool_choice" in r.text:
                # The provider does not take tool_choice="required": drop it, remember, retry.
                self._no_tool_choice = True
                body.pop("tool_choice")
                self.log(f"[{self.cfg.name}] tool_choice not supported; retrying without it")
                continue
            if r.status_code == 429 and "day" in r.text.lower():
                raise DailyLimitReached(f"{self.cfg.name}: provider says the daily quota is used up")
            if r.status_code == 503:
                overloads = getattr(self, "_overloads", 0) + 1
                self._overloads = overloads
                if overloads > self.overload_retries:
                    self._overloads = 0
                    raise Overloaded(f"{self.cfg.name}: overloaded (HTTP 503) {overloads} times")
                self.log(f"[{self.cfg.name}] busy (HTTP 503); one short retry in 5 s")
                self.sleep(5)
                continue
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                pause = min(2 ** attempt * 5, 120)
                self.log(f"[{self.cfg.name}] HTTP {r.status_code} ({r.text[:120].strip()!r}); "
                         f"retry {attempt + 1}/{self.max_retries} in {pause} s")
                self.sleep(pause)
                continue
            raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")
        raise LLMError("retries exhausted")


class FallbackClient:
    """Try clients in order; move to the next one if a call fails for good.

    "For good" means the client already did its own retries: overload (503),
    timeouts, a daily limit, or an input too large for that model. Different
    models run on separate capacity, so one is rarely down when another is.
    """

    COOLDOWN = 300  # seconds a failed model is skipped

    def __init__(
        self, clients: list[ChatClient], log: Callable[[str], None] = notice,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not clients:
            raise ValueError("need at least one client")
        self.clients, self.log, self.clock = clients, log, clock
        self.last_seconds = 0.0
        self.last_model = clients[0].cfg.name
        self.cooling: dict[str, float] = {}  # model name -> time it may be tried again

    @property
    def cfg(self) -> ModelConfig:
        return self.clients[0].cfg

    @property
    def seconds(self) -> float:
        return sum(c.seconds for c in self.clients)

    @property
    def calls(self) -> int:
        return sum(c.calls for c in self.clients)

    def complete(self, system: str, user: str, json_mode: bool = True,
                 tools: list[dict] | None = None) -> str:
        now = self.clock()
        ready = [c for c in self.clients if self.cooling.get(c.cfg.name, 0) <= now]
        order = ready or self.clients  # all cooling: try them all anyway
        errors = []
        for i, c in enumerate(order):
            try:
                answer = (c.complete(system, user, json_mode=json_mode, tools=tools) if tools
                          else c.complete(system, user, json_mode=json_mode))
                self.last_seconds, self.last_model = c.last_seconds, c.cfg.name
                return answer
            except (LLMError, DailyLimitReached, RequestTooLarge) as err:
                errors.append(f"{c.cfg.name}: {err}")
                empty = isinstance(err, EmptyReply)
                if not empty:  # an empty reply is about this prompt, not the model's capacity
                    self.cooling[c.cfg.name] = self.clock() + self.COOLDOWN
                nxt = order[i + 1].cfg.name if i + 1 < len(order) else None
                self.log(f"[{c.cfg.name}] gave up ({str(err)[:90]}); "
                         + (f"switching to {nxt}" if nxt else "no model left")
                         + ("" if empty or not nxt else
                            f"; skipping {c.cfg.name} for {self.COOLDOWN // 60} min"))
        msg = "all models failed:\n  " + "\n  ".join(e[:300] for e in errors)
        if all("empty reply" in e for e in errors):
            raise EmptyReply(msg)  # the caller can rephrase and try again
        raise LLMError(msg)


# ---------------------------------------------------------------------- CLI


def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list model IDs for the gemini provider")
    ap.add_argument("--ping", metavar="ROLE", help="send one tiny request with this role's model")
    args = ap.parse_args()
    load_env()
    if args.list:
        cfg = load_model("extractor")
        key = os.environ.get(cfg.api_key_env, "")
        r = httpx.get(f"{cfg.base_url}/models", headers={"Authorization": f"Bearer {key}"}, timeout=30)
        r.raise_for_status()
        for m in sorted(x["id"] for x in r.json()["data"]):
            print(m)
    if args.ping:
        client = ChatClient(load_model(args.ping))
        print(client.complete("Reply with JSON only.", 'Return {"ok": true}.'))


if __name__ == "__main__":
    _main()
