import json

import httpx
import pytest

from companion.llm import ChatClient, DailyLimitReached, ModelConfig, Pacer, RequestTooLarge

MSGS: list[str] = []


class FakeClock:
    def __init__(self, t=1_800_000_000.0):  # a fixed moment, Pacific afternoon
        self.t = t
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def cfg(**kw):
    base = dict(name="t", model="m", base_url="http://x", api_key_env="", rpm=2, tpm=1000,
                rpd=5, max_input_tokens=900)
    base.update(kw)
    return ModelConfig(**base)


def test_pacer_waits_for_rpm(tmp_path):
    clock = FakeClock()
    p = Pacer(cfg(rpm=2), tmp_path, clock=clock, sleep=clock.sleep, log=MSGS.append)
    p.acquire(10)
    p.acquire(10)
    assert clock.slept == []
    p.acquire(10)  # third call in the same minute must wait
    assert clock.slept and clock.t >= 1_800_000_060


def test_pacer_waits_for_tpm(tmp_path):
    clock = FakeClock()
    p = Pacer(cfg(rpm=100, tpm=1000), tmp_path, clock=clock, sleep=clock.sleep)
    p.acquire(700)
    p.acquire(400)  # 1100 > 1000 in one minute: wait
    assert clock.slept


def test_pacer_daily_limit_persists_and_resets(tmp_path):
    clock = FakeClock()
    p = Pacer(cfg(rpm=100, rpd=3), tmp_path, clock=clock, sleep=clock.sleep)
    for _ in range(3):
        p.acquire(1)
    fresh = Pacer(cfg(rpm=100, rpd=3), tmp_path, clock=clock, sleep=clock.sleep)  # new process
    with pytest.raises(DailyLimitReached):
        fresh.acquire(1)
    clock.t += 24 * 3600  # next day
    fresh.acquire(1)


def test_too_large(tmp_path):
    p = Pacer(cfg(tpm=100), tmp_path)
    with pytest.raises(RequestTooLarge):
        p.acquire(101)


def _client(tmp_path, responses):
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        status, body = responses.pop(0)
        return httpx.Response(status, json=body) if isinstance(body, dict) else httpx.Response(status, text=body)

    clock = FakeClock()
    c = cfg(rpm=100)
    client = ChatClient(
        c, pacer=Pacer(c, tmp_path, clock=clock, sleep=clock.sleep),
        http=httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)),
        sleep=clock.sleep,
    )
    return client, calls


def ok(text):
    return 200, {"choices": [{"message": {"content": text}}]}


def test_client_sends_json_mode_and_returns_text(tmp_path):
    client, calls = _client(tmp_path, [ok('{"a": 1}')])
    assert client.complete("sys", "user") == '{"a": 1}'
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert calls[0]["temperature"] == 0.0


def test_client_retries_on_rate_limit(tmp_path):
    client, calls = _client(tmp_path, [(429, "slow down per minute"), (503, "busy"), ok("x")])
    assert client.complete("s", "u", json_mode=False) == "x"
    assert len(calls) == 3


def test_client_stops_on_daily_quota(tmp_path):
    client, _ = _client(tmp_path, [(429, "Quota exceeded: requests per day")])
    with pytest.raises(DailyLimitReached):
        client.complete("s", "u")


def test_thoughts_are_stripped_and_json_found():
    from companion.llm import extract_json, strip_thoughts

    gemma = '<thought>The user wants {"ok": true}. Return it.</thought>{"ok": true}'
    assert strip_thoughts(gemma) == '{"ok": true}'
    assert extract_json(gemma) == {"ok": True}
    assert extract_json('Sure! ```json\n{"a": {"b": 1}}\n``` done') == {"a": {"b": 1}}
    # A stray brace before the object must not glue text and object together.
    assert extract_json('use {braces} carefully: {"x": 2}') == {"x": 2}
    with pytest.raises(ValueError):
        extract_json("no object here")


def test_client_strips_thoughts(tmp_path):
    client, _ = _client(tmp_path, [ok('<thought>thinking {"n": 1}</thought>{"n": 2}')])
    assert client.complete("s", "u") == '{"n": 2}'


def test_client_retries_on_timeout_then_succeeds(tmp_path):
    attempts = []

    def handler(request):
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ReadTimeout("slow model", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    clock = FakeClock()
    c = cfg(rpm=100)
    client = ChatClient(c, pacer=Pacer(c, tmp_path, clock=clock, sleep=clock.sleep),
                        http=httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)),
                        sleep=clock.sleep)
    assert client.complete("s", "u") == "{}"
    assert len(attempts) == 2 and client.calls == 1


def test_two_timeouts_hand_over_to_the_next_model(tmp_path):
    from companion.llm import Overloaded

    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    clock = FakeClock()
    c = cfg(rpm=100)
    client = ChatClient(c, pacer=Pacer(c, tmp_path, clock=clock, sleep=clock.sleep, log=MSGS.append),
                        http=httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)),
                        sleep=clock.sleep, log=MSGS.append)
    with pytest.raises(Overloaded):
        client.complete("s", "u")


def test_client_gives_up_after_repeated_timeouts(tmp_path):
    from companion.llm import LLMError

    def handler(request):
        raise httpx.ConnectError("offline", request=request)

    clock = FakeClock()
    c = cfg(rpm=100)
    client = ChatClient(c, pacer=Pacer(c, tmp_path, clock=clock, sleep=clock.sleep),
                        http=httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)),
                        sleep=clock.sleep, max_retries=2)
    with pytest.raises(LLMError):
        client.complete("s", "u")


def test_waits_are_announced(tmp_path):
    MSGS.clear()
    clock = FakeClock()
    p = Pacer(cfg(rpm=1), tmp_path, clock=clock, sleep=clock.sleep, log=MSGS.append)
    p.acquire(1)
    p.acquire(1)
    assert MSGS and "pacing: waiting" in MSGS[0] and "requests" in MSGS[0]

    said = []
    def handler(request):
        if not said or len(said) < 2:
            said.append(1)
            return httpx.Response(429, text="Resource exhausted per minute")
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})
    c = cfg(rpm=100)
    logs = []
    client = ChatClient(c, pacer=Pacer(c, tmp_path, clock=clock, sleep=clock.sleep, log=logs.append),
                        http=httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)),
                        sleep=clock.sleep, log=logs.append)
    client.complete("s", "u")
    assert any("HTTP 429" in m and "retry 1/5" in m for m in logs)


def test_fallback_switches_when_first_model_fails(tmp_path):
    from companion.llm import FallbackClient, LLMError

    def make(name, responses):
        def handler(request):
            status, body = responses.pop(0)
            return httpx.Response(status, json=body) if isinstance(body, dict) else httpx.Response(status, text=body)
        clock = FakeClock()
        c = cfg(name=name, rpm=100)
        return ChatClient(c, pacer=Pacer(c, tmp_path, clock=clock, sleep=clock.sleep, log=MSGS.append),
                          http=httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)),
                          sleep=clock.sleep, max_retries=1, log=MSGS.append)

    busy = (503, "This model is currently experiencing high demand.")
    fast = make("fast", [busy, busy])
    strong = make("strong", [ok("{}")])
    logs = []
    fb = FallbackClient([fast, strong], log=logs.append)
    assert fb.complete("s", "u") == "{}"
    assert any("switching to strong" in m for m in logs)
    assert fb.calls == 1

    down = FallbackClient([make("a", [busy, busy]), make("b", [busy, busy])], log=logs.append)
    with pytest.raises(LLMError, match="all models failed"):
        down.complete("s", "u")


def _scripted(name, responses, tmp_path, clock):
    def handler(request):
        status, body = responses.pop(0)
        return httpx.Response(status, json=body) if isinstance(body, dict) else httpx.Response(status, text=body)
    c = cfg(name=name, rpm=100)
    return ChatClient(c, pacer=Pacer(c, tmp_path, clock=clock, sleep=clock.sleep, log=MSGS.append),
                      http=httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)),
                      sleep=clock.sleep, log=MSGS.append)


BUSY = (503, "This model is currently experiencing high demand.")


def test_overload_gets_one_short_retry_then_gives_up_fast(tmp_path):
    from companion.llm import Overloaded

    clock = FakeClock()
    once = _scripted("m", [BUSY, ok("{}")], tmp_path, clock)
    assert once.complete("s", "u") == "{}"  # one busy reply: short retry works
    clock.slept.clear()
    twice = _scripted("m2", [BUSY, BUSY], tmp_path, clock)
    with pytest.raises(Overloaded):
        twice.complete("s", "u")
    assert sum(clock.slept) == 5  # 5 s, not 5+10+20+40+80


def test_failed_model_is_skipped_during_cooldown(tmp_path):
    from companion.llm import FallbackClient

    clock = FakeClock()
    fast = _scripted("fast", [BUSY, BUSY, ok('{"late": 1}')], tmp_path, clock)
    strong = _scripted("strong", [ok('{"a": 1}'), ok('{"b": 2}')], tmp_path, clock)
    t = [0.0]
    fb = FallbackClient([fast, strong], log=MSGS.append, clock=lambda: t[0])
    assert fb.complete("s", "u") == '{"a": 1}' and fb.last_model == "strong"
    t[0] = 60  # one minute later: fast is still cooling, strong answers directly
    assert fb.complete("s", "u") == '{"b": 2}' and fast.calls == 0
    t[0] = 400  # after the cooldown fast is tried first again
    assert fb.complete("s", "u") == '{"late": 1}' and fb.last_model == "fast"


def test_empty_reply_raises_and_fallback_moves_on(tmp_path):
    # Seen on the real API: HTTP 200 with a message that has no "content" field.
    from companion.llm import EmptyReply, FallbackClient

    blank = (200, {"choices": [{"message": {"role": "assistant"}, "finish_reason": "length"}]})
    client, _ = _client(tmp_path, [blank])
    with pytest.raises(EmptyReply, match="finish_reason='length'"):
        client.complete("s", "u")

    clock = FakeClock()
    fb = FallbackClient([_scripted("a", [blank], tmp_path, clock), _scripted("b", [ok("{}")], tmp_path, clock)],
                        log=lambda *_: None)
    assert fb.complete("s", "u") == "{}" and fb.last_model == "b"
    assert "a" not in fb.cooling  # an empty reply is not an outage: no cooldown

    both = FallbackClient([_scripted("a", [blank], tmp_path, clock), _scripted("b", [blank], tmp_path, clock)],
                          log=lambda *_: None)
    with pytest.raises(EmptyReply):  # keeps its type, so the agent can rephrase
        both.complete("s", "u")


def test_native_tool_call_comes_back_as_action_text(tmp_path):
    call = (200, {"choices": [{"message": {"tool_calls": [{"type": "function", "function": {
        "name": "search_passages", "arguments": '{"query": "letter"}'}}]}}]})
    client, calls = _client(tmp_path, [call])
    tools = [{"type": "function", "function": {"name": "search_passages", "parameters": {}}}]
    assert json.loads(client.complete("s", "u", tools=tools)) == {
        "tool": "search_passages", "args": {"query": "letter"}}
    assert calls[0]["tool_choice"] == "required" and "response_format" not in calls[0]


def test_tool_choice_rejected_is_dropped_once(tmp_path):
    bad = (400, "Invalid value for tool_choice")
    client, calls = _client(tmp_path, [bad, ok("{}"), ok("{}")])
    tools = [{"type": "function", "function": {"name": "t", "parameters": {}}}]
    assert client.complete("s", "u", tools=tools) == "{}"
    assert "tool_choice" in calls[0] and "tool_choice" not in calls[1]
    client.complete("s", "u", tools=tools)
    assert "tool_choice" not in calls[2]  # remembered


def test_clients_of_one_model_share_one_pacer(tmp_path):
    # Third eval run: agent and judge both used Flash Lite with separate pacers -> HTTP 429.
    a = ChatClient(cfg(name="flash"), http=httpx.Client(base_url="http://x"))
    b = ChatClient(cfg(name="flash"), http=httpx.Client(base_url="http://x"))
    c = ChatClient(cfg(name="gemma"), http=httpx.Client(base_url="http://x"))
    assert a.pacer is b.pacer and a.pacer is not c.pacer
