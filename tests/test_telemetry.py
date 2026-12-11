import json
import logging
from types import SimpleNamespace

import httpx
import pytest
from opentelemetry.trace import StatusCode
from prometheus_client import REGISTRY

from serviceline.agents import VARIANTS, Orchestrator
from serviceline.api import app
from serviceline.fsm import FSM, SlotTaken
from serviceline.llm import AnthropicLLM, MockLLM
from serviceline.telemetry import JsonFormatter, stage
from serviceline.tenants import TENANTS
from serviceline.voice.providers import FakeSTT, FakeTTS
from serviceline.voice.session import VoiceSession

CALL = ["Hi, my AC stopped cooling.", "85004", "It's Sam Rivera", "602-555-0142", "tomorrow morning", "Yes, that works."]
SECRETS = ["Sam Rivera", "602-555-0142", "85004", "my AC stopped cooling"]


def _orch(llm=None):
    fsm = FSM(TENANTS, seed=1)
    return Orchestrator(fsm, llm or MockLLM(latency_ms=0), TENANTS, VARIANTS["baseline"]), fsm


async def _book_call(orch):
    state, _ = await orch.start("demo_hvac")
    for t in CALL:
        await orch.handle_turn(state, t)
    return state


def _by_name(spans, name):
    return [s for s in spans.get_finished_spans() if s.name == name]


def _sample(name, labels=None):
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


# ------------------------------------------------------------- span structure
async def test_every_turn_is_a_trace_with_stage_children(spans):
    orch, _ = _orch()
    state = await _book_call(orch)
    turns = _by_name(spans, "call.turn")
    assert len(turns) == len(CALL)
    first = turns[0]
    kids = {s.name for s in spans.get_finished_spans() if s.parent and s.parent.span_id == first.context.span_id}
    assert {"llm.extract", "agent.decide", "llm.phrase"} <= kids
    assert first.attributes["call.id"] == state.call_id
    assert first.attributes["tenant.id"] == "demo_hvac" and first.attributes["turn.index"] == 1


async def test_offer_and_booking_turns_show_scheduler_hold_and_book(spans):
    orch, _ = _orch()
    await _book_call(orch)
    offer_turn, book_turn = _by_name(spans, "call.turn")[-2:]
    ids = {s.context.span_id: s for s in spans.get_finished_spans()}

    def descendants(root):
        return {s.name for s in ids.values() if _is_under(s, root, ids)}

    assert {"scheduler.next_slot", "fsm.find_slots", "fsm.hold"} <= descendants(offer_turn)
    assert "fsm.book" in descendants(book_turn)
    assert book_turn.attributes["call.outcome"] == "booked"
    sched = _by_name(spans, "scheduler.next_slot")[0]
    assert sched.attributes["found"] is True and sched.attributes["attempts"] == 1


def _is_under(span, root, ids):
    p = span.parent
    while p is not None:
        if p.span_id == root.context.span_id:
            return True
        parent = ids.get(p.span_id)
        p = parent.parent if parent else None
    return False


# ----------------------------------------------------------------- privacy
async def test_no_caller_data_in_spans_by_default(spans, monkeypatch):
    monkeypatch.delenv("SERVICELINE_TRACE_CONTENT", raising=False)
    orch, _ = _orch()
    await _book_call(orch)
    blob = json.dumps([{**dict(s.attributes), "events": [e.name for e in s.events]} for s in spans.get_finished_spans()], default=str)
    for secret in SECRETS:
        assert secret not in blob, secret
    assert "caller.text" not in blob


async def test_content_capture_is_opt_in(spans, monkeypatch):
    monkeypatch.setenv("SERVICELINE_TRACE_CONTENT", "1")
    orch, _ = _orch()
    await _book_call(orch)
    assert _by_name(spans, "call.turn")[0].attributes["caller.text"] == CALL[0]


# -------------------------------------------------- expected vs unexpected errors
async def test_losing_a_booking_race_is_flagged_but_not_an_error(spans):
    fsm = FSM(TENANTS)
    slot = (await fsm.find_slots("demo_hvac", ["ac_repair"], "tomorrow", "morning", call_id="A"))[0]
    await fsm.hold(slot, "A")
    before = _sample("serviceline_slot_conflicts_total", {"tenant": "demo_hvac", "op": "book"})
    with pytest.raises(SlotTaken):
        await fsm.book(slot, "B", "602-555-0100", "85001", ["ac_repair"], call_id="B")
    sp = _by_name(spans, "fsm.book")[-1]
    assert sp.attributes["fsm.conflict"] is True and sp.status.status_code != StatusCode.ERROR
    assert _sample("serviceline_slot_conflicts_total", {"tenant": "demo_hvac", "op": "book"}) == before + 1


class _BoomLLM(MockLLM):
    async def extract(self, *a, **k):
        raise RuntimeError("model unavailable")


async def test_real_failures_are_marked_as_errors_with_the_exception(spans):
    orch, _ = _orch(_BoomLLM(latency_ms=0))
    state, _ = await orch.start("demo_hvac")
    with pytest.raises(RuntimeError):
        await orch.handle_turn(state, "hello")
    for name in ("llm.extract", "call.turn"):
        sp = _by_name(spans, name)[0]
        assert sp.status.status_code == StatusCode.ERROR and any(e.name == "exception" for e in sp.events), name


# ------------------------------------------------------------------ metrics
async def test_stage_and_outcome_metrics_move():
    orch, _ = _orch()
    b = _sample("serviceline_stage_seconds_count", {"stage": "llm.extract"})
    fin = _sample("serviceline_calls_finished_total", {"tenant": "demo_hvac", "outcome": "booked"})
    started = _sample("serviceline_calls_started_total", {"tenant": "demo_hvac"})
    await _book_call(orch)
    assert _sample("serviceline_stage_seconds_count", {"stage": "llm.extract"}) == b + len(CALL)
    assert _sample("serviceline_calls_finished_total", {"tenant": "demo_hvac", "outcome": "booked"}) == fin + 1
    assert _sample("serviceline_calls_started_total", {"tenant": "demo_hvac"}) == started + 1


async def test_metrics_endpoint_and_health_probes():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        assert (await c.get("/healthz")).json()["ok"]
        assert (await c.get("/readyz")).json()["ready"]
        text = (await c.get("/metrics/")).text
    for name in ("serviceline_stage_seconds_bucket", "serviceline_slot_conflicts_total", "serviceline_calls_finished_total"):
        assert name in text


async def test_http_request_and_agent_turn_share_one_trace(spans):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        cid = (await c.post("/v1/calls", json={"tenant_id": "demo_hvac"})).json()["call_id"]
        await c.post(f"/v1/calls/{cid}/turn", json={"text": "Hi, my AC stopped cooling."})
    turn = [s for s in _by_name(spans, "call.turn") if s.attributes["call.id"] == cid][0]
    http = [s for s in spans.get_finished_spans() if s.context.trace_id == turn.context.trace_id and s.name.startswith("POST")]
    assert http, [s.name for s in spans.get_finished_spans()]
    assert not [s for s in spans.get_finished_spans() if s.name in ("http send", "http receive")]  # noise suppressed


# --------------------------------------------------------------------- logs
def test_json_logs_carry_trace_ids():
    rec = logging.LogRecord("serviceline", logging.INFO, __file__, 1, "hello %s", ("x",), None)
    rec.call_id = "abc"
    outside = json.loads(JsonFormatter().format(rec))
    assert outside["msg"] == "hello x" and outside["call_id"] == "abc" and "trace_id" not in outside
    with stage("log.test") as span:
        inside = json.loads(JsonFormatter().format(rec))
        assert inside["trace_id"] == f"{span.get_span_context().trace_id:032x}"


# ---------------------------------------------------------- LLM token usage
class _Client:
    def __init__(self): self.messages = SimpleNamespace(create=self._create)
    async def _create(self, **kw):
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="{}")], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=321, output_tokens=45))


async def test_anthropic_calls_record_token_usage(spans):
    before = _sample("serviceline_llm_tokens_total", {"backend": "anthropic", "direction": "input"})
    await AnthropicLLM(client=_Client())._complete("sys", "user")
    sp = _by_name(spans, "llm.anthropic.request")[0]
    assert (sp.attributes["llm.tokens.input"], sp.attributes["llm.tokens.output"]) == (321, 45)
    assert _sample("serviceline_llm_tokens_total", {"backend": "anthropic", "direction": "input"}) == before + 321


# -------------------------------------------------------------------- voice
async def test_voice_call_trace_nests_call_turn_and_tts(spans):
    orch, _ = _orch()
    state, greeting = await orch.start("demo_hvac")
    import asyncio

    async def frames():
        for t in CALL:
            await asyncio.sleep(0.03)
            yield t.encode()

    async def noop(_): ...

    session = VoiceSession(orch, state, greeting, FakeSTT(), FakeTTS(), noop, noop)
    await session.run(frames())
    ids = {s.context.span_id: s for s in spans.get_finished_spans()}
    root = _by_name(spans, "voice.call")[0]
    assert root.attributes["call.outcome"] == "booked" and root.attributes["voice.turns"] == len(CALL)
    vturns = _by_name(spans, "voice.turn")
    assert len(vturns) == len(CALL) and all(_is_under(v, root, ids) for v in vturns)
    assert all(_is_under(ct, root, ids) for ct in _by_name(spans, "call.turn"))
    assert any(t.attributes.get("tts.chars") for t in _by_name(spans, "voice.tts"))
    assert "voice.stt_ms" in vturns[0].attributes and "tts.ttfb_ms" in _by_name(spans, "voice.tts")[-1].attributes
