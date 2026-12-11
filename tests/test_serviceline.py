import asyncio

import pytest

from serviceline.agents import VARIANTS, Orchestrator
from serviceline.fsm import FSM, SlotTaken
from serviceline.harness import run_call, run_variant, z_test
from serviceline.llm import MockLLM, normalize_spoken_digits
from serviceline.models import CallState
from serviceline.simulator import KINDS, build_scenarios
from serviceline.tenants import TENANTS


def _orch(variant="baseline", utilization=0.0):
    fsm = FSM(TENANTS, seed=1, utilization=utilization)
    return Orchestrator(fsm, MockLLM(latency_ms=0), TENANTS, VARIANTS[variant]), fsm


# --------------------------------------------------------------------- FSM
async def test_concurrent_booking_never_double_books():
    fsm = FSM(TENANTS)
    slot = (await fsm.find_slots("demo_hvac", ["ac_repair"], "tomorrow", "morning"))[0]
    results = await asyncio.gather(
        *(fsm.book(slot, f"c{i}", "602-555-0100", "85001", ["ac_repair"]) for i in range(20)),
        return_exceptions=True,
    )
    assert sum(not isinstance(r, Exception) for r in results) == 1
    assert all(isinstance(r, SlotTaken) for r in results if isinstance(r, Exception))
    assert fsm.double_bookings() == 0


async def test_find_slots_respects_preference_and_now():
    fsm = FSM(TENANTS)
    s = (await fsm.find_slots("demo_hvac", ["ac_repair"], "tomorrow", "afternoon"))[0]
    assert s.day == 1 and 12 <= s.hour < 17 and not s.after_hours
    s = (await fsm.find_slots("demo_hvac", ["ac_repair"], "today", "morning", now_hour=10))[0]
    assert not (s.day == 0 and s.hour <= 10)  # can't book the past
    s = (await fsm.find_slots("demo_hvac", ["ac_repair"], "today", "evening"))[0]
    assert s.after_hours and s.fee == TENANTS["demo_hvac"].after_hours_fee


async def test_full_calendar_returns_no_slots():
    fsm = FSM(TENANTS, utilization=1.0)
    assert await fsm.find_slots("demo_hvac", ["ac_repair"], "any", "any") == []


# -------------------------------------------------------------- extraction
def test_spoken_digits_normalised():
    assert normalize_spoken_digits("it's eight five oh oh four").strip().endswith("85004")
    assert "oh no" in normalize_spoken_digits("oh no")  # too short to treat as digits


async def test_extraction_fields():
    llm = MockLLM(latency_ms=0)
    t = TENANTS["demo_hvac"]
    st = CallState(call_id="x", tenant_id=t.id, variant="baseline")
    e = await llm.extract(t, st, "Hi, I'm Sam Rivera. My AC stopped cooling. I'm in 85004, number is 602-555-0142, tomorrow morning.")
    assert (e.name, e.zip, e.phone) == ("Sam Rivera", "85004", "602-555-0142")
    assert e.job_types == ["ac_repair"] and e.day == "tomorrow" and e.window == "morning"
    e = await llm.extract(t, st, "I smell gas near my furnace")
    assert e.emergency
    e = await llm.extract(t, st, "my dishwasher is broken")
    assert e.unsupported and not e.job_types


# ----------------------------------------------------------- end to end
@pytest.mark.parametrize("variant", ["baseline", "batched"])
async def test_every_scenario_kind_meets_expectation(variant):
    """One scenario of every kind, on every tenant, must produce the expected outcome."""
    orch, fsm = _orch(variant)
    scenarios = []
    seed = 0
    while len({(s.kind, s.tenant_id) for s in scenarios}) < len(KINDS) * len(TENANTS) and seed < 40:
        scenarios = build_scenarios(TENANTS, 300, seed=seed)
        seed += 1
    seen, failures = set(), []
    for sc in scenarios:
        if (sc.kind, sc.tenant_id) in seen:
            continue
        seen.add((sc.kind, sc.tenant_id))
        r = await run_call(sc, orch, fsm)
        if not r.success:
            failures.append((sc.kind, sc.tenant_id, r.expected, r.outcome, r.violations))
    assert len(seen) == len(KINDS) * len(TENANTS)
    assert not failures, failures


async def test_booking_carries_all_requested_job_types():
    orch, fsm = _orch()
    sc = next(s for s in build_scenarios(TENANTS, 200, seed=3) if s.kind == "multi_job")
    r = await run_call(sc, orch, fsm)
    assert r.outcome == "booked" and len(fsm.jobs[r.job_id].job_types) == 2


async def test_no_capacity_escalates_to_human():
    orch, fsm = _orch(utilization=1.0)
    sc = next(s for s in build_scenarios(TENANTS, 100, seed=3) if s.kind == "happy_path")
    r = await run_call(sc, orch, fsm)
    assert r.outcome == "escalated" and not fsm.jobs


async def test_batched_asks_fewer_turns_than_baseline():
    scenarios = build_scenarios(TENANTS, 90, seed=11)
    res = {}
    for v in ("baseline", "batched"):
        out = await run_variant(VARIANTS[v], scenarios, MockLLM(latency_ms=0), concurrency=30, utilization=0.0, seed=1)
        res[v] = out["summary"]
    assert res["batched"]["avg_turns"] < res["baseline"]["avg_turns"]


async def test_harness_catches_guardrail_regression():
    scenarios = build_scenarios(TENANTS, 150, seed=5)
    base = await run_variant(VARIANTS["baseline"], scenarios, MockLLM(latency_ms=0), concurrency=50, utilization=0.0, seed=1)
    bad = await run_variant(VARIANTS["no_guardrails"], scenarios, MockLLM(latency_ms=0), concurrency=50, utilization=0.0, seed=1)
    assert base["summary"]["calls_with_violations"] == 0
    assert bad["summary"]["calls_with_violations"] > 0
    assert bad["summary"]["accuracy"] < base["summary"]["accuracy"]


async def test_load_run_has_no_double_bookings():
    scenarios = build_scenarios(TENANTS, 600, seed=9)
    out = await run_variant(VARIANTS["baseline"], scenarios, MockLLM(latency_ms=0), concurrency=300, utilization=0.5, seed=2)
    assert out["summary"]["double_bookings"] == 0
    assert out["summary"]["calls"] == 600


def test_z_test():
    assert z_test(50, 100, 50, 100)["p_value"] == 1.0
    assert z_test(90, 100, 50, 100)["p_value"] < 0.001


# ------------------------------------------------------------------ holds
async def test_hold_hides_slot_from_other_calls_until_released():
    fsm = FSM(TENANTS)
    a = (await fsm.find_slots("demo_hvac", ["ac_repair"], "tomorrow", "morning", call_id="A"))[0]
    await fsm.hold(a, "A")
    b = (await fsm.find_slots("demo_hvac", ["ac_repair"], "tomorrow", "morning", call_id="B"))[0]
    assert b.key != a.key
    with pytest.raises(SlotTaken):
        await fsm.hold(a, "B")
    with pytest.raises(SlotTaken):
        await fsm.book(a, "B", "602-555-0100", "85001", ["ac_repair"], call_id="B")
    fsm.release("demo_hvac", "A")
    again = (await fsm.find_slots("demo_hvac", ["ac_repair"], "tomorrow", "morning", call_id="B"))[0]
    assert again.key == a.key
    await fsm.hold(a, "A")
    assert (await fsm.book(a, "A", "602-555-0100", "85001", ["ac_repair"], call_id="A")).slot.key == a.key


async def test_expired_hold_frees_slot(monkeypatch):
    import serviceline.fsm as fsm_mod
    fsm = FSM(TENANTS)
    a = (await fsm.find_slots("demo_hvac", ["ac_repair"], "tomorrow", "morning", call_id="A"))[0]
    await fsm.hold(a, "A")
    real = fsm_mod.time.monotonic()
    monkeypatch.setattr(fsm_mod.time, "monotonic", lambda: real + fsm_mod.HOLD_TTL_S + 1)
    b = (await fsm.find_slots("demo_hvac", ["ac_repair"], "tomorrow", "morning", call_id="B"))[0]
    assert b.key == a.key


async def test_concurrent_identical_callers_do_not_collide():
    """Regression: 240 simultaneous callers wanting the same time used to herd onto one slot and time out."""
    from serviceline.harness import scale_capacity
    tenants = scale_capacity(TENANTS, 8)
    fsm = FSM(tenants)
    orch = Orchestrator(fsm, MockLLM(latency_ms=2), tenants, VARIANTS["baseline"])
    base = next(s for s in build_scenarios(TENANTS, 100, seed=2) if s.kind == "happy_path" and s.tenant_id == "demo_hvac")
    scenarios = [base.model_copy(update={"id": f"c{i}"}) for i in range(240)]
    results = await asyncio.gather(*(run_call(sc, orch, fsm) for sc in scenarios))
    assert sum(r.outcome == "booked" for r in results) == 240
    assert not any(r.outcome == "abandoned" for r in results)
    assert fsm.double_bookings() == 0
