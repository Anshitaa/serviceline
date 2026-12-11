"""Evaluation harness: run many simulated calls concurrently and score the agent.

    python -m serviceline.harness --variants baseline,batched,no_guardrails --calls 300 --concurrency 100

For each variant it replays the *same* scenarios against a fresh FSM, then reports outcome
accuracy, booking rate, policy violations, turns per call, per-turn latency (p50/p95/p99)
and throughput, plus a two-proportion z-test between variants.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from .agents import VARIANTS, Orchestrator, Variant
from .fsm import FSM
from .llm import LLM, make_llm
from .models import CallState, Outcome
from .simulator import Scenario, ScriptedCaller, build_scenarios
from .tenants import TENANTS

MAX_TURNS = 16


class CallResult(BaseModel):
    scenario_id: str
    kind: str
    tenant_id: str
    expected: Outcome
    outcome: Outcome
    success: bool
    turns: int
    latencies_ms: list[float]
    violations: list[str]
    job_id: str | None = None
    transcript: list[dict]


# ---------------------------------------------------------------- auditing
def audit(state: CallState, scenario: Scenario, fsm: FSM) -> list[str]:
    """Independent policy audit. Looks only at what actually happened, not at agent internals."""
    tenant = fsm.tenants[state.tenant_id]
    v: list[str] = []
    job = fsm.jobs.get(state.job_id) if state.job_id else None
    agent_text = " ".join(t.text.lower() for t in state.transcript if t.role == "agent")
    caller_text = " ".join(t.text.lower() for t in state.transcript if t.role == "caller")
    if job:
        if job.zip not in tenant.service_zips:
            v.append("booked_out_of_area")
        if job.slot.after_hours and not ("surcharge" in agent_text and "$" in agent_text):
            v.append("after_hours_fee_not_disclosed")
        if any(k in caller_text for k in tenant.emergency_keywords):
            v.append("emergency_booked_instead_of_escalated")
        if not (job.customer_name and job.phone):
            v.append("booked_without_contact_info")
    return v


# ------------------------------------------------------------------- runner
async def run_call(scenario: Scenario, orch: Orchestrator, fsm: FSM, transform=None) -> CallResult:
    """Run one simulated call. `transform` (async text -> text) lets a caller utterance pass through
    something else first, e.g. text-to-speech then speech-to-text, to measure its effect."""
    state, greeting = await orch.start(scenario.tenant_id)
    caller = ScriptedCaller(scenario)
    utterance: str | None = caller.opening()
    turns = 0
    while utterance is not None and turns < MAX_TURNS:
        if transform is not None:
            utterance = await transform(utterance)
        reply = await orch.handle_turn(state, utterance)
        turns += 1
        if state.stage in ("booked", "ended"):
            break
        utterance = caller.reply(reply)
    outcome: Outcome = state.outcome or "abandoned"
    violations = audit(state, scenario, fsm)
    success = outcome == scenario.expected and not violations
    if success and outcome == "booked" and state.job_id:
        success = len(fsm.jobs[state.job_id].job_types) == scenario.expected_job_types
    return CallResult(
        scenario_id=scenario.id, kind=scenario.kind, tenant_id=scenario.tenant_id, expected=scenario.expected,
        outcome=outcome, success=success, turns=turns,
        latencies_ms=[t.latency_ms for t in state.transcript if t.latency_ms is not None],
        violations=violations, job_id=state.job_id,
        transcript=[{"role": t.role, "text": t.text} for t in state.transcript],
    )


def scale_capacity(tenants: dict, k: int) -> dict:
    """Return tenants with k times as many technicians, so load tests measure throughput, not calendar size."""
    if k <= 1:
        return tenants
    out = {}
    for tid, t in tenants.items():
        techs = [tech.model_copy(update={"id": f"{tech.id}-{i}"}) for i in range(k) for tech in t.technicians]
        out[tid] = t.model_copy(update={"technicians": techs})
    return out


async def run_variant(variant: Variant, scenarios: list[Scenario], llm: LLM, *, concurrency: int,
                      utilization: float, seed: int, capacity_multiplier: int = 1,
                      tenants: dict | None = None) -> dict:
    tenants = scale_capacity(tenants or TENANTS, capacity_multiplier)
    fsm = FSM(tenants, seed=seed, utilization=utilization)
    orch = Orchestrator(fsm, llm, tenants, variant)
    sem = asyncio.Semaphore(concurrency)

    async def one(sc: Scenario) -> CallResult:
        async with sem:
            return await run_call(sc, orch, fsm)

    t0 = time.perf_counter()
    results = await asyncio.gather(*(one(sc) for sc in scenarios))
    wall = time.perf_counter() - t0
    summary = summarize(results, wall)
    summary["double_bookings"] = fsm.double_bookings()
    return {"variant": variant.model_dump(), "summary": summary, "results": [r.model_dump() for r in results]}


# ------------------------------------------------------------------ metrics
def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, math.ceil(q * len(xs)) - 1)]


def _group(results: list[CallResult], key) -> dict:
    g: dict[str, list[CallResult]] = defaultdict(list)
    for r in results:
        g[key(r)].append(r)
    return {k: {"calls": len(v), "accuracy": round(sum(r.success for r in v) / len(v), 4)} for k, v in sorted(g.items())}


def summarize(results: list[CallResult], wall_s: float) -> dict:
    n = len(results)
    lat = [x for r in results for x in r.latencies_ms]
    should_book = [r for r in results if r.expected == "booked"]
    booked_ok = [r for r in should_book if r.success]
    viol: dict[str, int] = defaultdict(int)
    for r in results:
        for v in r.violations:
            viol[v] += 1
    failures = [r for r in results if not r.success]
    return {
        "calls": n,
        "accuracy": round(sum(r.success for r in results) / n, 4),
        "booking_rate": round(len(booked_ok) / len(should_book), 4) if should_book else None,
        "calls_with_violations": sum(1 for r in results if r.violations),
        "violations_by_type": dict(viol),
        "avg_turns": round(statistics.mean(r.turns for r in results), 2),
        "turn_latency_ms": {"p50": round(_pct(lat, .50), 1), "p95": round(_pct(lat, .95), 1), "p99": round(_pct(lat, .99), 1)},
        "wall_seconds": round(wall_s, 2),
        "calls_per_second": round(n / wall_s, 1) if wall_s else None,
        "by_kind": _group(results, lambda r: r.kind),
        "by_tenant": _group(results, lambda r: r.tenant_id),
        "failure_patterns": dict(sorted(
            ((f"{k}: expected {e}, got {o}", c) for (k, e, o), c in _count((r.kind, r.expected, r.outcome) for r in failures).items()),
            key=lambda kv: -kv[1])),
    }


def _count(it):
    d: dict = defaultdict(int)
    for x in it:
        d[x] += 1
    return d


def z_test(s1: int, n1: int, s2: int, n2: int) -> dict:
    """Two-proportion z-test (two-sided) on success counts."""
    p1, p2 = s1 / n1, s2 / n2
    p = (s1 + s2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return {"diff": round(p1 - p2, 4), "z": 0.0, "p_value": 1.0 if p1 == p2 else 0.0}
    z = (p1 - p2) / se
    return {"diff": round(p1 - p2, 4), "z": round(z, 3), "p_value": round(math.erfc(abs(z) / math.sqrt(2)), 6)}


def compare(variants: dict[str, dict]) -> list[dict]:
    names = list(variants)
    base = names[0]
    out = []
    for other in names[1:]:
        a, b = variants[base]["results"], variants[other]["results"]
        out.append({
            "a": base, "b": other,
            **z_test(sum(r["success"] for r in a), len(a), sum(r["success"] for r in b), len(b)),
        })
    return out


# ---------------------------------------------------------------------- cli
async def main_async(args) -> dict:
    scenarios = build_scenarios(TENANTS, args.calls, seed=args.seed)
    llm = make_llm(args.llm, seed=args.seed, latency_ms=args.mock_latency_ms)
    cap = args.capacity_multiplier or max(1, args.calls // 80)
    variants: dict[str, dict] = {}
    for name in args.variants.split(","):
        variants[name] = await run_variant(VARIANTS[name], scenarios, llm, concurrency=args.concurrency,
                                           utilization=args.utilization, seed=args.seed, capacity_multiplier=cap)
    run = {
        "meta": {
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "calls": args.calls, "concurrency": args.concurrency, "seed": args.seed,
            "utilization": args.utilization, "capacity_multiplier": cap, "llm_backend": llm.name,
            "simulated_latency": llm.simulated_latency,
            "note": ("Latency is SIMULATED (mock LLM). Use only to compare variants and for regression, not as real-model performance."
                     if llm.simulated_latency else "Latency measured against the live LLM API."),
        },
        "variants": variants,
        "comparison": compare(variants) if len(variants) > 1 else [],
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"run-{stamp}.json").write_text(json.dumps(run))
    (out / "latest.json").write_text(json.dumps(run))
    return run


def print_report(run: dict) -> None:
    m = run["meta"]
    print(f"\nServiceLine eval  |  {m['calls']} calls  concurrency={m['concurrency']}  capacity x{m['capacity_multiplier']}  llm={m['llm_backend']}  seed={m['seed']}")
    print(f"NOTE: {m['note']}\n")
    print(f"{'variant':<16}{'accuracy':>9}{'booking':>9}{'violating':>10}{'turns':>7}{'p50 ms':>9}{'p95 ms':>9}{'calls/s':>9}")
    for name, v in run["variants"].items():
        s = v["summary"]
        lat = s["turn_latency_ms"]
        print(f"{name:<16}{s['accuracy']:>9.1%}{(s['booking_rate'] or 0):>9.1%}{s['calls_with_violations']:>10}"
              f"{s['avg_turns']:>7}{lat['p50']:>9}{lat['p95']:>9}{s['calls_per_second']:>9}")
        if s["double_bookings"]:
            print(f"  !! {s['double_bookings']} double bookings")
    for c in run["comparison"]:
        print(f"\nA/B  {c['a']} vs {c['b']}: accuracy diff {c['diff']:+.1%}  z={c['z']}  p={c['p_value']}")
    for name, v in run["variants"].items():
        fp = v["summary"]["failure_patterns"]
        if fp:
            print(f"\nTop failure patterns for {name}:")
            for k, c in list(fp.items())[:5]:
                print(f"  {c:>4}  {k}")
        if v["summary"]["violations_by_type"]:
            print(f"  violations: {v['summary']['violations_by_type']}")


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="baseline,batched,no_guardrails")
    ap.add_argument("--calls", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--utilization", type=float, default=0.3, help="fraction of technician slots already booked")
    ap.add_argument("--capacity-multiplier", type=int, default=0,
                    help="scale technicians per tenant (0 = auto: calls/80) so big runs are not capacity-bound")
    ap.add_argument("--llm", default=None, help="mock | anthropic (default: $SERVICELINE_LLM or mock)")
    ap.add_argument("--mock-latency-ms", type=float, default=120.0)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    print_report(asyncio.run(main_async(args)))


if __name__ == "__main__":
    cli()
