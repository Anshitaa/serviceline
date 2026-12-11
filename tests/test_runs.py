import asyncio

import httpx

from serviceline import runs
from serviceline.api import app
from serviceline.harness import compare, run_variant
from serviceline.agents import VARIANTS
from serviceline.llm import MockLLM
from serviceline.simulator import build_scenarios
from serviceline.tenants import TENANTS


async def _arun(n=90):
    sc = build_scenarios(TENANTS, n, seed=4)
    vs = {v: await run_variant(VARIANTS[v], sc, MockLLM(latency_ms=1), concurrency=30, utilization=0.0, seed=1)
          for v in ("baseline", "no_guardrails")}
    return {"meta": {"calls": n}, "variants": vs, "comparison": compare(vs)}


def _run(n=90):
    return asyncio.run(_arun(n))


def test_histogram():
    h = runs.histogram([1, 2, 3, 100], bins=4)
    assert sum(h["counts"]) == 4 and len(h["edges"]) == 5
    assert runs.histogram([])["counts"] == [0]
    assert sum(runs.histogram([0, 0, 0])["counts"]) == 3  # all-zero latencies must not divide by zero


def test_dashboard_view_matrix_matches_results():
    run = _run()
    view = runs.dashboard_view(run)
    for name, v in view["variants"].items():
        total = sum(c["calls"] for row in v["matrix"].values() for c in row.values())
        assert total == run["variants"][name]["summary"]["calls"]
        assert sum(v["latency_hist"]["counts"]) == sum(len(r["latencies_ms"]) for r in run["variants"][name]["results"])
    bad = view["variants"]["no_guardrails"]["matrix"]
    assert min(c["accuracy"] for row in bad.values() for c in row.values()) < 1.0
    assert all(c["accuracy"] == 1.0 for row in view["variants"]["baseline"]["matrix"].values() for c in row.values())


def test_failed_calls_filters():
    run = _run()
    assert runs.failed_calls(run, "baseline") == []
    fails = runs.failed_calls(run, "no_guardrails", limit=5)
    assert 0 < len(fails) <= 5 and all(f["transcript"] for f in fails)
    kind = fails[0]["kind"]
    assert all(f["kind"] == kind for f in runs.failed_calls(run, "no_guardrails", kind=kind))


async def test_run_endpoints(monkeypatch):
    run = await _arun(60)
    import serviceline.api as api
    monkeypatch.setattr(api, "load_latest", lambda: run)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        v = (await c.get("/v1/runs/latest/view")).json()
        assert set(v["variants"]) == {"baseline", "no_guardrails"} and "results" not in v["variants"]["baseline"]
        f = (await c.get("/v1/runs/latest/failures", params={"variant": "no_guardrails", "limit": 3})).json()
        assert 0 < len(f) <= 3
        assert (await c.get("/v1/runs/latest/failures", params={"variant": "nope"})).status_code == 404


async def test_no_run_gives_404(monkeypatch):
    import serviceline.api as api
    monkeypatch.setattr(api, "load_latest", lambda: None)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        assert (await c.get("/v1/runs/latest/view")).status_code == 404
