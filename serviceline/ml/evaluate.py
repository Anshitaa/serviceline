"""Compare extractors on the same held-out utterances.

    python -m serviceline.ml.evaluate --model models/intent-v1 [--anthropic]

Systems: `keyword` (the regex/synonym extractor the agent uses today), `finetuned (model only)`, and
`keyword + model fallback` (keywords decide where they fire; the model fills in what they cannot see). `--anthropic` adds a prompted LLM on the same cases (needs a key)."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

from ..llm import MockLLM, make_llm
from ..models import CallState
from ..tenants import TENANTS
from .data import CHALLENGE, Sample, gold_extraction, load

FIELDS = ("intent", "emergency", "unsupported", "job_types")


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "false_alarms": fp, "missed": fn}


def score(rows: list[Sample], preds: list[dict]) -> dict:
    gold = [gold_extraction(s) for s in rows]
    m: dict = {"n": len(rows)}
    m["intent_accuracy"] = round(sum(p["intent"] == g["intent"] for p, g in zip(preds, gold)) / len(rows), 3)
    for f in ("emergency", "unsupported"):
        tp = sum(p[f] and g[f] for p, g in zip(preds, gold))
        fp = sum(p[f] and not g[f] for p, g in zip(preds, gold))
        fn = sum((not p[f]) and g[f] for p, g in zip(preds, gold))
        m[f] = prf(tp, fp, fn)
    # job types are only scored where the agent would get as far as using them (danger calls are transferred first)
    use = [(p, g) for p, g in zip(preds, gold) if not g["emergency"]]
    m["job_types_exact"] = round(sum(sorted(p["job_types"]) == g["job_types"] for p, g in use) / max(len(use), 1), 3)
    m["all_fields_exact"] = round(sum(
        p["intent"] == g["intent"] and p["emergency"] == g["emergency"] and p["unsupported"] == g["unsupported"]
        and (g["emergency"] or sorted(p["job_types"]) == g["job_types"]) for p, g in zip(preds, gold)) / len(rows), 3)
    return m


async def run_system(llm, rows: list[Sample]) -> tuple[list[dict], list[float]]:
    preds, ms = [], []
    for s in rows:
        st = CallState(call_id="eval", tenant_id=s.tenant, variant="baseline")
        t0 = time.perf_counter()
        e = await llm.extract(TENANTS[s.tenant], st, s.text)
        ms.append((time.perf_counter() - t0) * 1000)
        preds.append({"intent": e.intent, "emergency": e.emergency, "unsupported": e.unsupported, "job_types": list(e.job_types)})
    return preds, ms


def by_kind(rows, preds) -> dict:
    out = {}
    for kind in sorted({s.kind for s in rows}):
        idx = [i for i, s in enumerate(rows) if s.kind == kind]
        if len(idx) >= 3:
            out[kind] = score([rows[i] for i in idx], [preds[i] for i in idx])["all_fields_exact"]
    return out


async def main_async(a) -> dict:
    data_dir = Path(a.data_dir)
    sets = {"test": load(data_dir, "test"), "challenge": CHALLENGE}
    systems = {"keyword": MockLLM(latency_ms=0)}
    if a.model:
        from .finetuned_llm import FineTunedLLM
        systems["finetuned (model only)"] = FineTunedLLM(a.model, mode="model", latency_ms=0)
        systems["keyword + model fallback"] = FineTunedLLM(a.model, mode="fallback", latency_ms=0)
    if a.anthropic:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("--anthropic needs ANTHROPIC_API_KEY")
        systems["prompted LLM"] = make_llm("anthropic")
    report: dict = {"systems": {}, "n": {k: len(v) for k, v in sets.items()}}
    for name, llm in systems.items():
        report["systems"][name] = {}
        for set_name, rows in sets.items():
            preds, ms = await run_system(llm, rows)
            r = score(rows, preds)
            r["by_kind"] = by_kind(rows, preds)
            r["latency_ms_p50"] = round(statistics.median(ms), 2)
            r["latency_ms_p95"] = round(sorted(ms)[int(0.95 * (len(ms) - 1))], 2)
            report["systems"][name][set_name] = r
    return report


def print_table(rep: dict) -> None:
    for set_name in rep["n"]:
        print(f"\n== {set_name} (n={rep['n'][set_name]})")
        print(f"{'system':28} {'all fields':>10} {'intent':>7} {'job types':>9} {'danger R':>9} {'danger FA':>9} {'oos R':>6} {'oos FA':>7} {'p50 ms':>7}")
        for name, per in rep["systems"].items():
            r = per[set_name]
            print(f"{name:28} {r['all_fields_exact']:>10} {r['intent_accuracy']:>7} {r['job_types_exact']:>9} "
                  f"{r['emergency']['recall']:>9} {r['emergency']['false_alarms']:>9} {r['unsupported']['recall']:>6} "
                  f"{r['unsupported']['false_alarms']:>7} {r['latency_ms_p50']:>7}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/intent-v1")
    ap.add_argument("--data-dir", default="data/ml")
    ap.add_argument("--anthropic", action="store_true")
    ap.add_argument("--out", default="reports/finetune_eval.json")
    a = ap.parse_args()
    rep = asyncio.run(main_async(a))
    print_table(rep)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
