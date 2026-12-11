"""Read-side views over an eval run (runs/latest.json) for the dashboard.

A full run holds every call's transcript, which is megabytes. The dashboard gets a compact view
(summaries, a kind x tenant accuracy matrix, latency histograms) and pulls individual failed calls on demand.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
_cache: dict[str, tuple[float, dict]] = {}


def load_latest(runs_dir: Path = RUNS_DIR) -> dict | None:
    f = runs_dir / "latest.json"
    if not f.exists():
        return None
    key, mtime = str(f), f.stat().st_mtime
    if key not in _cache or _cache[key][0] != mtime:
        _cache[key] = (mtime, json.loads(f.read_text()))
    return _cache[key][1]


def histogram(values: list[float], bins: int = 24) -> dict:
    """Equal-width bins from 0 to just past the 99th percentile; the long tail goes in the last bin."""
    if not values:
        return {"edges": [0.0, 1.0], "counts": [0]}
    xs = sorted(values)
    top = xs[min(len(xs) - 1, int(len(xs) * 0.99))] * 1.05 or 1.0
    width = top / bins
    counts = [0] * bins
    for v in values:
        counts[min(bins - 1, int(v / width))] += 1
    return {"edges": [round(i * width, 2) for i in range(bins + 1)], "counts": counts}


def dashboard_view(run: dict) -> dict:
    variants = {}
    for name, v in run["variants"].items():
        cells: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        lat: list[float] = []
        for r in v["results"]:
            c = cells[r["kind"]][r["tenant_id"]]
            c[0] += bool(r["success"])
            c[1] += 1
            lat.extend(r["latencies_ms"])
        matrix = {k: {t: {"calls": n, "accuracy": round(ok / n, 4)} for t, (ok, n) in sorted(row.items())}
                  for k, row in sorted(cells.items())}
        variants[name] = {"config": v["variant"], "summary": v["summary"], "matrix": matrix,
                          "latency_hist": histogram(lat)}
    return {"meta": run["meta"], "comparison": run["comparison"], "variants": variants}


def failed_calls(run: dict, variant: str, kind: str | None = None, limit: int = 50) -> list[dict]:
    out = []
    for r in run["variants"][variant]["results"]:
        if r["success"] or (kind and r["kind"] != kind):
            continue
        out.append({k: r[k] for k in ("scenario_id", "kind", "tenant_id", "expected", "outcome", "violations",
                                      "turns", "transcript")})
        if len(out) >= limit:
            break
    return out
