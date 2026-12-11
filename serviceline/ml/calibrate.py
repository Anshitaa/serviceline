"""Pick the danger-flag threshold on the dev split (never the test split).

Recall is weighted four times as heavily as precision (F-beta with beta=2): a missed danger call is much worse than an
unnecessary transfer to a human. The chosen value is written into the model's meta.json."""
from __future__ import annotations

import json
from pathlib import Path

from .data import load
from .model import Classifier

CANDIDATES = (0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05)


def f_beta(tp: int, fp: int, fn: int, beta: float = 2.0) -> float:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return (1 + beta**2) * p * r / (beta**2 * p + r) if p + r else 0.0


def calibrate(model_dir: str, data_dir: str = "data/ml") -> dict:
    clf = Classifier(model_dir)
    dev = load(Path(data_dir), "dev")
    probs = [p["emergency_p"] for p in clf.predict([s.text for s in dev])]
    best = (-1.0, 0.5)
    table = []
    for thr in CANDIDATES:
        tp = sum(p >= thr and s.emergency for p, s in zip(probs, dev))
        fp = sum(p >= thr and not s.emergency for p, s in zip(probs, dev))
        fn = sum(p < thr and s.emergency for p, s in zip(probs, dev))
        sc = f_beta(tp, fp, fn)
        table.append({"threshold": thr, "recall": round(tp / max(tp + fn, 1), 3), "false_alarms": fp, "f2": round(sc, 3)})
        if sc > best[0]:
            best = (sc, thr)
    meta_path = Path(model_dir) / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["danger_threshold"], meta["danger_calibration_dev"] = best[1], table
    meta_path.write_text(json.dumps(meta))
    return {"threshold": best[1], "table": table}


if __name__ == "__main__":
    import sys
    r = calibrate(sys.argv[1] if len(sys.argv) > 1 else "models/intent-v1")
    for row in r["table"]:
        print(row)
    print("chosen", r["threshold"])
