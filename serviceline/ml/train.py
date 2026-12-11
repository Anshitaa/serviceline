"""Fine-tune a small encoder on the generated data.

    python -m serviceline.ml.train --out models/intent-v1

Needs `pip install -r requirements-ml.txt`. Trains in a couple of minutes on an Apple-silicon laptop. Model selection uses
the dev split only; the test split and the challenge set are never looked at here."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from .data import INTENT_KEYS, Sample, build, save
from .model import BIN_LABELS, MAX_LEN, N_BIN, build_module, pick_device


def encode_labels(rows: list[Sample]):
    import torch
    y_bin = torch.zeros(len(rows), N_BIN)
    y_int = torch.zeros(len(rows), dtype=torch.long)
    for i, s in enumerate(rows):
        for j in s.jobs:
            y_bin[i, BIN_LABELS.index(j)] = 1
        y_bin[i, BIN_LABELS.index("out_of_scope")] = float(s.oos)
        y_bin[i, BIN_LABELS.index("emergency")] = float(s.emergency)
        y_int[i] = INTENT_KEYS.index(s.intent)
    return y_bin, y_int


def run_epoch_eval(net, tok, rows, device, batch=64):
    """Dev score: mean of intent accuracy and micro-F1 over the binary labels."""
    import torch
    net.eval()
    tp = fp = fn = correct = 0
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            enc = tok([s.text for s in chunk], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
            logits = net(enc["input_ids"], enc["attention_mask"]).float().cpu()
            yb, yi = encode_labels(chunk)
            pb = (torch.sigmoid(logits[:, :N_BIN]) >= 0.5).float()
            tp += int((pb * yb).sum()); fp += int((pb * (1 - yb)).sum()); fn += int(((1 - pb) * yb).sum())
            correct += int((logits[:, N_BIN:].argmax(-1) == yi).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    acc = correct / len(rows)
    return {"binary_micro_f1": round(f1, 4), "intent_accuracy": round(acc, 4), "score": round((f1 + acc) / 2, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="distilbert-base-uncased")
    ap.add_argument("--out", default="models/intent-v1")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-5, help="encoder learning rate")
    ap.add_argument("--head-lr", type=float, default=2e-3, help="the new output layer starts from scratch and needs a larger rate")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default="data/ml")
    a = ap.parse_args()

    import torch
    from torch import nn
    from transformers import AutoTokenizer

    random.seed(a.seed); torch.manual_seed(a.seed)
    splits = build(a.seed)
    save(splits, Path(a.data_dir))
    train, dev = splits["train"], splits["dev"]
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(a.base)
    net = build_module(a.base).to(device)
    opt = torch.optim.AdamW([{"params": net.encoder.parameters(), "lr": a.lr},
                             {"params": net.head.parameters(), "lr": a.head_lr}], weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, 1 - s / steps))
    pos_weight = torch.ones(N_BIN)
    pos_weight[BIN_LABELS.index("emergency")] = 3.0  # missing a danger call costs more than a false alarm
    bce, ce = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device)), nn.CrossEntropyLoss()

    print(f"device={device} base={a.base} train={len(train)} dev={len(dev)} epochs={a.epochs}")
    best, history, out = -1.0, [], Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        net.train()
        order = list(range(len(train)))
        random.shuffle(order)
        total = 0.0
        for i in range(0, len(order), a.batch):
            chunk = [train[j] for j in order[i:i + a.batch]]
            enc = tok([s.text for s in chunk], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
            yb, yi = encode_labels(chunk)
            logits = net(enc["input_ids"], enc["attention_mask"]).float()
            loss = bce(logits[:, :N_BIN], yb.to(device)) + ce(logits[:, N_BIN:], yi.to(device))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
            total += loss.item() * len(chunk)
        dev_m = run_epoch_eval(net, tok, dev, device)
        history.append({"epoch": ep, "train_loss": round(total / len(train), 4), **dev_m})
        print(history[-1])
        if dev_m["score"] > best:
            best = dev_m["score"]
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out / "weights.pt")
            tok.save_pretrained(out)
            (out / "meta.json").write_text(json.dumps({"base": a.base, "labels": BIN_LABELS, "intents": INTENT_KEYS,
                                                       "best_epoch": ep, "dev": dev_m, "seed": a.seed}))
    from .calibrate import calibrate
    cal = calibrate(str(out), a.data_dir)
    print(f"danger threshold {cal['threshold']} (chosen on dev by F2)")
    (out / "history.json").write_text(json.dumps({"history": history, "seconds": round(time.time() - t0, 1),
                                                  "train_samples": len(train), "device": str(device)}, indent=1))
    print(f"best dev score {best} (saved to {out}); {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
