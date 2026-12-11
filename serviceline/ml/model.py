"""A small multi-task text classifier: one encoder, one linear head.

Outputs per utterance: job types (multi-label), out-of-scope request, danger, and a 6-way caller intent. Fields that are
exact strings (ZIP, phone, name, day) stay with the deterministic extractor: a language model adds nothing there."""
from __future__ import annotations

import json
from pathlib import Path

from .data import INTENT_KEYS, JOB_KEYS

BIN_LABELS = JOB_KEYS + ["out_of_scope", "emergency"]
N_BIN, N_INTENT = len(BIN_LABELS), len(INTENT_KEYS)
MAX_LEN = 64


def pick_device():
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_module(base: str):
    import torch
    from torch import nn
    from transformers import AutoModel

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(base)
            h = self.encoder.config.hidden_size
            self.drop = nn.Dropout(0.1)
            self.head = nn.Linear(h, N_BIN + N_INTENT)

        def forward(self, input_ids, attention_mask):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)  # mean pooling
            return self.head(self.drop(pooled))

    return Net()


class Classifier:
    """Loads a trained model directory and predicts. Thread-safe enough for one call at a time (guarded by a lock)."""

    def __init__(self, directory: str | Path, device=None):
        import threading
        import torch
        from transformers import AutoTokenizer

        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        self.meta = meta
        self.danger_threshold = meta.get("danger_threshold", 0.5)  # chosen on the dev split, not the test split
        self.device = device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(d)
        self.net = build_module(meta["base"])
        self.net.load_state_dict(torch.load(d / "weights.pt", map_location="cpu"))
        self.net.to(self.device).eval()
        self._lock = threading.Lock()

    def predict(self, texts: list[str], bin_threshold: float = 0.5) -> list[dict]:
        import torch
        with self._lock, torch.no_grad():
            enc = self.tokenizer(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(self.device)
            logits = self.net(enc["input_ids"], enc["attention_mask"]).float().cpu()
        probs = torch.sigmoid(logits[:, :N_BIN])
        intent_p = torch.softmax(logits[:, N_BIN:], dim=-1)
        out = []
        for i in range(len(texts)):
            p = {k: float(probs[i, j]) for j, k in enumerate(BIN_LABELS)}
            out.append({
                "jobs": [k for k in JOB_KEYS if p[k] >= bin_threshold],
                "out_of_scope": p["out_of_scope"] >= bin_threshold,
                "emergency": p["emergency"] >= self.danger_threshold,
                "emergency_p": p["emergency"],
                "intent": INTENT_KEYS[int(intent_p[i].argmax())],
                "intent_p": float(intent_p[i].max()),
            })
        return out
