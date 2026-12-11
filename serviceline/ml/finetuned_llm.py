"""Plug the fine-tuned classifier into the agent as the extractor.

Only the fuzzy-language fields come from the model (job types, out-of-scope, danger, intent). ZIP, phone, name and day/time
keep the deterministic extractor, which is exact where a model would only be approximately right.

The default `fallback` mode keeps keywords in charge wherever they fire. A model trained on ~150 hand-written phrasings was
measurably worse than keywords on plain, common wording (see README), and it is only a clear win where keywords are blind."""
from __future__ import annotations

import asyncio
import time

from ..llm import MockLLM
from ..models import CallState, Extraction, Tenant


INTENT_CONFIDENCE = 0.95   # fallback mode: the model's intent only counts when it is this sure
FALLBACK_DANGER = 0.8     # fallback mode: precision-leaning, the keyword list already covers the explicit cases


def apply_prediction(tenant: Tenant, ext: Extraction, pred: dict, mode: str = "fallback") -> Extraction:
    """Combine the deterministic extraction `ext` with the classifier's prediction.

    mode "model":    the classifier decides job types, out-of-scope, danger and intent.
    mode "fallback": keywords decide wherever they fire; the model fills in only what they cannot see, which is
                     keyword-free danger and out-of-scope requests, a second job type, and intent the keywords miss."""
    mine = [j for j in pred["jobs"] if j in tenant.job_types]
    foreign = [j for j in pred["jobs"] if j not in tenant.job_types]
    model_unsupported = bool(pred["out_of_scope"] or (not mine and foreign))
    if mode == "model":
        ext.job_types, ext.unsupported = mine, model_unsupported
        ext.emergency, ext.intent = bool(pred["emergency"]), pred["intent"]
        return ext
    ext.job_types = sorted(set(ext.job_types) | set(mine))
    ext.unsupported = False if ext.job_types else (ext.unsupported or model_unsupported)
    ext.emergency = bool(ext.emergency or pred["emergency_p"] >= FALLBACK_DANGER)
    if ext.intent == "none" and pred["intent_p"] >= INTENT_CONFIDENCE:
        ext.intent = pred["intent"]
    return ext


class FineTunedLLM(MockLLM):
    """Same behaviour as the mock model for everything but extraction's fuzzy fields (and speech is still templated)."""

    name = "finetuned"

    def __init__(self, model_dir: str, mode: str = "fallback", **kw):
        super().__init__(**kw)
        from .model import Classifier
        self.clf = Classifier(model_dir)
        self.mode = mode
        self.inference_ms: list[float] = []

    async def extract(self, tenant: Tenant, state: CallState, user_text: str) -> Extraction:
        ext = await super().extract(tenant, state, user_text)
        t0 = time.perf_counter()
        pred = (await asyncio.to_thread(self.clf.predict, [user_text]))[0]
        self.inference_ms.append((time.perf_counter() - t0) * 1000)
        return apply_prediction(tenant, ext, pred, self.mode)
