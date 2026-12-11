"""Fast tests that need no model or torch. The tests at the bottom run only where a trained model exists locally."""
from pathlib import Path

import pytest

from serviceline.ml import phrases
from serviceline.ml.data import CHALLENGE, JOB_KEYS, Sample, build, gold_extraction, noisy, split_phrases
from serviceline.ml.evaluate import prf, score
from serviceline.ml.finetuned_llm import apply_prediction
from serviceline.models import Extraction
from serviceline.tenants import TENANTS

HVAC, PLUMB = TENANTS["demo_hvac"], TENANTS["demo_plumbing"]


def pred(jobs=(), oos=False, emergency_p=0.0, intent="none", intent_p=1.0):
    return {"jobs": list(jobs), "out_of_scope": oos, "emergency": emergency_p >= 0.5, "emergency_p": emergency_p,
            "intent": intent, "intent_p": intent_p}


# ------------------------------------------------------------------ data hygiene
def test_every_phrase_bank_splits_into_disjoint_parts():
    banks = [*phrases.JOBS.values(), *phrases.EMERGENCY.values(), phrases.OUT_OF_SCOPE, *phrases.INTENTS.values(), phrases.FILLERS]
    for i, items in enumerate(banks):
        parts = split_phrases(items, i)
        flat = parts["train"] + parts["dev"] + parts["test"]
        assert sorted(flat) == sorted(items)  # nothing lost, nothing duplicated
        assert not set(parts["train"]) & set(parts["test"]) and not set(parts["train"]) & set(parts["dev"])


def test_test_samples_never_reuse_a_training_phrase():
    d = build(0)
    train_text = " || ".join(s.text.lower() for s in d["train"])
    leaked = 0
    for key, items in phrases.JOBS.items():
        for held_out in split_phrases(items, JOB_KEYS.index(key))["test"]:
            leaked += held_out.lower() in train_text
    assert leaked == 0


def test_challenge_set_is_disjoint_from_every_phrase_bank():
    bank = {p.lower() for items in [*phrases.JOBS.values(), *phrases.EMERGENCY.values(), *phrases.INTENTS.values(),
                                    phrases.OUT_OF_SCOPE, phrases.FILLERS] for p in items}
    assert not [c.text for c in CHALLENGE if c.text.lower() in bank]
    assert len(CHALLENGE) >= 40


def test_build_is_deterministic_and_noise_changes_text_only_slightly():
    a, b = build(3), build(3)
    assert [s.text for s in a["test"]] == [s.text for s in b["test"]]
    import random
    out = noisy("the furnace is not working at all", random.Random(1))
    assert out and abs(len(out) - 33) < 12


# ------------------------------------------------------------------ labels
def test_gold_depends_on_which_business_was_called():
    s = Sample("my sink is leaking", "demo_hvac", ["leak_repair"])
    assert gold_extraction(s) == {"job_types": [], "unsupported": True, "emergency": False, "intent": "none"}
    s = Sample("my sink is leaking", "demo_plumbing", ["leak_repair"])
    assert gold_extraction(s)["job_types"] == ["leak_repair"] and not gold_extraction(s)["unsupported"]
    s = Sample("fix my fence", "demo_hvac", [], oos=True)
    assert gold_extraction(s)["unsupported"]


def test_danger_samples_are_matched_to_the_business_called():
    for s in build(0)["train"]:
        if s.kind == "emergency":
            assert s.tenant in phrases.EMERGENCY and s.jobs == [] and s.emergency


# ------------------------------------------------------------------ scoring
def test_prf_and_score_arithmetic():
    assert prf(8, 2, 2) == {"precision": 0.8, "recall": 0.8, "f1": 0.8, "false_alarms": 2, "missed": 2}
    rows = [Sample("a", "demo_hvac", ["ac_repair"]), Sample("b", "demo_hvac", [], emergency=True)]
    good = [{"intent": "none", "emergency": False, "unsupported": False, "job_types": ["ac_repair"]},
            {"intent": "none", "emergency": True, "unsupported": False, "job_types": []}]
    assert score(rows, good)["all_fields_exact"] == 1.0
    bad = [good[0], {**good[1], "emergency": False}]  # a missed danger call
    r = score(rows, bad)
    assert r["emergency"]["missed"] == 1 and r["emergency"]["recall"] == 0.0 and r["all_fields_exact"] == 0.5


# ------------------------------------------------------------------ combining keyword and model
def kw(**k):
    return Extraction(**k)


def test_fallback_keeps_keyword_decisions_where_keywords_fire():
    ext = apply_prediction(HVAC, kw(job_types=["ac_repair"], intent="accept"), pred(jobs=["heating_repair"], oos=True, intent="reject", intent_p=0.99))
    assert ext.job_types == ["ac_repair", "heating_repair"]  # union: a second job the keywords missed is added
    assert not ext.unsupported                               # a job was found, so the request is in scope
    assert ext.intent == "accept"                            # keyword intent wins when it fired


def test_fallback_adds_what_keywords_cannot_see():
    ext = apply_prediction(HVAC, kw(), pred(emergency_p=0.8))
    assert ext.emergency                                      # keyword-free danger
    ext = apply_prediction(HVAC, kw(), pred(oos=True))
    assert ext.unsupported and not ext.job_types
    ext = apply_prediction(HVAC, kw(), pred(intent="price_question", intent_p=0.97))
    assert ext.intent == "price_question"


def test_fallback_ignores_low_confidence_intent_and_weak_danger():
    assert apply_prediction(HVAC, kw(), pred(intent="human_request", intent_p=0.6)).intent == "none"
    assert not apply_prediction(HVAC, kw(), pred(emergency_p=0.3)).emergency


def test_keyword_danger_is_never_overridden_by_the_model():
    assert apply_prediction(HVAC, kw(emergency=True), pred(emergency_p=0.0)).emergency
    assert apply_prediction(HVAC, kw(emergency=True), pred(emergency_p=0.0), mode="model").emergency is False  # model-only mode is the exception


def test_other_trades_count_as_unsupported_not_booked():
    ext = apply_prediction(HVAC, kw(), pred(jobs=["leak_repair"]))
    assert ext.unsupported and ext.job_types == []
    ext = apply_prediction(PLUMB, kw(), pred(jobs=["leak_repair"]))
    assert ext.job_types == ["leak_repair"] and not ext.unsupported


def test_model_only_mode_trusts_the_model_completely():
    ext = apply_prediction(HVAC, kw(job_types=["ac_repair"], intent="accept"), pred(jobs=[], oos=True, intent="reject"), mode="model")
    assert ext.job_types == [] and ext.unsupported and ext.intent == "reject"


# ------------------------------------------------------------------ with a real trained model (skipped elsewhere)
MODEL = Path(__file__).resolve().parent.parent / "models" / "minilm-v1"


@pytest.fixture(scope="module")
def clf():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if not (MODEL / "meta.json").exists():
        pytest.skip("no trained model: run `python -m serviceline.ml.train --base sentence-transformers/all-MiniLM-L6-v2 --lr 1e-4 --out models/minilm-v1`")
    from serviceline.ml.model import Classifier
    return Classifier(MODEL)


def test_trained_model_predicts_sensible_labels(clf):
    out = clf.predict(["I smell gas near my furnace", "yes that works for me", "can I talk to a real person"])
    assert out[0]["emergency_p"] > 0.5 and out[1]["intent"] == "accept" and out[2]["intent"] == "human_request"


async def test_finetuned_llm_books_a_normal_call(clf):
    from serviceline.agents import VARIANTS, Orchestrator
    from serviceline.fsm import FSM
    from serviceline.ml.finetuned_llm import FineTunedLLM
    fsm = FSM(TENANTS, seed=1)
    orch = Orchestrator(fsm, FineTunedLLM(str(MODEL), latency_ms=0), TENANTS, VARIANTS["baseline"])
    state, _ = await orch.start("demo_hvac")
    for t in ["Hi, my AC stopped cooling.", "85004", "It's Sam Rivera", "602-555-0142", "tomorrow morning", "Yes, that works."]:
        await orch.handle_turn(state, t)
    assert state.outcome == "booked"
