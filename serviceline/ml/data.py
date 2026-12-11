"""Build the labelled dataset. Splitting is by *base phrasing*, not by sample: a phrase used for training never appears
in dev or test, even with a different greeting or typo, so the test set measures generalisation to wording the model has not
seen. The hand-written challenge set is never used for training or model selection."""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..tenants import TENANTS
from .phrases import EMERGENCY, FILLERS, INTENTS, JOBS, OUT_OF_SCOPE, PREFIXES, SUFFIXES

JOB_KEYS = list(JOBS)  # the nine job types across the three demo businesses
INTENT_KEYS = ["none", "accept", "reject", "decline", "price_question", "human_request"]
TENANT_IDS = list(TENANTS)

NEGATED_PREFIXES = ["it's not an emergency but ", "nothing dangerous going on, ", "no emergency or anything, ",
                    "there's no smoke or gas or anything like that, ", "don't worry, nobody is in danger, ", "it's not urgent but "]
NEG_TRAIN, NEG_TEST = NEGATED_PREFIXES[:4], NEGATED_PREFIXES[4:]


@dataclass
class Sample:
    text: str
    tenant: str                      # the business the caller phoned
    jobs: list[str] = field(default_factory=list)   # universal job keys mentioned (not yet filtered by tenant)
    oos: bool = False                # asks for work none of these businesses do
    emergency: bool = False
    intent: str = "none"
    split: str = "train"
    kind: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def gold_extraction(s: Sample) -> dict:
    """What a perfect extractor returns for this caller at this business."""
    mine = [j for j in s.jobs if j in TENANTS[s.tenant].job_types]
    foreign = [j for j in s.jobs if j not in TENANTS[s.tenant].job_types]
    return {"job_types": sorted(mine), "unsupported": bool(s.oos or (not mine and foreign)),
            "emergency": s.emergency, "intent": s.intent}


def split_phrases(items: list[str], seed: int) -> dict[str, list[str]]:
    rng = random.Random(seed)
    order = items[:]
    rng.shuffle(order)
    n = len(order)
    a, b = round(n * 0.6), round(n * 0.75)
    return {"train": order[:a], "dev": order[a:b], "test": order[b:]}


def noisy(text: str, rng: random.Random) -> str:
    """Speech-to-text style damage: no punctuation or capitals, a dropped letter, a stuttered word."""
    if rng.random() < 0.35:
        text = "".join(c for c in text.lower() if c not in ",.?!")
    words = text.split()
    if rng.random() < 0.2 and words:
        i = rng.randrange(len(words))
        w = words[i]
        if len(w) > 4:
            j = rng.randrange(1, len(w) - 1)
            words[i] = w[:j] + w[j + 1:]
    if rng.random() < 0.1 and words:
        i = rng.randrange(len(words))
        words.insert(i, words[i])
    return " ".join(words)


def _wrap(core: str, rng: random.Random) -> str:
    return noisy(rng.choice(PREFIXES) + core + rng.choice(SUFFIXES), rng)


def build(seed: int = 0, reps: dict[str, int] | None = None) -> dict[str, list[Sample]]:
    reps = {"train": 6, "dev": 3, "test": 4, **(reps or {})}
    rng = random.Random(seed)
    out: dict[str, list[Sample]] = {"train": [], "dev": [], "test": []}
    jobs = {k: split_phrases(v, seed + i) for i, (k, v) in enumerate(JOBS.items())}
    emerg = {t: split_phrases(v, seed + 100 + i) for i, (t, v) in enumerate(EMERGENCY.items())}
    oos = split_phrases(OUT_OF_SCOPE, seed + 200)
    intents = {k: split_phrases(v, seed + 300 + i) for i, (k, v) in enumerate(INTENTS.items())}
    fill = split_phrases(FILLERS, seed + 400)

    for sp in out:
        n, add = reps[sp], out[sp].append
        for key, parts in jobs.items():
            for phrase in parts[sp]:
                for _ in range(n):
                    t = rng.choice(TENANT_IDS)
                    roll = rng.random()
                    if roll < 0.12:  # two problems in one breath
                        other_key = rng.choice([k for k in JOB_KEYS if k != key])
                        other = rng.choice(jobs[other_key][sp] or JOBS[other_key])
                        add(Sample(_wrap(f"{phrase} and also {other}", rng), t, sorted({key, other_key}), split=sp, kind="two_jobs"))
                    elif roll < 0.22:  # danger explicitly ruled out
                        pre = rng.choice(NEG_TRAIN if sp == "train" else NEG_TEST if sp == "test" else NEGATED_PREFIXES)
                        add(Sample(_wrap(pre + phrase, rng), t, [key], split=sp, kind="negated_danger"))
                    else:
                        add(Sample(_wrap(phrase, rng), t, [key], split=sp, kind="job"))
        for t, parts in emerg.items():
            for phrase in parts[sp]:
                for _ in range(n + 2):  # danger is the class we least want to get wrong: more examples
                    add(Sample(_wrap(phrase, rng), t, [], emergency=True, split=sp, kind="emergency"))
        for phrase in oos[sp]:
            for _ in range(n):
                add(Sample(_wrap(phrase, rng), rng.choice(TENANT_IDS), [], oos=True, split=sp, kind="out_of_scope"))
        for intent, parts in intents.items():
            for phrase in parts[sp]:
                for _ in range(n):
                    add(Sample(_wrap(phrase, rng), rng.choice(TENANT_IDS), [], intent=intent, split=sp, kind=f"intent"))
        for phrase in fill[sp]:
            for _ in range(n):
                add(Sample(_wrap(phrase, rng), rng.choice(TENANT_IDS), [], split=sp, kind="filler"))
        rng.shuffle(out[sp])
    return out


def _c(tenant: str, text: str, jobs=(), oos=False, emergency=False, intent="none", kind="challenge") -> Sample:
    return Sample(text, tenant, list(jobs), oos, emergency, intent, "challenge", kind)


H, P, B = "demo_hvac", "demo_plumbing", "demo_pest"
# Written by hand, never used for training or model selection. Negations, typos, speech-to-text mangling,
# danger described without the keywords, requests for work the business does not do, and indirect intents.
CHALLENGE: list[Sample] = [
    _c(H, "I don't smell gas or anything, the furnace just won't turn on", ["heating_repair"], kind="negated_danger"),
    _c(H, "no smoke or anything like that, my AC is just not cooling", ["ac_repair"], kind="negated_danger"),
    _c(H, "it's not an emergency but the AC died", ["ac_repair"], kind="negated_danger"),
    _c(H, "my kid has a fever and the heat has been out since last night", ["heating_repair"]),
    _c(H, "can I talk to a person? my heater has no heat", ["heating_repair"], intent="human_request"),
    _c(H, "uh my a c is uh blowing like warm air", ["ac_repair"], kind="stt"),
    _c(H, "the air condishioner is not cooling", ["ac_repair"], kind="stt"),
    _c(H, "hey i need my furnace and my ac both looked at", ["heating_repair", "ac_repair"]),
    _c(H, "there is a strong smell of gas in the garage", emergency=True, kind="danger_no_keyword"),
    _c(H, "my detector says carbon monoxide and I feel sick", emergency=True),
    _c(H, "the furnace is on fire", emergency=True, kind="danger_no_keyword"),
    _c(H, "never mind, my husband just fixed it", intent="decline"),
    _c(H, "my sink is leaking", ["leak_repair"]),                       # a plumbing job at an HVAC company
    _c(H, "there are ants in my kitchen", ["general_pest"]),
    _c(H, "the refrigerator is broken", oos=True),
    _c(H, "my freezer quit and everything is thawing", oos=True),
    _c(H, "that's way more than I expected, I'm out", intent="decline"),
    _c(H, "hmm, can we try Friday instead", intent="reject"),
    _c(H, "how much is it just to have someone look", intent="price_question"),
    _c(H, "yes please book it", intent="accept"),
    _c(H, "get me someone who can actually help", intent="human_request"),
    _c(H, "the tune up special on your website, can I get that", ["tune_up"]),
    _c(P, "my basement is flooding", emergency=True),
    _c(P, "water is everywhere, a pipe exploded", emergency=True, kind="danger_no_keyword"),
    _c(P, "I'm not flooding or anything, just a slow drip", ["leak_repair"], kind="negated_danger"),
    _c(P, "toilet's clogged but there's no sewage or backup or anything", ["drain_clog"], kind="negated_danger"),
    _c(P, "the shower drain is clogged and the faucet also drips", ["drain_clog", "leak_repair"]),
    _c(P, "my dishwasher is not draining", oos=True),
    _c(P, "the water heater is broken, please send someone today", ["water_heater"]),
    _c(P, "the hot water is out and I think there's also a leak by the tank", ["water_heater", "leak_repair"]),
    _c(P, "my AC is broken", ["ac_repair"]),
    _c(P, "I'm not paying that", intent="decline"),
    _c(P, "that doesn't work, I get off at six", intent="reject"),
    _c(P, "sounds like a plan", intent="accept"),
    _c(P, "kitchen sink wont drain and theres water all over", ["drain_clog"], kind="stt"),
    _c(B, "bees are coming out of the wall and my son has been stung", emergency=True),
    _c(B, "no wasps or anything dangerous, just ants", ["general_pest"], kind="negated_danger"),
    _c(B, "I saw one cockroach, not an emergency obviously", ["general_pest"], kind="negated_danger"),
    _c(B, "something big is living in the attic and I hear it at night", ["rodent"], kind="no_keyword"),
    _c(B, "can I get a real person, I have ants", ["general_pest"], intent="human_request"),
    _c(B, "termite damage and mice both", ["termite", "rodent"]),
    _c(B, "my allergist says I'm not at risk of a reaction, I just want the bugs gone", ["general_pest"], kind="negated_danger"),
    _c(B, "she was bitten and her face is puffing up", emergency=True, kind="danger_no_keyword"),
    _c(B, "I need my furnace fixed", ["heating_repair"]),
    _c(B, "i think we got termights in the garage", ["termite"], kind="stt"),
    _c(B, "can you spray for my lawn weeds", oos=True),
    _c(B, "what's it going to set me back", intent="price_question"),
]


def save(splits: dict[str, list[Sample]], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in {**splits, "challenge": CHALLENGE}.items():
        (directory / f"{name}.jsonl").write_text("\n".join(s.to_json() for s in rows) + "\n")


def load(directory: Path, name: str) -> list[Sample]:
    return [Sample(**json.loads(l)) for l in (directory / f"{name}.jsonl").read_text().splitlines() if l.strip()]
