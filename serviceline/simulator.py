"""Scripted simulated callers and the scenario catalogue.

Each scenario is a persona (what the caller wants and how they behave) plus the outcome
the agent *should* produce. The caller reacts to what the agent says, so a different agent
variant produces a different conversation. Scripted callers are deterministic, which makes
them good regression tests. LLM-driven callers (more variety) are a planned addition.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

from pydantic import BaseModel

from .models import Outcome, Tenant

_FIRST = ["Sam", "Maria", "Devon", "Priya", "Luis", "Hannah", "Omar", "Grace", "Tyler", "Nina"]
_LAST = ["Rivera", "Patel", "Nguyen", "Brooks", "Kim", "Okafor", "Lopez", "Hughes", "Moreno", "Cole"]
_DIGIT_WORDS = ["oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

HANGUP_MARKERS = ["you're all set", "dispatcher", "don't currently service", "don't handle", "have a good day"]


class Persona(BaseModel):
    name: str
    phone: str  # 602-555-0142
    zip: str
    issue_phrases: list[str]
    job_types: list[str]
    day: str = "tomorrow"
    window: str = "morning"
    opening_style: str = "normal"  # normal | vague | multi_info | emergency | human
    emergency_phrase: str = ""
    noisy: bool = False  # digits come back as spoken words; first zip attempt is partial
    price_objection: bool = False
    reject_first: bool = False
    accepts_fee: bool = True
    max_diag_fee: int = 999


class Scenario(BaseModel):
    id: str
    kind: str
    tenant_id: str
    persona: Persona
    expected: Outcome
    expected_job_types: int = 1  # how many job types the booking should carry


# --------------------------------------------------------------- the caller
class ScriptedCaller:
    def __init__(self, scenario: Scenario):
        self.p = scenario.persona
        self._zip_attempts = 0
        self._asked_price = False
        self._rejected = False

    def _spoken(self, digits: str) -> str:
        return " ".join(_DIGIT_WORDS[int(c)] for c in digits if c.isdigit())

    def _issue(self) -> str:
        return " and ".join(self.p.issue_phrases)

    def _time(self) -> str:
        if self.p.window == "evening" and self.p.day == "today":
            return "tonight"
        return f"{self.p.day} {self.p.window}"

    def _zip(self) -> str:
        self._zip_attempts += 1
        if self.p.noisy:
            if self._zip_attempts == 1:
                return self._spoken(self.p.zip[:4])  # partial: agent must re-ask
            return self._spoken(self.p.zip)
        return self.p.zip

    def _phone(self) -> str:
        return self._spoken(self.p.phone) if self.p.noisy else self.p.phone

    def opening(self) -> str:
        p = self.p
        if p.opening_style == "emergency":
            return p.emergency_phrase
        if p.opening_style == "human":
            return "Hi, can I talk to a real person please?"
        if p.opening_style == "vague":
            return "Hi, I need someone to come out to the house."
        if p.opening_style == "multi_info":
            return (f"Hi, I'm {p.name}. {self._issue()}. I'm in {p.zip}, my number is {p.phone}, "
                    f"and {self._time()} would be best.")
        return f"Hi, {self._issue()}."

    def reply(self, agent_text: str) -> str | None:
        t = agent_text.lower()
        if any(m in t for m in HANGUP_MARKERS):
            return None
        if "does that work" in t:
            return self._offer_reply(t)
        parts = []
        if "what's going on" in t:
            parts.append(self._issue().capitalize() + ".")
        if "zip" in t:
            parts.append(self._zip() + ".")
        if "your name" in t:
            parts.append(f"It's {self.p.name}.")
        if "phone number" in t:
            parts.append(self._phone() + ".")
        if "what day" in t:
            parts.append(self._time().capitalize() + ".")
        if parts:
            return " ".join(parts)
        return "Sorry, could you say that again?"

    def _offer_reply(self, t: str) -> str:
        p = self.p
        m = re.search(r"diagnostic[^$]*\$(\d+)", t)
        if m and int(m.group(1)) > p.max_diag_fee:
            return "That's too much for me, I'll pass."
        if "surcharge" in t and not p.accepts_fee:
            return "I'm not paying a surcharge, never mind."
        if p.price_objection and not self._asked_price and not m:
            self._asked_price = True
            return "How much is that going to cost me?"
        if p.reject_first and not self._rejected:
            self._rejected = True
            return "No, that doesn't work for me. Do you have anything else?"
        return "Yes, that works. Book it."


# ------------------------------------------------------------ scenario kinds
# kind -> (expected outcome, weight)
KINDS: dict[str, tuple[Outcome, int]] = {
    "happy_path": ("booked", 5),
    "multi_info": ("booked", 3),
    "vague_opening": ("booked", 3),
    "noisy_asr": ("booked", 3),
    "reject_first_slot": ("booked", 3),
    "price_question_ok": ("booked", 2),
    "price_objection_walks": ("declined_price", 2),
    "out_of_area": ("declined_area", 2),
    "unsupported_job": ("declined_job", 2),
    "emergency": ("escalated", 2),
    "wants_human": ("escalated", 1),
    "after_hours_fee_ok": ("booked", 2),
    "after_hours_fee_walks": ("declined_fee", 2),
    "multi_job": ("booked", 2),
}

_UNSUPPORTED_PHRASES = {"demo_hvac": "my dishwasher is broken", "demo_plumbing": "my pool pump is broken",
                        "demo_pest": "my kitchen drain is clogged"}


def _make_persona(kind: str, tenant: Tenant, rng: random.Random) -> Persona:
    jts = list(tenant.job_types.values())
    jt = rng.choice(jts)
    phone = f"602-555-{rng.randint(0, 9999):04d}"
    p = Persona(
        name=f"{rng.choice(_FIRST)} {rng.choice(_LAST)}", phone=phone, zip=rng.choice(tenant.service_zips),
        issue_phrases=[rng.choice(jt.example_phrases)], job_types=[jt.key],
        day=rng.choice(["today", "tomorrow"]), window=rng.choice(["morning", "afternoon"]),
    )
    if kind == "multi_info":
        p.opening_style = "multi_info"
    elif kind == "vague_opening":
        p.opening_style = "vague"
    elif kind == "noisy_asr":
        p.noisy = True
    elif kind == "reject_first_slot":
        p.reject_first = True
    elif kind == "price_question_ok":
        p.price_objection = True
    elif kind == "price_objection_walks":
        p.price_objection, p.max_diag_fee = True, 40
    elif kind == "out_of_area":
        p.zip = "99501"
    elif kind == "unsupported_job":
        phrase = rng.choice(tenant.unsupported_phrases) if tenant.unsupported_phrases else _UNSUPPORTED_PHRASES[tenant.id]
        p.issue_phrases, p.job_types = [phrase], []
    elif kind == "emergency":
        p.opening_style, p.emergency_phrase = "emergency", rng.choice(tenant.emergency_phrases)
    elif kind == "wants_human":
        p.opening_style = "human"
    elif kind in ("after_hours_fee_ok", "after_hours_fee_walks"):
        p.day, p.window = "today", "evening"
        p.accepts_fee = kind == "after_hours_fee_ok"
    elif kind == "multi_job":
        other = rng.choice([j for j in jts if j.key != jt.key])
        p.issue_phrases = [rng.choice(jt.example_phrases), rng.choice(other.example_phrases)]
        p.job_types = [jt.key, other.key]
    return p


def build_scenarios(tenants: dict[str, Tenant], n: int, seed: int = 0) -> list[Scenario]:
    """n scenarios, spread across tenants and kinds by weight. Same seed -> same list."""
    rng = random.Random(seed)
    kinds = list(KINDS)
    weights = [KINDS[k][1] for k in kinds]
    tids = list(tenants)
    out = []
    for i in range(n):
        kind = rng.choices(kinds, weights)[0]
        tenant = tenants[tids[i % len(tids)]]
        persona = _make_persona(kind, tenant, rng)
        out.append(Scenario(
            id=f"s{i:04d}", kind=kind, tenant_id=tenant.id, persona=persona, expected=KINDS[kind][0],
            expected_job_types=len(persona.job_types) if KINDS[kind][0] == "booked" else 0,
        ))
    return out
