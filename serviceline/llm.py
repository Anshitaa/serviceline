"""LLM backends.

`MockLLM` is deterministic and offline: regex extraction plus templated speech, with
*simulated* latency. It lets the harness and tests run with no API keys. Numbers from it
are for regression testing, not real-model performance.

`AnthropicLLM` calls the real API. It has only been unit-tested against a fake client,
not against the live API, in this repo's current state.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
from typing import Protocol

from .models import CallState, Directive, Extraction, Tenant
from .telemetry import LLM_TOKENS, set_attrs, stage
from .tenants import GLOBAL_UNSUPPORTED, TENANTS

_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_DIGIT_RUN = re.compile(r"(?:\b(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)\b[\s,.-]*){3,}", re.I)
_PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?(\d{3})\)?[\s.-]?(\d{3})[\s.-]?(\d{4})(?!\d)")


def normalize_spoken_digits(text: str) -> str:
    """'eight five oh oh four' -> '85004 ' (speech-to-text often returns digits as words)."""
    def repl(m: re.Match) -> str:
        return "".join(_DIGIT_WORDS[w.lower()] for w in re.findall(r"[A-Za-z]+", m.group())) + " "
    return _DIGIT_RUN.sub(repl, text)


class LLM(Protocol):
    name: str
    simulated_latency: bool

    async def extract(self, tenant: Tenant, state: CallState, user_text: str) -> Extraction: ...
    async def phrase(self, tenant: Tenant, state: CallState, directive: Directive) -> str: ...


# ===================================================================== mock
def _hour_label(h: int) -> str:
    return f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}"


def _day_label(d: int) -> str:
    return ["today", "tomorrow", "the day after tomorrow"][d]


_ASK_PIECES = {
    "issue": "can you tell me what's going on with your system",
    "zip": "what's the zip code where we'd be coming out",
    "name": "what's your name",
    "phone": "what's the best phone number to reach you",
    "time": "what day and time of day works best for you",
    "zip_retry": "I didn't catch that zip code, could you say it again",
}


class MockLLM:
    name = "mock"
    simulated_latency = True

    def __init__(self, seed: int = 0, latency_ms: float = 120.0, tenants: dict | None = None):
        self._all = tenants or TENANTS  # other businesses' words ("that's plumbing") count as work we don't do
        self._rng = random.Random(seed)
        self._latency_ms = latency_ms

    async def _sleep(self, scale: float) -> None:
        if self._latency_ms <= 0:
            return
        ms = self._latency_ms * scale * self._rng.lognormvariate(0, 0.35)
        await asyncio.sleep(ms / 1000)

    # ----------------------------------------------------------- extract
    async def extract(self, tenant: Tenant, state: CallState, user_text: str) -> Extraction:
        await self._sleep(1.0)
        raw = user_text
        text = normalize_spoken_digits(raw)
        low = text.lower()
        ext = Extraction()

        # Words that mean "work we don't do" take priority over service words next to them: in "solar panel
        # installation", "panel" is not the breaker-panel service. (Heuristic for the mock; a real model reads meaning.)
        scan, hit_unsupported = low, False
        for term in sorted(tenant.unsupported_terms, key=len, reverse=True):
            pat = rf"(?<![\w]){re.escape(term)}(?![\w])(?:\s+[\w-]+){{0,2}}"
            if re.search(pat, scan):
                hit_unsupported, scan = True, re.sub(pat, " ", scan)
        for key, jt in tenant.job_types.items():
            if any(re.search(rf"(?<![\w]){re.escape(s)}(?![\w])", scan) for s in jt.synonyms):
                ext.job_types.append(key)
        if not ext.job_types:
            others = [s for t in self._all.values() if t.id != tenant.id for jt in t.job_types.values() for s in jt.synonyms]
            words = GLOBAL_UNSUPPORTED + others
            ext.unsupported = hit_unsupported or any(re.search(rf"(?<![\w]){re.escape(w)}(?![\w])", low) for w in words)

        ext.emergency = any(k in low for k in tenant.emergency_keywords)

        pm = _PHONE.search(text)
        rest = text
        if pm:
            ext.phone = f"{pm.group(1)}-{pm.group(2)}-{pm.group(3)}"
            rest = text[: pm.start()] + " " + text[pm.end():]
        zm = re.search(r"(?<!\d)(\d{5})(?!\d)", rest)
        if zm:
            ext.zip = zm.group(1)
        elif "zip" in state.last_asked and re.search(r"(?<!\d)\d{2,4}(?!\d)", rest):
            ext.zip_unclear = True

        nm = re.search(r"(?i:my name is|this is|i'm|i am|name's|it's|call me)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", raw)
        if nm:
            ext.name = nm.group(1)
        elif "name" in state.last_asked:
            bare = re.sub(r"^(?:yeah|yes|sure|um+|uh+|okay|ok)[,.\s]+", "", raw.strip(), flags=re.I).strip(" .!")
            if re.fullmatch(r"[A-Za-z]+(?:\s+[A-Za-z]+){0,2}", bare):
                ext.name = bare.title()

        if re.search(r"\btonight\b|\bthis evening\b", low):
            ext.day, ext.window = "today", "evening"
        else:
            if re.search(r"\btoday\b|\bright now\b|\basap\b", low):
                ext.day = "today"
            elif "tomorrow" in low:
                ext.day = "tomorrow"
            elif re.search(r"\bany ?day\b|\bwhenever\b|\bflexible\b|\bany ?time\b", low):
                ext.day = "any"
            for w in ("morning", "afternoon", "evening"):
                if w in low:
                    ext.window = w
            if ext.day and ext.window is None:
                ext.window = "any"

        ext.intent = self._intent(low)
        return ext

    @staticmethod
    def _intent(low: str) -> str:
        if re.search(r"real person|human|representative|speak (to|with) (a|someone)|talk to (a|someone)", low):
            return "human_request"
        if re.search(r"never ?mind|i'?ll pass|forget it|too (much|expensive)|call (someone|somebody) else|no thanks", low):
            return "decline"
        if re.search(r"(doesn't|does not|won't|can't|not) (work|good)|different|another|anything else|something else", low):
            return "reject"
        if re.search(r"how much|what('s| is| does)[^?]*(cost|charge)|\bprice\b|how much", low):
            return "price_question"
        if re.search(r"\b(yes|yeah|yep|sure|works|sounds good|book it|perfect|okay|ok)\b", low):
            return "accept"
        return "none"

    # ------------------------------------------------------------ phrase
    async def phrase(self, tenant: Tenant, state: CallState, d: Directive) -> str:
        await self._sleep(1.5)
        k, x = d.kind, d.data
        if k == "greet":
            return f"Thanks for calling {tenant.name}. What's going on that we can help with today?"
        if k == "ask":
            pieces = [_ASK_PIECES[f] for f in x["fields"]]
            prefix = x.get("price_text", "")
            if x["fields"] == ["zip_retry"]:
                return f"{prefix}Sorry, {pieces[0]}?"
            if len(pieces) == 1:
                return f"{prefix}Got it. And {pieces[0]}?"
            return f"{prefix}Got it. I just need a few things: " + "; ".join(pieces) + "."
        if k == "offer":
            slot = x["slot"]
            when = f"{_day_label(slot['day'])} at {_hour_label(slot['hour'])}"
            fee = f"That's an after-hours slot, so there's a ${x['fee']} after-hours surcharge. " if x.get("fee") else ""
            price = x.get("price_text", "")
            lead = "That time was just taken, but " if x.get("retaken") else ""
            return f"{price}{lead}I can get a technician out {when}. {fee}Does that work for you?"
        if k == "confirm":
            slot = x["slot"]
            return (f"You're all set, {x['name']}. You're booked for {_day_label(slot['day'])} at "
                    f"{_hour_label(slot['hour'])}. Your confirmation number is {x['job_id']}.")
        if k == "decline_area":
            return "I'm sorry, we don't currently service that zip code. Thanks for calling."
        if k == "decline_job":
            return "I'm sorry, we don't handle that type of work. Thanks for calling."
        if k == "escalate":
            return "I'm connecting you with a dispatcher right now. Please hold."
        if k == "no_slots":
            return "I'm not seeing open availability right now, so a dispatcher will call you back shortly."
        if k == "goodbye":
            return "No problem. Thanks for calling, and have a good day."
        raise ValueError(f"unknown directive {k}")


# ================================================================ anthropic
_EXTRACT_SYSTEM = """You extract structured data from one caller utterance in a phone call to a home-service business.
Return ONLY a JSON object with these keys (use null / [] / false when absent):
name, phone (format 555-123-4567), zip (5 digits), job_types (subset of the allowed keys),
day ("today"|"tomorrow"|"any"), window ("morning"|"afternoon"|"evening"|"any"),
intent ("accept"|"reject"|"decline"|"price_question"|"human_request"|"none"),
emergency (true if the situation matches an emergency keyword), unsupported (true if they ask for work the business does not do),
zip_unclear (true if they gave some digits but not a full 5-digit zip).
Speech-to-text may spell digits as words ('eight five oh oh four'). Convert them.
intent meanings: accept = agrees to the offered time; reject = wants a different time; decline = ends the call without booking;
price_question = asks about cost; human_request = wants a person."""

_PHRASE_SYSTEM = """You are a friendly phone assistant for a home-service business. Turn the directive into 1-3 short spoken sentences.
Never invent facts, prices or times: use only what is in the directive. If a fee or price is given, you MUST state it.
If the directive is an offer, end by asking whether it works. Plain spoken language, no markdown."""


class AnthropicLLM:
    name = "anthropic"
    simulated_latency = False

    def __init__(self, model: str | None = None, client=None):
        self.model = model or os.environ.get("SERVICELINE_MODEL", "claude-haiku-5-5")
        if client is None:
            import anthropic
            client = anthropic.AsyncAnthropic()
        self._client = client

    async def _complete(self, system: str, user: str, max_tokens: int = 400) -> str:
        with stage("llm.anthropic.request", {"llm.model": self.model, "llm.max_tokens": max_tokens}) as span:
            msg = await self._client.messages.create(
                model=self.model, max_tokens=max_tokens, system=system,
                messages=[{"role": "user", "content": user}],
            )
            usage = getattr(msg, "usage", None)
            tin, tout = getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None)
            set_attrs(span, {"llm.tokens.input": tin, "llm.tokens.output": tout,
                             "llm.stop_reason": getattr(msg, "stop_reason", None)})
            if tin is not None:
                LLM_TOKENS.labels("anthropic", "input").inc(tin)
            if tout is not None:
                LLM_TOKENS.labels("anthropic", "output").inc(tout)
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    async def extract(self, tenant: Tenant, state: CallState, user_text: str) -> Extraction:
        convo = "\n".join(f"{t.role}: {t.text}" for t in state.transcript[-6:])
        user = (
            f"Business: {tenant.name} ({tenant.vertical}).\n"
            f"Allowed job_types: {json.dumps({k: v.label for k, v in tenant.job_types.items()})}\n"
            f"Emergency keywords: {tenant.emergency_keywords}\n"
            f"Fields the agent just asked about: {state.last_asked}\n"
            f"Recent conversation:\n{convo}\n\nNew caller utterance: {user_text!r}"
        )
        raw = await self._complete(_EXTRACT_SYSTEM, user)
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            data = json.loads(m.group()) if m else {}
        except json.JSONDecodeError:
            data = {}
        data["job_types"] = [j for j in (data.get("job_types") or []) if j in tenant.job_types]
        for key in ("name", "phone", "zip", "day", "window"):
            if data.get(key) in ("", "null"):
                data[key] = None
        try:
            return Extraction(**{k: v for k, v in data.items() if k in Extraction.model_fields and v is not None})
        except Exception:
            return Extraction()

    async def phrase(self, tenant: Tenant, state: CallState, d: Directive) -> str:
        user = f"Business: {tenant.name}\nDirective: {json.dumps({'kind': d.kind, **d.data}, default=str)}"
        return (await self._complete(_PHRASE_SYSTEM, user, max_tokens=200)).strip()


def make_llm(kind: str | None = None, seed: int = 0, latency_ms: float = 120.0) -> LLM:
    kind = kind or os.environ.get("SERVICELINE_LLM", "mock")
    if kind == "anthropic":
        return AnthropicLLM()
    if kind == "finetuned":  # needs `pip install -r requirements-ml.txt` and a trained model (python -m serviceline.ml.train)
        from .ml.finetuned_llm import FineTunedLLM
        return FineTunedLLM(os.environ.get("SERVICELINE_MODEL_DIR", "models/minilm-v1"), seed=seed, latency_ms=latency_ms)
    return MockLLM(seed=seed, latency_ms=latency_ms)
