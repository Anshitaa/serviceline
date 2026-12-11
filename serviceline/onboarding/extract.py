"""Turn retrieved SOP chunks into structured config fields, keeping a quote from the source as evidence.

`RuleExtractor` is a deterministic, offline stand-in that understands the phrasing used in the example handbooks
(bulleted service lists, "We serve the following ZIP codes: ...", and so on). `AnthropicExtractor` asks a model to do
the same from free-form text; it has only been tested against a fake client, not the live API.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from .store import Hit

FIELDS = ["business", "services", "unsupported", "service_zips", "after_hours", "emergency", "team"]

QUERIES: dict[str, list[str]] = {
    "business": ["company overview who we are", "family owned contractor serving homeowners"],
    "services": ["services we perform diagnostic visit fee customers may say", "price list of services offered"],
    "unsupported": ["services we do not perform politely decline", "work we do not do"],
    "service_zips": ["ZIP codes we serve service area", "where we work outside our area decline"],
    "after_hours": ["after-hours surcharge fee before booking", "standard hours appointments scheduling"],
    "emergency": ["emergency transfer to dispatch immediately do not book", "safety escalation dangerous situation"],
    "team": ["technicians crew licensed certified", "who can take which jobs specialist installer"],
}


@dataclass
class Evidence:
    chunk_id: str
    source: str
    heading: str
    score: float
    quote: str


@dataclass
class FieldResult:
    field: str
    value: Any
    evidence: list[Evidence] = field(default_factory=list)


class Extractor(Protocol):
    async def extract(self, name: str, hits: list[Hit]) -> FieldResult | None: ...


def _ev(hit: Hit, quote: str) -> Evidence:
    return Evidence(hit.chunk.id, hit.chunk.source, hit.chunk.heading, hit.score, quote.strip()[:240])


def _sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    return out


def _to24(h: str, ap: str) -> int:
    n = int(h) % 12
    return n + (12 if ap.upper() == "PM" else 0)


def _split_items(s: str) -> list[str]:
    parts = re.split(r",\s*(?:or |and )?|\s+or\s+|\s+and\s+", s)
    return [p.strip(" .") for p in parts if p.strip(" .")]


# ============================================================= rule-based
class RuleExtractor:
    async def extract(self, name: str, hits: list[Hit]) -> FieldResult | None:
        return getattr(self, f"_{name}")(hits)

    def _business(self, hits: list[Hit]) -> FieldResult | None:
        for h in hits:
            title = h.chunk.doc_title
            if "—" in title or " - " in title:
                biz = re.split(r"\s+[—-]\s+", title)[0].strip()
                vm = re.search(r"residential ([a-z ]+?) (?:contractor|company)", h.chunk.text, re.I)
                return FieldResult("business", {"name": biz, "vertical": vm.group(1).title() if vm else None},
                                   [_ev(h, vm.group(0) if vm else title)])
        return None

    def _services(self, hits: list[Hit]) -> FieldResult | None:
        pat = re.compile(r"^\s*[-*]\s*\*\*(?P<label>.+?)\*\*\s*[—–-]+\s*diagnostic visit \$(?P<fee>\d+)\.?\s*"
                         r"(?:Customers may say:\s*(?P<syn>.+?)\.?)?\s*$", re.I)
        found: dict[str, dict] = {}
        ev: list[Evidence] = []
        for h in hits:
            for line in h.chunk.text.splitlines():
                m = pat.match(line)
                if m and m["label"] not in found:
                    found[m["label"]] = {"label": m["label"], "diagnostic_fee": int(m["fee"]),
                                         "synonyms": [x.strip().lower() for x in (m["syn"] or "").split(",") if x.strip()]}
                    ev.append(_ev(h, line))
        return FieldResult("services", list(found.values()), ev) if found else None

    def _unsupported(self, hits: list[Hit]) -> FieldResult | None:
        pat = re.compile(r"We do not (?:do|perform|service|handle|offer) (?P<items>.+?)\.(?:\s|$)")
        for h in hits:
            m = pat.search(h.chunk.text)
            if m:
                return FieldResult("unsupported", _split_items(m["items"]), [_ev(h, m.group(0))])
        return None

    def _service_zips(self, hits: list[Hit]) -> FieldResult | None:
        zips: list[str] = []
        ev: list[Evidence] = []
        for h in hits:
            for s in _sentences(h.chunk.text):
                if not re.search(r"\bserve\b", s, re.I) or re.search(r"\bnot\b", s, re.I):
                    continue  # "we do not serve 98250" must not add 98250
                ranges = list(re.finditer(r"(\d{5})\s*(?:through|to|–|-)\s*(\d{5})", s))
                spans = [m.span() for m in ranges]
                for m in ranges:
                    lo, hi = int(m[1]), int(m[2])
                    if 0 <= hi - lo <= 500:
                        zips += [str(z) for z in range(lo, hi + 1)]
                zips += [m.group() for m in re.finditer(r"\b\d{5}\b", s)
                         if not any(a <= m.start() < b for a, b in spans)]
                ev.append(_ev(h, s))
        zips = sorted(set(zips))
        return FieldResult("service_zips", zips, ev) if zips else None

    def _after_hours(self, hits: list[Hit]) -> FieldResult | None:
        val: dict[str, Any] = {}
        ev: list[Evidence] = []
        for h in hits:
            for s in _sentences(h.chunk.text):
                fm = re.search(r"after-hours[^.$]*\$(\d+)", s, re.I) or re.search(r"\$(\d+)[^.]*after-hours", s, re.I)
                if fm and "fee" not in val:
                    val["fee"] = int(fm[1])
                    hm = re.search(r"between (\d{1,2})\s*(AM|PM) and (\d{1,2})\s*(AM|PM)", s, re.I)
                    if hm:
                        val["after_start"], val["after_end"] = _to24(hm[1], hm[2]), _to24(hm[3], hm[4])
                    ev.append(_ev(h, s))
                sm = re.search(r"Standard hours are (\d{1,2})\s*(AM|PM) to (\d{1,2})\s*(AM|PM)", s, re.I)
                if sm and "std_start" not in val:
                    val["std_start"], val["std_end"] = _to24(sm[1], sm[2]), _to24(sm[3], sm[4])
                    ev.append(_ev(h, s))
        return FieldResult("after_hours", val, ev) if "fee" in val else None

    def _emergency(self, hits: list[Hit]) -> FieldResult | None:
        for h in hits:
            for s in _sentences(h.chunk.text):
                if not re.search(r"transfer|emergenc", s, re.I):
                    continue
                m = re.search(r"(?:any of|following|reports?):\s*(?P<items>.+?)\.?$", s)
                if m:
                    return FieldResult("emergency", [i.lower() for i in _split_items(m["items"])], [_ev(h, s)])
        return None

    def _team(self, hits: list[Hit]) -> FieldResult | None:
        people: list[dict] = []
        ev: list[Evidence] = []
        name = r"[A-Z][a-z]+(?: [A-Z][a-z]+)+"
        for h in hits:
            for s in _sentences(h.chunk.text):
                m = re.search(r"(?:technicians|electricians|plumbers|crew) are (?P<names>[^.]+)\.?$", s)
                if m:
                    for n in _split_items(m["names"]):
                        if re.fullmatch(name, n) and not any(p["name"] == n for p in people):
                            people.append({"name": n, "only": None})
                    ev.append(_ev(h, s))
                    continue
                m = re.search(rf"(?P<n>{name}) is [^.]*?for (?P<svc>[^.]+?) only", s)
                if m and not any(p["name"] == m["n"] for p in people):
                    people.append({"name": m["n"], "only": m["svc"].strip()})
                    ev.append(_ev(h, s))
        return FieldResult("team", people, ev) if people else None


# ====================================================================== LLM
_FIELD_SPECS = {
    "business": '{"name": str, "vertical": str|null}',
    "services": '[{"label": str, "diagnostic_fee": int, "synonyms": [str]}]  (synonyms: words customers use for it)',
    "unsupported": "[str]  (kinds of work the business does NOT do)",
    "service_zips": "[str]  (5-digit ZIP codes served; expand ranges; exclude ZIPs the business says it does not serve)",
    "after_hours": '{"fee": int, "after_start": int|null, "after_end": int|null, "std_start": int|null, "std_end": int|null}'
                   "  (24h clock; fee is the AFTER-HOURS surcharge only, not cancellation or other fees)",
    "emergency": "[str]  (situations where the caller must be transferred to dispatch instead of booked)",
    "team": '[{"name": str, "only": str|null}]  (only = the one service a specialist is limited to, else null)',
}

_SYSTEM = """You extract structured configuration for a phone-booking agent from excerpts of a business's handbook.
Use ONLY the excerpts. If the excerpts do not contain the answer, return {"value": null, "quote": null}.
Reply with ONLY a JSON object: {"value": <value in the requested shape>, "quote": "<short exact quote supporting it>"}."""


class AnthropicExtractor:
    def __init__(self, model: str | None = None, client=None):
        self.model = model or os.environ.get("SERVICELINE_MODEL", "claude-haiku-5-5")
        if client is None:
            import anthropic
            client = anthropic.AsyncAnthropic()
        self._client = client

    async def extract(self, name: str, hits: list[Hit]) -> FieldResult | None:
        excerpts = "\n\n".join(f"[{h.chunk.id}] {h.chunk.heading}\n{h.chunk.text}" for h in hits)
        user = f"Field: {name}\nRequested shape: {_FIELD_SPECS[name]}\n\nExcerpts:\n{excerpts}"
        msg = await self._client.messages.create(model=self.model, max_tokens=1200, system=_SYSTEM,
                                                 messages=[{"role": "user", "content": user}])
        raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            data = json.loads(m.group()) if m else {}
        except json.JSONDecodeError:
            return None
        if data.get("value") in (None, [], {}):
            return None
        quote = data.get("quote") or ""
        src = next((h for h in hits if quote and quote[:40] in h.chunk.text), hits[0])
        return FieldResult(name, data["value"], [_ev(src, quote or src.chunk.text[:160])])
