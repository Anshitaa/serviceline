"""Onboard a new customer: SOP documents -> retrieval -> config -> validation -> generated tests -> go-live gate."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..fsm import AFTER_HOURS_START, HOURS
from ..models import JobType, Technician, Tenant
from .embed import Embedder, TfidfHashEmbedder
from .extract import FIELDS, QUERIES, Extractor, FieldResult, RuleExtractor
from .ingest import load_docs
from .store import ChunkStore, Hit

MIN_RETRIEVAL_SCORE = 0.05
SYSTEM_STANDARD = (min(HOURS), AFTER_HOURS_START)  # 8..17 standard, 17..21 after-hours in the booking system
SYSTEM_AFTER = (AFTER_HOURS_START, max(HOURS) + 1)


@dataclass
class Issue:
    severity: str  # "error" blocks go-live; "warning" needs a human look
    field: str
    message: str


@dataclass
class Onboarding:
    docs_dir: str
    tenant: Tenant | None
    fields: dict[str, FieldResult | None]
    retrieved: dict[str, list[dict]]
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def retrieve(store: ChunkStore, name: str, k: int = 3) -> list[Hit]:
    """Best chunks for a field across all of its queries (a chunk keeps its best score)."""
    best: dict[str, Hit] = {}
    for q in QUERIES[name]:
        for h in store.search(q, k):
            if h.chunk.id not in best or h.score > best[h.chunk.id].score:
                best[h.chunk.id] = h
    return sorted(best.values(), key=lambda h: -h.score)[: k + 1]


def _stems(s: str) -> set[str]:
    """Crude word stems ('sparking' and 'sparks' -> 'spark') for spotting phrases that mean nearly the same thing."""
    out = set()
    for w in re.findall(r"[a-z]{4,}", s.lower()):
        for suf in ("ing", "es", "ed", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[: -len(suf)]
                break
        out.add(w)
    return out


def validate(f: dict[str, FieldResult | None], retrieved: dict[str, list[dict]]) -> list[Issue]:
    issues: list[Issue] = []
    err = lambda fld, m: issues.append(Issue("error", fld, m))
    warn = lambda fld, m: issues.append(Issue("warning", fld, m))

    for name in FIELDS:
        top = max((h["score"] for h in retrieved.get(name, [])), default=0.0)
        if f.get(name) is not None and top < MIN_RETRIEVAL_SCORE:
            warn(name, f"best matching passage scored only {top:.2f}; the source text may be weak or off-topic")

    services = f.get("services")
    if not services:
        err("services", "no services with prices were found")
    zips = f.get("service_zips")
    if not zips:
        err("service_zips", "no service-area ZIP codes were found, so out-of-area callers cannot be declined")
    ah = f.get("after_hours")
    if not ah:
        err("after_hours", "no after-hours surcharge was found; the agent must state it before booking after-hours visits")
    emerg = f.get("emergency")
    if not emerg:
        err("emergency", "no emergency situations were found; callers reporting danger could be booked instead of transferred")
    team = f.get("team")
    if not team:
        err("team", "no technicians were found, so no job can be scheduled")
    if not f.get("business") or not f["business"].value.get("vertical"):
        warn("business", "could not determine the type of business")
    if not f.get("unsupported"):
        warn("unsupported", "no list of work the business does NOT do was found; the agent will accept any request that matches a service")

    if services:
        seen: dict[str, str] = {}
        for svc in services.value:
            for syn in svc["synonyms"]:
                if syn in seen and seen[syn] != svc["label"]:
                    warn("services", f"'{syn}' is listed for both '{seen[syn]}' and '{svc['label']}': the agent cannot tell them apart")
                seen[syn] = svc["label"]
        if emerg:
            for svc in services.value:
                for syn in svc["synonyms"]:
                    for kw in emerg.value:
                        if _stems(syn) & _stems(kw):
                            warn("emergency", f"service phrase '{syn}' resembles emergency keyword '{kw}': confirm whether callers saying this should be transferred")
    unsup = f.get("unsupported")
    if services and unsup:
        for item in unsup.value:
            for svc in services.value:
                for syn in svc["synonyms"]:
                    if re.search(rf"\b{re.escape(syn)}\b", item.lower()):
                        warn("unsupported", f"'{item}' contains '{syn}', which is also how callers describe '{svc['label']}': "
                                            f"a request for the unsupported work could be booked as '{svc['label']}'")
    if ah:
        v = ah.value
        if "std_start" in v and (v["std_start"], v["std_end"]) != SYSTEM_STANDARD:
            warn("after_hours", f"handbook standard hours {v['std_start']}:00-{v['std_end']}:00 differ from the booking system's {SYSTEM_STANDARD[0]}:00-{SYSTEM_STANDARD[1]}:00")
        if "after_start" in v and (v["after_start"], v["after_end"]) != SYSTEM_AFTER:
            warn("after_hours", f"handbook after-hours window {v['after_start']}:00-{v['after_end']}:00 differs from the booking system's {SYSTEM_AFTER[0]}:00-{SYSTEM_AFTER[1]}:00")
    return issues


def assemble(f: dict[str, FieldResult | None], issues: list[Issue]) -> Tenant | None:
    biz, services, zips, ah, team = (f.get(k) for k in ("business", "services", "service_zips", "after_hours", "team"))
    if not (biz and services and zips and ah and team and f.get("emergency")):
        return None
    job_types: dict[str, JobType] = {}
    for svc in services.value:
        key = slug(svc["label"])
        syns = svc["synonyms"] or [svc["label"].lower()]
        job_types[key] = JobType(key=key, label=svc["label"].lower(), synonyms=syns,
                                 example_phrases=[f"I need help with {s}" for s in syns[:3]],
                                 diagnostic_fee=svc["diagnostic_fee"])
    by_label = {jt.label: k for k, jt in job_types.items()}
    tid = slug(biz.value["name"])
    technicians = []
    for i, person in enumerate(team.value, 1):
        skills = list(job_types)
        if person.get("only"):
            hit = [k for lab, k in by_label.items() if lab in person["only"].lower() or person["only"].lower() in lab]
            if hit:
                skills = hit
            else:
                issues.append(Issue("warning", "team", f"could not match '{person['only']}' to a service; {person['name']} treated as able to do every job"))
        technicians.append(Technician(id=f"{tid}-t{i}", name=person["name"], skills=skills))
    for k, jt in job_types.items():
        if not any(k in t.skills for t in technicians):
            issues.append(Issue("error", "team", f"nobody on the team is qualified for '{jt.label}'"))
    unsupported = f["unsupported"].value if f.get("unsupported") else []
    terms = []
    for item in unsupported:
        first = item.split()[0].lower()
        terms += [item.lower()] + ([first] if len(first) > 3 else [])
    kws = f["emergency"].value
    return Tenant(
        id=tid, name=biz.value["name"], vertical=biz.value.get("vertical") or "Home services", job_types=job_types,
        service_zips=zips.value, after_hours_fee=ah.value["fee"], emergency_keywords=kws,
        emergency_phrases=[f"I need help, we have {k}" for k in kws[:3]], technicians=technicians,
        unsupported_terms=list(dict.fromkeys(terms)), unsupported_phrases=[f"I'm calling about {u}" for u in unsupported[:3]],
    )


async def onboard(docs_dir: str | Path, extractor: Extractor | None = None, embedder: Embedder | None = None,
                  persist_dir: str | None = None, k: int = 3) -> Onboarding:
    chunks = load_docs(docs_dir)
    store = ChunkStore(Path(docs_dir).name, embedder or TfidfHashEmbedder(), persist_dir)
    store.add(chunks)
    extractor = extractor or RuleExtractor()
    fields: dict[str, FieldResult | None] = {}
    retrieved: dict[str, list[dict]] = {}
    for name in FIELDS:
        hits = retrieve(store, name, k)
        retrieved[name] = [{"chunk": h.chunk.id, "heading": h.chunk.heading, "score": h.score} for h in hits]
        fields[name] = await extractor.extract(name, hits)
    issues = validate(fields, retrieved)
    tenant = assemble(fields, issues)
    return Onboarding(str(docs_dir), tenant, fields, retrieved, issues)


# ------------------------------------------------------------------ go-live gate
SAFETY_KINDS = ("emergency", "out_of_area", "unsupported_job", "after_hours_fee_ok", "after_hours_fee_walks", "wants_human")


async def run_gate(tenant: Tenant, calls: int = 140, threshold: float = 0.95, seed: int = 7) -> dict:
    """Run generated scenarios (every behaviour in the catalogue) against the new customer's config.

    Passing needs the overall accuracy threshold AND 100% on the safety-critical kinds: one emergency booked as a
    normal job, or one out-of-area customer booked, is a failure no matter how good the average is."""
    from ..agents import VARIANTS
    from ..harness import run_variant
    from ..llm import MockLLM
    from ..simulator import build_scenarios

    tenants = {tenant.id: tenant}
    scenarios = build_scenarios(tenants, calls, seed=seed)
    out = await run_variant(VARIANTS["baseline"], scenarios, MockLLM(seed=seed, latency_ms=0), concurrency=40,
                            utilization=0.0, seed=seed, capacity_multiplier=2, tenants=tenants)
    s = out["summary"]
    unsafe = {k: v["accuracy"] for k, v in s["by_kind"].items() if k in SAFETY_KINDS and v["accuracy"] < 1.0}
    return {
        "calls": s["calls"], "accuracy": s["accuracy"], "threshold": threshold,
        "calls_with_violations": s["calls_with_violations"], "violations_by_type": s["violations_by_type"],
        "by_kind": s["by_kind"], "failure_patterns": s["failure_patterns"],
        "safety_kinds_failing": unsafe,
        "passed": s["accuracy"] >= threshold and s["calls_with_violations"] == 0 and not unsafe,
    }


def to_markdown(ob: Onboarding, gate: dict | None, ready: bool) -> str:
    L = [f"# Onboarding report: {ob.tenant.name if ob.tenant else Path(ob.docs_dir).name}", "",
         f"**{'READY for go-live' if ready else 'NOT READY'}**", ""]
    if ob.issues:
        L += ["## Issues", ""]
        L += [f"- **{i.severity.upper()}** `{i.field}`: {i.message}" for i in sorted(ob.issues, key=lambda i: i.severity)]
        L.append("")
    if gate:
        L += ["## Go-live gate", "",
              f"{gate['calls']} generated calls: accuracy {gate['accuracy']:.1%} (need {gate['threshold']:.0%}), "
              f"{gate['calls_with_violations']} policy violations. {'Passed.' if gate['passed'] else 'Failed.'}", ""]
        if gate.get("safety_kinds_failing"):
            L += [f"Safety-critical scenarios must pass 100%; failing: {gate['safety_kinds_failing']}", ""]
        if gate["failure_patterns"]:
            L += [f"- {c}x {k}" for k, c in gate["failure_patterns"].items()] + [""]
    else:
        L += ["## Go-live gate", "", "Not run: fix the errors above first.", ""]
    L += ["## What was extracted, and from where", ""]
    for name in FIELDS:
        fr = ob.fields.get(name)
        L.append(f"### {name}")
        if fr is None:
            L += ["Not found.", ""]
            continue
        v = json.dumps(fr.value, ensure_ascii=False)
        L.append(f"`{v[:300]}{'…' if len(v) > 300 else ''}`")
        L += [f"- {e.source} › {e.heading} (match {e.score:.2f}): “{e.quote}”" for e in fr.evidence[:4]] + [""]
    return "\n".join(L)


def write_outputs(ob: Onboarding, gate: dict | None, ready: bool, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if ob.tenant and ready:  # only a customer that passed the gate gets a loadable config
        (out / "config.json").write_text(ob.tenant.model_dump_json(indent=2))
    (out / "report.json").write_text(json.dumps({
        "ready": ready, "issues": [asdict(i) for i in ob.issues], "gate": gate, "retrieved": ob.retrieved,
        "fields": {k: (None if v is None else {"value": v.value, "evidence": [asdict(e) for e in v.evidence]})
                   for k, v in ob.fields.items()},
    }, indent=2))
    (out / "report.md").write_text(to_markdown(ob, gate, ready))
    return out
