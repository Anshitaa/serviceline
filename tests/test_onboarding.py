import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from serviceline.agents import VARIANTS, Orchestrator
from serviceline.fsm import FSM
from serviceline.harness import run_call
from serviceline.llm import MockLLM
from serviceline.onboarding.build import Issue, onboard, retrieve, run_gate, validate, write_outputs
from serviceline.onboarding.embed import TfidfHashEmbedder
from serviceline.onboarding.extract import FIELDS, AnthropicExtractor, FieldResult
from serviceline.onboarding.ingest import MAX_CHARS, chunk_markdown, load_docs
from serviceline.onboarding.store import ChunkStore
from serviceline.simulator import build_scenarios
from serviceline.tenants import TENANTS, load_extra_tenants

ROOT = Path(__file__).resolve().parent.parent / "examples"
GOOD, BAD = ROOT / "evergreen_electric", ROOT / "evergreen_electric_incomplete"
EXPECTED_SOURCE = {"business": "01_services.md", "services": "01_services.md", "unsupported": "01_services.md",
                   "service_zips": "02_service_area.md", "after_hours": "03_scheduling_and_fees.md",
                   "emergency": "04_safety_and_escalation.md", "team": "05_team.md"}


# ---------------------------------------------------------------- chunking
def test_chunking_by_section_with_titles():
    cs = chunk_markdown("a.md", "# Acme — Doc\n\nintro text\n\n## One\n\nbody one\n\n## Two\n\nbody two\n")
    assert [(c.heading, c.text) for c in cs] == [("Overview", "intro text"), ("One", "body one"), ("Two", "body two")]
    assert all(c.doc_title == "Acme — Doc" and c.id.startswith("a.md#") for c in cs)


def test_long_sections_are_split_on_bullets():
    md = "# T\n\n## S\n\n" + "\n".join(f"- item {i} " + "x" * 120 for i in range(30))
    cs = chunk_markdown("b.md", md)
    assert len(cs) > 1 and all(len(c.text) <= MAX_CHARS + 200 for c in cs)
    assert sum(c.text.count("- item") for c in cs) == 30  # nothing lost


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_docs(tmp_path)


# ----------------------------------------------------------------- retrieval
def _store():
    st = ChunkStore("test-" + GOOD.name, TfidfHashEmbedder())
    st.add(load_docs(GOOD))
    return st


def test_embedder_is_lexical_and_normalised():
    e = TfidfHashEmbedder(dim=256)
    e.fit(["zip codes we serve", "pricing and fees", "emergency transfer"])
    a, b = e.embed(["which zip codes do we serve", "fees and pricing"])
    assert abs(sum(x * x for x in a) - 1) < 1e-6
    q = e.embed(["zip codes"])[0]
    assert sum(x * y for x, y in zip(q, a)) > sum(x * y for x, y in zip(q, b))


@pytest.mark.parametrize("name,source", EXPECTED_SOURCE.items())
def test_retrieval_puts_the_right_document_first(name, source):
    hits = retrieve(_store(), name)
    assert hits[0].chunk.source == source, [(h.chunk.id, h.score) for h in hits]


def test_distractor_numbers_are_in_the_index_but_not_the_top_hit():
    st = _store()
    assert any("$50" in c.text for c in st._chunks.values())  # the cancellation fee really is indexed
    top = retrieve(st, "after_hours")[0].chunk
    assert "after-hours surcharge" in top.text and "$50" not in top.text  # ...but the top hit is the fee we want


# ---------------------------------------------------------------- extraction
async def test_extraction_handles_traps_in_the_handbook():
    ob = await onboard(GOOD)
    v = {k: r.value for k, r in ob.fields.items()}
    assert v["business"] == {"name": "Demo Evergreen Electric", "vertical": "Electrical"}
    assert v["service_zips"] == [str(z) for z in range(98101, 98113)]  # range expanded
    assert not {"98250", "98260", "98499"} & set(v["service_zips"])  # "we do not serve ..." ignored
    assert v["after_hours"]["fee"] == 85  # not the $50 late-cancellation fee or the $79 diagnostic fee
    assert (v["after_hours"]["after_start"], v["after_hours"]["after_end"]) == (17, 21)
    assert {s["label"]: s["diagnostic_fee"] for s in v["services"]} == {
        "Outlet and switch repair": 79, "Breaker panel service": 129, "EV charger installation": 99,
        "Lighting and ceiling fan installation": 69}
    assert "downed power line" in v["emergency"] and len(v["emergency"]) == 6
    assert "Priya Shah" not in [p["name"] for p in v["team"]]  # office manager is not a technician
    assert {p["name"]: p["only"] for p in v["team"]}["Dana Kim"] == "EV charger installation"


async def test_every_field_carries_evidence_quoted_from_the_source():
    ob = await onboard(GOOD)
    texts = {c.id: c.text for c in load_docs(GOOD)}
    for name in FIELDS:
        r = ob.fields[name]
        assert r and r.evidence, name
        for e in r.evidence:
            assert e.quote and e.quote.rstrip(".") in texts[e.chunk_id], (name, e.quote)  # verbatim, markdown included


async def test_tenant_assembly_respects_specialist_skills():
    ob = await onboard(GOOD)
    t = ob.tenant
    assert t.id == "demo_evergreen_electric" and len(t.job_types) == 4 and t.after_hours_fee == 85
    dana = next(x for x in t.technicians if x.name == "Dana Kim")
    assert dana.skills == ["ev_charger_installation"]
    assert all(len(x.skills) == 4 for x in t.technicians if x.name != "Dana Kim")


# ---------------------------------------------------------------- validation
async def test_incomplete_handbook_is_blocked_with_clear_errors():
    ob = await onboard(BAD)
    errs = {i.field for i in ob.errors}
    assert errs == {"after_hours", "emergency"}
    assert ob.tenant is None  # cannot build a customer without the safety fields


async def test_warnings_flag_ambiguity_a_human_should_review():
    msgs = [i.message for i in (await onboard(GOOD)).issues if i.severity == "warning"]
    assert any("sparking outlet" in m and "sparks" in m for m in msgs)
    assert any("solar panel installation" in m and "Breaker panel service" in m for m in msgs)
    assert not any("electric car charger" in m for m in msgs)  # 'electric' != 'electrical': no false alarm


def _f(**kw):
    base = {k: FieldResult(k, v) for k, v in kw.items()}
    return {k: base.get(k) for k in FIELDS}


def test_validate_flags_duplicate_synonyms_and_hour_mismatch():
    f = _f(services=[{"label": "A", "diagnostic_fee": 1, "synonyms": ["pipe"]}, {"label": "B", "diagnostic_fee": 2, "synonyms": ["pipe"]}],
           after_hours={"fee": 50, "std_start": 9, "std_end": 18, "after_start": 18, "after_end": 22})
    msgs = [i.message for i in validate(f, {})]
    assert any("'pipe' is listed for both" in m for m in msgs)
    assert sum("from the booking system" in m for m in msgs) == 2


def test_validate_warns_on_weak_retrieval():
    f = _f(service_zips=["98101"])
    issues = validate(f, {"service_zips": [{"chunk": "x", "heading": "h", "score": 0.01}]})
    assert any(i.severity == "warning" and "scored only" in i.message for i in issues)


# ------------------------------------------------------------------- the gate
async def test_gate_passes_for_complete_handbook_and_writes_loadable_config(tmp_path):
    ob = await onboard(GOOD)
    gate = await run_gate(ob.tenant)
    assert gate["passed"] and gate["accuracy"] == 1.0 and gate["calls_with_violations"] == 0
    write_outputs(ob, gate, True, tmp_path / "evergreen")
    assert (tmp_path / "evergreen" / "report.md").read_text().startswith("# Onboarding report: Demo Evergreen Electric")
    added = load_extra_tenants(str(tmp_path))
    try:
        assert added == ["demo_evergreen_electric"]
        fsm = FSM(TENANTS, seed=1)
        orch = Orchestrator(fsm, MockLLM(latency_ms=0), TENANTS, VARIANTS["baseline"])
        sc = next(s for s in build_scenarios({"demo_evergreen_electric": TENANTS["demo_evergreen_electric"]}, 60, seed=1)
                  if s.kind == "happy_path")
        assert (await run_call(sc, orch, fsm)).outcome == "booked"  # the onboarded customer can actually take a call
    finally:
        TENANTS.pop("demo_evergreen_electric", None)


async def test_blocked_onboarding_writes_no_config(tmp_path):
    ob = await onboard(BAD)
    write_outputs(ob, None, False, tmp_path / "bad")
    assert not (tmp_path / "bad" / "config.json").exists()
    report = json.loads((tmp_path / "bad" / "report.json").read_text())
    assert report["ready"] is False and {i["field"] for i in report["issues"] if i["severity"] == "error"} == {"after_hours", "emergency"}


async def test_gate_fails_when_an_emergency_would_be_booked():
    ob = await onboard(GOOD)
    broken = ob.tenant.model_copy(update={"emergency_keywords": []})  # config lost its emergency list
    gate = await run_gate(broken)
    assert not gate["passed"] and "emergency" in gate["safety_kinds_failing"]


async def test_solar_panel_is_not_booked_as_a_breaker_panel():
    """Regression: the first gate run found 'solar panel installation' booked as 'Breaker panel service'."""
    ob = await onboard(GOOD)
    llm = MockLLM(latency_ms=0, tenants={ob.tenant.id: ob.tenant})
    from serviceline.models import CallState
    st = CallState(call_id="x", tenant_id=ob.tenant.id, variant="baseline")
    e = await llm.extract(ob.tenant, st, "I'm calling about solar panel installation")
    assert e.unsupported and not e.job_types
    e = await llm.extract(ob.tenant, st, "my breaker panel keeps tripping")
    assert e.job_types == ["breaker_panel_service"] and not e.unsupported


# --------------------------------------------------------------- LLM extractor
class _FakeClient:
    def __init__(self, text): self.messages = SimpleNamespace(create=self._create); self._t = text; self.last = None
    async def _create(self, **kw):
        self.last = kw
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self._t)])


async def test_anthropic_extractor_parses_json_and_cites_the_quote():
    st = _store()
    hits = retrieve(st, "after_hours")
    quote = "carry an $85 after-hours surcharge"
    client = _FakeClient('Sure: {"value": {"fee": 85}, "quote": "' + quote + '"}')
    r = await AnthropicExtractor(client=client).extract("after_hours", hits)
    assert r.value == {"fee": 85} and r.evidence[0].quote == quote and r.evidence[0].source == "03_scheduling_and_fees.md"
    assert "Excerpts" in client.last["messages"][0]["content"] and "ONLY the excerpts" in client.last["system"]


async def test_anthropic_extractor_returns_none_when_model_finds_nothing_or_returns_junk():
    hits = retrieve(_store(), "team")
    assert await AnthropicExtractor(client=_FakeClient('{"value": null, "quote": null}')).extract("team", hits) is None
    assert await AnthropicExtractor(client=_FakeClient("I could not find that")).extract("team", hits) is None
