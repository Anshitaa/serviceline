"""Three synthetic customers. All names, zips and prices are fictional demo data."""
from __future__ import annotations

from .models import JobType, Technician, Tenant

OUT_OF_AREA_ZIP = "99501"

# Words for work none of the demo businesses do.
GLOBAL_UNSUPPORTED = ["roof", "roofing", "pool", "dishwasher", "dryer", "washing machine", "fence", "lawn"]


def _jt(key, label, synonyms, phrases, fee) -> JobType:
    return JobType(key=key, label=label, synonyms=synonyms, example_phrases=phrases, diagnostic_fee=fee)


HVAC = Tenant(
    id="demo_hvac",
    name="Demo Comfort Heating and Air",
    vertical="HVAC",
    job_types={
        "ac_repair": _jt(
            "ac_repair", "AC repair",
            ["ac", "a/c", "air conditioner", "air conditioning", "not cooling", "blowing warm"],
            ["my AC stopped cooling", "the air conditioner is blowing warm air"], 89,
        ),
        "heating_repair": _jt(
            "heating_repair", "heating repair",
            ["furnace", "heater", "heat pump", "no heat", "not heating"],
            ["my furnace won't turn on", "there's no heat in the house"], 89,
        ),
        "tune_up": _jt(
            "tune_up", "seasonal tune-up",
            ["tune-up", "tune up", "maintenance", "checkup", "check-up"],
            ["I'd like to schedule a maintenance tune-up"], 69,
        ),
    },
    service_zips=[f"8500{i}" for i in range(1, 9)],
    after_hours_fee=75,
    emergency_keywords=["smell gas", "gas leak", "carbon monoxide", "smoke"],
    emergency_phrases=["I smell gas near my furnace", "our carbon monoxide alarm is going off"],
    technicians=[Technician(id=f"hvac-t{i}", name=f"Tech {i}", skills=["ac_repair", "heating_repair", "tune_up"]) for i in range(1, 5)],
)

PLUMBING = Tenant(
    id="demo_plumbing",
    name="Demo Blue Wave Plumbing",
    vertical="Plumbing",
    job_types={
        "drain_clog": _jt(
            "drain_clog", "drain clearing",
            ["clog", "clogged", "drain", "backed up", "won't drain"],
            ["my kitchen drain is clogged", "the shower won't drain"], 79,
        ),
        "leak_repair": _jt(
            "leak_repair", "leak repair",
            ["leak", "leaking", "dripping", "drip"],
            ["there's a leak under my sink", "the faucet keeps dripping"], 89,
        ),
        "water_heater": _jt(
            "water_heater", "water heater service",
            ["water heater", "no hot water", "hot water"],
            ["my water heater stopped working", "we have no hot water"], 99,
        ),
    },
    service_zips=[f"3030{i}" for i in range(1, 9)],
    after_hours_fee=95,
    emergency_keywords=["burst pipe", "flooding", "sewage", "sewer backup"],
    emergency_phrases=["I think we have a burst pipe and water is everywhere", "there's sewage coming up through the floor"],
    technicians=[Technician(id=f"plmb-t{i}", name=f"Tech {i}", skills=["drain_clog", "leak_repair", "water_heater"]) for i in range(1, 4)],
)

PEST = Tenant(
    id="demo_pest",
    name="Demo Pest Guard",
    vertical="Pest control",
    job_types={
        "general_pest": _jt(
            "general_pest", "general pest treatment",
            ["ants", "roaches", "cockroaches", "spiders", "bugs", "pests"],
            ["we have ants all over the kitchen", "I'm seeing roaches in the garage"], 59,
        ),
        "rodent": _jt(
            "rodent", "rodent control",
            ["mice", "mouse", "rats", "rodent", "rodents"],
            ["I think there are mice in the attic", "we heard rats in the walls"], 79,
        ),
        "termite": _jt(
            "termite", "termite inspection",
            ["termite", "termites"],
            ["I found termites in the garage"], 99,
        ),
    },
    service_zips=[f"7700{i}" for i in range(1, 9)],
    after_hours_fee=60,
    emergency_keywords=["wasp nest", "bee swarm", "allergic reaction", "stung"],
    emergency_phrases=["there's a huge wasp nest and my kid is allergic", "a bee swarm just landed on our porch"],
    technicians=[Technician(id=f"pest-t{i}", name=f"Tech {i}", skills=["general_pest", "rodent", "termite"]) for i in range(1, 4)],
)

TENANTS: dict[str, Tenant] = {t.id: t for t in (HVAC, PLUMBING, PEST)}


def load_extra_tenants(path: str | None = None) -> list[str]:
    """Register onboarded tenants from <path>/*/config.json (default: $SERVICELINE_TENANTS_DIR). Returns ids added."""
    import os
    from pathlib import Path

    root = path or os.environ.get("SERVICELINE_TENANTS_DIR")
    added: list[str] = []
    if not root:
        return added
    for cfg in sorted(Path(root).glob("*/config.json")):
        tenant = Tenant.model_validate_json(cfg.read_text())
        TENANTS[tenant.id] = tenant
        added.append(tenant.id)
    return added
