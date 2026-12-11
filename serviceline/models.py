"""Shared data models for ServiceLine."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Day = Literal["today", "tomorrow", "any"]
Window = Literal["morning", "afternoon", "evening", "any"]
Stage = Literal["collecting", "offered", "booked", "ended"]
Outcome = Literal[
    "booked",
    "declined_area",  # caller is outside the service area
    "declined_job",  # work type the business does not do
    "escalated",  # handed to a human (emergency, request, or no capacity)
    "declined_price",  # caller walked after hearing the diagnostic fee
    "declined_fee",  # caller walked after hearing the after-hours surcharge
    "declined_slot",  # caller ended the call without a booking
    "abandoned",  # hit the turn limit
]
Intent = Literal["accept", "reject", "decline", "price_question", "human_request", "none"]


# ---------------------------------------------------------------- tenants
class JobType(BaseModel):
    key: str
    label: str
    synonyms: list[str]  # lowercase words/phrases the caller might use
    example_phrases: list[str]  # used by the simulated callers
    diagnostic_fee: int


class Technician(BaseModel):
    id: str
    name: str
    skills: list[str]


class Tenant(BaseModel):
    id: str
    name: str
    vertical: str
    job_types: dict[str, JobType]
    service_zips: list[str]
    after_hours_fee: int
    emergency_keywords: list[str]
    emergency_phrases: list[str]  # what a caller might say in an emergency
    technicians: list[Technician]
    unsupported_terms: list[str] = Field(default_factory=list)  # words meaning "work we don't do"
    unsupported_phrases: list[str] = Field(default_factory=list)  # what a caller might say when asking for it


# -------------------------------------------------------------------- fsm
class Slot(BaseModel):
    tenant_id: str
    tech_id: str
    day: int  # 0 = today, 1 = tomorrow, 2 = day after
    hour: int  # start hour, 24h clock
    after_hours: bool
    fee: int  # after-hours surcharge, 0 if none

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.tech_id, self.day, self.hour)


class Job(BaseModel):
    id: str
    tenant_id: str
    customer_name: str
    phone: str
    zip: str
    job_types: list[str]
    slot: Slot
    notes: str = ""


# ------------------------------------------------------------------- call
class Slots(BaseModel):
    """Information gathered from the caller so far."""

    name: str | None = None
    phone: str | None = None
    zip: str | None = None
    job_types: list[str] = Field(default_factory=list)
    day: Day | None = None
    window: Window | None = None


class Extraction(BaseModel):
    """What the intake step pulled out of one caller utterance."""

    name: str | None = None
    phone: str | None = None
    zip: str | None = None
    job_types: list[str] = Field(default_factory=list)
    day: Day | None = None
    window: Window | None = None
    intent: Intent = "none"
    emergency: bool = False
    unsupported: bool = False  # caller asked for work this business does not do
    zip_unclear: bool = False  # caller gave digits but not a full zip


class Turn(BaseModel):
    role: Literal["agent", "caller"]
    text: str
    latency_ms: float | None = None


class CallState(BaseModel):
    call_id: str
    tenant_id: str
    variant: str
    stage: Stage = "collecting"
    slots: Slots = Field(default_factory=Slots)
    transcript: list[Turn] = Field(default_factory=list)
    outcome: Outcome | None = None
    offered: Slot | None = None
    rejected: list[tuple[int, int]] = Field(default_factory=list)  # (day, hour)
    fee_disclosed: bool = False
    price_disclosed: bool = False
    last_asked: list[str] = Field(default_factory=list)
    ask_counts: dict[str, int] = Field(default_factory=dict)
    job_id: str | None = None
    now_hour: int = 10


class Directive(BaseModel):
    """A decision from the agent logic that the LLM turns into speech."""

    kind: str
    data: dict = Field(default_factory=dict)
