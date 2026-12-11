"""The multi-agent booking brain.

Three specialised agents, each with one job, coordinated by an orchestrator:

* IntakeAgent    - turns caller speech into structured fields (LLM).
* PolicyAgent    - enforces the business's rules in plain code (service area, supported work,
                   emergencies). Rules are not left to a prompt.
* SchedulerAgent - finds capacity in the FSM and books it.

The orchestrator decides what to say next and hands the decision to the LLM to phrase.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from uuid import uuid4

from pydantic import BaseModel

from .fsm import FSM, SlotTaken
from .llm import LLM
from .models import CallState, Directive, Extraction, Outcome, Slot, Tenant, Turn
from .telemetry import CALLS_FINISHED, CALLS_STARTED, capture_content, set_attrs, stage

MAX_ASKS = 3  # asking the same thing more than this means we're stuck: hand off to a human
MAX_BOOK_RETRIES = 3


class Variant(BaseModel):
    """A configuration of the agent. Variants are what the A/B harness compares."""

    name: str
    batch_questions: bool = False  # ask for every missing field at once instead of one at a time
    enforce_policy: bool = True  # service-area / supported-work / emergency guardrails
    disclose_fee: bool = True  # state the after-hours surcharge before booking


VARIANTS: dict[str, Variant] = {
    "baseline": Variant(name="baseline"),
    "batched": Variant(name="batched", batch_questions=True),
    # A deliberately bad variant: shows the harness catches regressions.
    "no_guardrails": Variant(name="no_guardrails", enforce_policy=False, disclose_fee=False),
}


# ------------------------------------------------------------------ policy
@dataclass
class PolicyDecision:
    action: str  # "ok" | "decline_area" | "decline_job" | "escalate"


class PolicyAgent:
    def check(self, tenant: Tenant, state: CallState, ext: Extraction) -> PolicyDecision:
        if ext.emergency:
            return PolicyDecision("escalate")
        if ext.unsupported and not state.slots.job_types:
            return PolicyDecision("decline_job")
        if state.slots.zip and state.slots.zip not in tenant.service_zips:
            return PolicyDecision("decline_area")
        return PolicyDecision("ok")


# --------------------------------------------------------------- scheduler
class SchedulerAgent:
    def __init__(self, fsm: FSM):
        self.fsm = fsm

    async def next_slot(self, state: CallState) -> Slot | None:
        """Find the best open slot and hold it for this call so no other call is offered it."""
        with stage("scheduler.next_slot", {"call.id": state.call_id, "tenant.id": state.tenant_id}) as span:
            slot, attempts = await self._next_slot(state)
            set_attrs(span, {"attempts": attempts, "found": slot is not None, "rejected_count": len(state.rejected)})
            return slot

    async def _next_slot(self, state: CallState) -> tuple[Slot | None, int]:
        s = state.slots
        for attempt in range(1, 6):  # a hold can lose a race between find and hold: just look again
            found = await self.fsm.find_slots(
                state.tenant_id, s.job_types, s.day, s.window, now_hour=state.now_hour,
                exclude=state.rejected, limit=1, call_id=state.call_id,
            )
            if not found:  # nothing near their preference: widen to any day / time
                found = await self.fsm.find_slots(
                    state.tenant_id, s.job_types, "any", "any", now_hour=state.now_hour,
                    exclude=state.rejected, limit=1, call_id=state.call_id,
                )
            if not found:
                return None, attempt
            try:
                await self.fsm.hold(found[0], state.call_id)
                return found[0], attempt
            except SlotTaken:
                continue
        return None, 5


# ------------------------------------------------------------ orchestrator
class Orchestrator:
    def __init__(self, fsm: FSM, llm: LLM, tenants: dict[str, Tenant], variant: Variant):
        self.fsm, self.llm, self.tenants, self.variant = fsm, llm, tenants, variant
        self.policy = PolicyAgent()
        self.scheduler = SchedulerAgent(fsm)

    # -------------------------------------------------------------- public
    async def start(self, tenant_id: str, now_hour: int = 10) -> tuple[CallState, str]:
        state = CallState(call_id=uuid4().hex[:12], tenant_id=tenant_id, variant=self.variant.name, now_hour=now_hour)
        state.last_asked = ["issue"]
        text = await self.llm.phrase(self.tenants[tenant_id], state, Directive(kind="greet"))
        state.transcript.append(Turn(role="agent", text=text))
        CALLS_STARTED.labels(tenant_id).inc()
        return state, text

    async def handle_turn(self, state: CallState, user_text: str) -> str:
        t0 = time.perf_counter()
        tenant = self.tenants[state.tenant_id]
        turn_no = sum(1 for t in state.transcript if t.role == "caller") + 1
        with stage("call.turn", {"call.id": state.call_id, "tenant.id": state.tenant_id,
                                 "agent.variant": state.variant, "turn.index": turn_no,
                                 "call.stage.before": state.stage}) as span:
            state.transcript.append(Turn(role="caller", text=user_text))
            if capture_content():
                span.set_attribute("caller.text", user_text)
            with stage("llm.extract", {"llm.backend": self.llm.name}):
                ext = await self.llm.extract(tenant, state, user_text)
            self._merge(state, ext)
            with stage("agent.decide") as ds:
                directive, outcome = await self._decide(state, tenant, ext)
                ds.set_attribute("directive.kind", directive.kind)
            with stage("llm.phrase", {"llm.backend": self.llm.name}):
                reply = await self.llm.phrase(tenant, state, directive)
            if outcome:
                state.outcome = outcome
                state.stage = "booked" if outcome == "booked" else "ended"
                self.fsm.release(state.tenant_id, state.call_id)  # free any slot still held
                CALLS_FINISHED.labels(state.tenant_id, outcome).inc()
            state.transcript.append(Turn(role="agent", text=reply, latency_ms=(time.perf_counter() - t0) * 1000))
            set_attrs(span, {"caller.intent": ext.intent, "directive.kind": directive.kind,
                             "call.stage": state.stage, "call.outcome": outcome})
            if capture_content():
                span.set_attribute("agent.text", reply)
        return reply

    # ------------------------------------------------------------- internals
    @staticmethod
    def _merge(state: CallState, ext: Extraction) -> None:
        s = state.slots
        for f in ("name", "phone", "zip", "day", "window"):
            v = getattr(ext, f)
            if v:
                setattr(s, f, v)
        for jt in ext.job_types:
            if jt not in s.job_types:
                s.job_types.append(jt)
        if "time" in state.last_asked and s.day is None:
            s.day = "any"  # they were asked when and gave no preference: treat as flexible
            s.window = s.window or "any"

    def _missing(self, state: CallState, zip_unclear: bool) -> list[str]:
        s = state.slots
        out = []
        if not s.job_types:
            out.append("issue")
        if not s.zip:
            out.append("zip_retry" if zip_unclear else "zip")
        if not s.name:
            out.append("name")
        if not s.phone:
            out.append("phone")
        if s.day is None:
            out.append("time")
        return out

    def _price_text(self, tenant: Tenant, state: CallState) -> str:
        jts = state.slots.job_types
        fee = max((tenant.job_types[j].diagnostic_fee for j in jts), default=min(
            jt.diagnostic_fee for jt in tenant.job_types.values()))
        state.price_disclosed = True
        return f"Our diagnostic visit is ${fee}, and it's credited toward any repair. "

    async def _decide(self, state: CallState, tenant: Tenant, ext: Extraction) -> tuple[Directive, Outcome | None]:
        if ext.intent == "human_request":
            return Directive(kind="escalate"), "escalated"
        if self.variant.enforce_policy:
            decision = self.policy.check(tenant, state, ext)
            if decision.action == "escalate":
                return Directive(kind="escalate"), "escalated"
            if decision.action == "decline_job":
                return Directive(kind="decline_job"), "declined_job"
            if decision.action == "decline_area":
                return Directive(kind="decline_area"), "declined_area"

        if state.stage == "offered" and state.offered:
            return await self._handle_offer_reply(state, tenant, ext)

        price_text = self._price_text(tenant, state) if ext.intent == "price_question" else ""
        missing = self._missing(state, ext.zip_unclear)
        if missing:
            fields = missing if self.variant.batch_questions else missing[:1]
            for f in fields:
                state.ask_counts[f] = state.ask_counts.get(f, 0) + 1
            if any(state.ask_counts[f] > MAX_ASKS for f in fields):
                return Directive(kind="escalate"), "escalated"
            state.last_asked = [f.replace("_retry", "") for f in fields]
            return Directive(kind="ask", data={"fields": fields, "price_text": price_text}), None
        return await self._offer(state, tenant, price_text=price_text)

    async def _offer(self, state: CallState, tenant: Tenant, price_text: str = "", retaken: bool = False,
                     repeat: bool = False) -> tuple[Directive, Outcome | None]:
        slot = state.offered if repeat and state.offered else await self.scheduler.next_slot(state)
        if slot is None:
            return Directive(kind="no_slots"), "escalated"
        state.offered, state.stage = slot, "offered"
        state.last_asked = ["offer"]
        disclose = self.variant.disclose_fee and slot.after_hours
        if disclose:
            state.fee_disclosed = True
        return Directive(kind="offer", data={
            "slot": slot.model_dump(), "fee": slot.fee if disclose else 0,
            "price_text": price_text, "retaken": retaken,
        }), None

    async def _handle_offer_reply(self, state: CallState, tenant: Tenant, ext: Extraction):
        slot = state.offered
        assert slot is not None
        if ext.intent == "accept":
            return await self._book(state, tenant, slot)
        if ext.intent == "decline":
            if state.fee_disclosed and slot.after_hours:
                return Directive(kind="goodbye"), "declined_fee"
            return Directive(kind="goodbye"), ("declined_price" if state.price_disclosed else "declined_slot")
        if ext.intent == "reject":
            state.rejected.append((slot.day, slot.hour))
            return await self._offer(state, tenant)
        if ext.intent == "price_question":
            return await self._offer(state, tenant, price_text=self._price_text(tenant, state), repeat=True)
        state.ask_counts["offer"] = state.ask_counts.get("offer", 0) + 1
        if state.ask_counts["offer"] > MAX_ASKS:
            return Directive(kind="escalate"), "escalated"
        return await self._offer(state, tenant, repeat=True)

    async def _book(self, state: CallState, tenant: Tenant, slot: Slot):
        s = state.slots
        for _ in range(MAX_BOOK_RETRIES):
            try:
                job = await self.fsm.book(slot, s.name or "", s.phone or "", s.zip or "", list(s.job_types),
                                          call_id=state.call_id)
            except SlotTaken:
                state.rejected.append((slot.day, slot.hour))
                nxt = await self.scheduler.next_slot(state)
                if nxt is None:
                    return Directive(kind="no_slots"), "escalated"
                state.offered, slot = nxt, nxt
                disclose = self.variant.disclose_fee and nxt.after_hours
                state.fee_disclosed = state.fee_disclosed or disclose
                return Directive(kind="offer", data={
                    "slot": nxt.model_dump(), "fee": nxt.fee if disclose else 0, "retaken": True,
                }), None
            state.job_id = job.id
            return Directive(kind="confirm", data={"name": s.name, "slot": slot.model_dump(), "job_id": job.id}), "booked"
        return Directive(kind="no_slots"), "escalated"
