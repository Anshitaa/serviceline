"""A mock field-service-management system (the kind of CRM/FSM Netic-style agents book into).

Slots are 1-hour windows over the next three days, 8:00-21:00. Hours from 17:00 are
after-hours and carry a surcharge. Booking is atomic per tenant, so concurrent calls
can never double-book a technician.
"""
from __future__ import annotations

import asyncio
import random
import time
from collections import defaultdict

from .models import Day, Job, Slot, Tenant, Window
from .telemetry import SLOT_CONFLICTS, stage

DAYS = (0, 1, 2)
HOURS = range(8, 21)
AFTER_HOURS_START = 17
HOLD_TTL_S = 120.0  # an offered slot is reserved for the offering call this long
WINDOWS: dict[str, tuple[int, int]] = {"morning": (8, 12), "afternoon": (12, 17), "evening": (17, 21)}


class SlotTaken(Exception):
    """Raised when a slot was booked by someone else between offer and booking."""

    expected = True  # losing a race is normal operation, not a span error


class FSM:
    def __init__(self, tenants: dict[str, Tenant], seed: int = 0, utilization: float = 0.0):
        self.tenants = tenants
        self._booked: dict[str, set[tuple[str, int, int]]] = defaultdict(set)
        # soft reservations: key -> (call_id, expires_at). Without them, concurrent callers
        # are all offered the same "first free" slot and collide when they accept.
        self._holds: dict[str, dict[tuple[str, int, int], tuple[str, float]]] = defaultdict(dict)
        self._locks = {tid: asyncio.Lock() for tid in tenants}
        self.jobs: dict[str, Job] = {}
        self._counter = 0
        if utilization > 0:
            self._prebook(utilization, random.Random(seed))

    # ------------------------------------------------------------ helpers
    def _prebook(self, fraction: float, rng: random.Random) -> None:
        for tid, tenant in self.tenants.items():
            cells = [(t.id, d, h) for t in tenant.technicians for d in DAYS for h in HOURS]
            for cell in rng.sample(cells, int(len(cells) * fraction)):
                self._booked[tid].add(cell)

    def _score(self, day: int, hour: int, day_pref: Day | None, window_pref: Window | None) -> tuple:
        want_day = {"today": 0, "tomorrow": 1}.get(day_pref or "any")
        day_dist = day if want_day is None else abs(day - want_day)
        win = WINDOWS.get(window_pref or "any")
        if win is None:
            hour_dist = 0
        else:
            hour_dist = 0 if win[0] <= hour < win[1] else min(abs(hour - win[0]), abs(hour - (win[1] - 1)))
        return (day_dist, hour_dist, day, hour)

    def _is_free(self, tenant_id: str, key: tuple[str, int, int], call_id: str | None) -> bool:
        if key in self._booked[tenant_id]:
            return False
        held = self._holds[tenant_id].get(key)
        return not (held and held[0] != call_id and held[1] > time.monotonic())

    def _free_tech(self, tenant: Tenant, job_types: list[str], day: int, hour: int, call_id: str | None) -> str | None:
        for tech in tenant.technicians:
            if all(jt in tech.skills for jt in job_types) and self._is_free(tenant.id, (tech.id, day, hour), call_id):
                return tech.id
        return None

    # ---------------------------------------------------------------- api
    async def find_slots(
        self,
        tenant_id: str,
        job_types: list[str],
        day_pref: Day | None = "any",
        window_pref: Window | None = "any",
        now_hour: int = 10,
        exclude: list[tuple[int, int]] | None = None,
        limit: int = 1,
        call_id: str | None = None,
    ) -> list[Slot]:
        with stage("fsm.find_slots", {"tenant.id": tenant_id, "day_pref": day_pref, "window_pref": window_pref}) as span:
            out = await self._find_slots(tenant_id, job_types, day_pref, window_pref, now_hour, exclude, limit, call_id)
            span.set_attribute("slots.found", len(out))
            return out

    async def _find_slots(self, tenant_id, job_types, day_pref, window_pref, now_hour, exclude, limit, call_id):
        await asyncio.sleep(0)  # yield, like a network call
        tenant = self.tenants[tenant_id]
        exclude_set = set(exclude or [])
        cands = [
            (d, h) for d in DAYS for h in HOURS
            if not (d == 0 and h <= now_hour) and (d, h) not in exclude_set
        ]
        cands.sort(key=lambda c: self._score(c[0], c[1], day_pref, window_pref))
        out: list[Slot] = []
        for d, h in cands:
            tech = self._free_tech(tenant, job_types, d, h, call_id)
            if tech is None:
                continue
            after = h >= AFTER_HOURS_START
            out.append(Slot(tenant_id=tenant_id, tech_id=tech, day=d, hour=h, after_hours=after,
                            fee=tenant.after_hours_fee if after else 0))
            if len(out) >= limit:
                break
        return out

    async def hold(self, slot: Slot, call_id: str) -> None:
        """Reserve a slot for this call (replacing any earlier hold it had). Raises SlotTaken if unavailable."""
        with stage("fsm.hold", {"tenant.id": slot.tenant_id, "slot.day": slot.day, "slot.hour": slot.hour}) as span:
            async with self._locks[slot.tenant_id]:
                if not self._is_free(slot.tenant_id, slot.key, call_id):
                    span.set_attribute("fsm.conflict", True)
                    SLOT_CONFLICTS.labels(slot.tenant_id, "hold").inc()
                    raise SlotTaken(slot.key)
                self._release_locked(slot.tenant_id, call_id)
                self._holds[slot.tenant_id][slot.key] = (call_id, time.monotonic() + HOLD_TTL_S)

    def _release_locked(self, tenant_id: str, call_id: str) -> None:
        holds = self._holds[tenant_id]
        for k in [k for k, (cid, _) in holds.items() if cid == call_id]:
            del holds[k]

    def release(self, tenant_id: str, call_id: str) -> None:
        self._release_locked(tenant_id, call_id)

    async def book(self, slot: Slot, customer_name: str, phone: str, zip_code: str,
                   job_types: list[str], notes: str = "", call_id: str | None = None) -> Job:
        with stage("fsm.book", {"tenant.id": slot.tenant_id, "slot.day": slot.day, "slot.hour": slot.hour,
                                "slot.after_hours": slot.after_hours}) as span:
            async with self._locks[slot.tenant_id]:
                if not self._is_free(slot.tenant_id, slot.key, call_id):
                    span.set_attribute("fsm.conflict", True)
                    SLOT_CONFLICTS.labels(slot.tenant_id, "book").inc()
                    raise SlotTaken(slot.key)
                if call_id:
                    self._release_locked(slot.tenant_id, call_id)
                self._booked[slot.tenant_id].add(slot.key)
                self._counter += 1
                job = Job(id=f"J-{self._counter:06d}", tenant_id=slot.tenant_id, customer_name=customer_name,
                          phone=phone, zip=zip_code, job_types=job_types, slot=slot, notes=notes)
                self.jobs[job.id] = job
                span.set_attribute("job.id", job.id)
                return job

    def double_bookings(self) -> int:
        """Invariant check: a technician must never hold two jobs in the same hour."""
        seen: set[tuple[str, int, int]] = set()
        dupes = 0
        for job in self.jobs.values():
            if job.slot.key in seen:
                dupes += 1
            seen.add(job.slot.key)
        return dupes
