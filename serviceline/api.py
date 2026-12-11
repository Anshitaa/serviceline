"""HTTP API: run a call turn by turn over text, inspect tenants/slots/jobs, read the latest eval run.

    uvicorn serviceline.api:app --reload
    SERVICELINE_LLM=anthropic uvicorn serviceline.api:app   # real model (needs ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import make_asgi_app
from pydantic import BaseModel

from .agents import VARIANTS, Orchestrator
from .fsm import FSM
from .llm import make_llm
from .models import CallState
from .runs import RUNS_DIR, dashboard_view, failed_calls, load_latest
from .telemetry import setup_telemetry
from .tenants import TENANTS, load_extra_tenants
from .voice.providers import VoiceConfigError, make_voice_providers
from .voice.session import VoiceSession

log = logging.getLogger("serviceline")

load_extra_tenants()  # onboarded customers, if $SERVICELINE_TENANTS_DIR is set
app = FastAPI(title="ServiceLine", version="0.1.0")
setup_telemetry(app)
app.mount("/metrics", make_asgi_app())  # Prometheus scrape endpoint
fsm = FSM(TENANTS, seed=1, utilization=0.3)
llm = make_llm()
_calls: dict[str, tuple[Orchestrator, CallState]] = {}


class StartCall(BaseModel):
    tenant_id: str
    variant: str = "baseline"


class Turn(BaseModel):
    text: str


@app.get("/healthz")
async def healthz():
    """Liveness: the process is up."""
    return {"ok": True, "llm": llm.name}


@app.get("/readyz")
async def readyz():
    """Readiness: tenants are loaded and the booking system answers."""
    ok = bool(TENANTS) and bool(await fsm.find_slots(next(iter(TENANTS)), [next(iter(next(iter(TENANTS.values())).job_types))]))
    if not ok:
        raise HTTPException(503, "not ready")
    return {"ready": True, "tenants": len(TENANTS)}


@app.get("/v1/tenants")
async def tenants():
    return [{"id": t.id, "name": t.name, "vertical": t.vertical, "job_types": list(t.job_types),
             "after_hours_fee": t.after_hours_fee} for t in TENANTS.values()]


@app.get("/v1/tenants/{tenant_id}/slots")
async def slots(tenant_id: str, job_type: str, day: str = "any", window: str = "any", limit: int = 5):
    if tenant_id not in TENANTS or job_type not in TENANTS[tenant_id].job_types:
        raise HTTPException(404, "unknown tenant or job type")
    return await fsm.find_slots(tenant_id, [job_type], day, window, limit=limit)  # type: ignore[arg-type]


@app.get("/v1/jobs")
async def jobs():
    return list(fsm.jobs.values())


@app.post("/v1/calls")
async def start_call(body: StartCall):
    if body.tenant_id not in TENANTS or body.variant not in VARIANTS:
        raise HTTPException(404, "unknown tenant or variant")
    orch = Orchestrator(fsm, llm, TENANTS, VARIANTS[body.variant])
    state, greeting = await orch.start(body.tenant_id)
    _calls[state.call_id] = (orch, state)
    return {"call_id": state.call_id, "reply": greeting, "stage": state.stage}


@app.post("/v1/calls/{call_id}/turn")
async def turn(call_id: str, body: Turn):
    if call_id not in _calls:
        raise HTTPException(404, "unknown call")
    orch, state = _calls[call_id]
    if state.stage in ("booked", "ended"):
        raise HTTPException(409, f"call already finished: {state.outcome}")
    t0 = time.perf_counter()
    reply = await orch.handle_turn(state, body.text)
    ms = (time.perf_counter() - t0) * 1000
    log.info("turn handled latency_ms=%.0f stage=%s", ms, state.stage,
             extra={"call_id": call_id, "tenant": state.tenant_id, "turn": len(state.transcript) // 2,
                    "outcome": state.outcome})
    return {"reply": reply, "stage": state.stage, "outcome": state.outcome, "job_id": state.job_id,
            "latency_ms": round(ms, 1)}


@app.get("/v1/calls/{call_id}")
async def get_call(call_id: str):
    if call_id not in _calls:
        raise HTTPException(404, "unknown call")
    return _calls[call_id][1]


def _latest_or_404() -> dict:
    run = load_latest()
    if run is None:
        raise HTTPException(404, "no eval run yet: python -m serviceline.harness")
    return run


@app.get("/v1/runs/latest")
async def latest_run():
    """The full run, including every transcript (large). The dashboard uses /view and /failures instead."""
    return _latest_or_404()


@app.get("/v1/runs/latest/view")
async def latest_run_view():
    return dashboard_view(_latest_or_404())


@app.get("/v1/runs/latest/failures")
async def latest_run_failures(variant: str, kind: str | None = None, limit: int = 50):
    run = _latest_or_404()
    if variant not in run["variants"]:
        raise HTTPException(404, f"variant not in run: {list(run['variants'])}")
    return failed_calls(run, variant, kind, min(limit, 200))


# --------------------------------------------------------------- dashboard
_dist = Path(__file__).resolve().parent.parent / "dashboard" / "dist"
if _dist.exists():  # built with: cd dashboard && npm run build
    app.mount("/dashboard", StaticFiles(directory=_dist, html=True), name="dashboard")


# ------------------------------------------------------------------- voice
@app.get("/voice")
async def voice_page():
    return FileResponse(Path(__file__).parent / "static" / "voice.html")


@app.websocket("/v1/voice/{tenant_id}")
async def voice_ws(ws: WebSocket, tenant_id: str, variant: str = "baseline"):
    """Binary frames in = caller audio (16 kHz mono PCM16). Out = agent audio (same format) plus JSON events."""
    await ws.accept()
    if tenant_id not in TENANTS or variant not in VARIANTS:
        await ws.send_json({"type": "error", "message": "unknown tenant or variant"})
        return await ws.close(code=1008)
    try:
        # tests inject fakes via app.state.voice_providers; production reads API keys from the environment
        stt, tts = getattr(app.state, "voice_providers", None) or make_voice_providers()
    except VoiceConfigError as e:
        await ws.send_json({"type": "error", "message": str(e)})
        return await ws.close(code=1011)

    orch = Orchestrator(fsm, llm, TENANTS, VARIANTS[variant])
    state, greeting = await orch.start(tenant_id)

    async def audio_in():
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes"):
                yield msg["bytes"]
            elif msg.get("text") and json.loads(msg["text"]).get("type") == "end":
                return

    session = VoiceSession(orch, state, greeting, stt, tts, send_audio=ws.send_bytes, send_event=ws.send_json)
    try:
        await session.run(audio_in())
        await ws.close()
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("voice session failed call=%s", state.call_id)
        orch.fsm.release(state.tenant_id, state.call_id)
        raise
