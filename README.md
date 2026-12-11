# ServiceLine

A voice-booking agent for home-service businesses (HVAC, plumbing, pest control), plus the tooling to test it:
a multi-agent brain, a mock field-service system, and a simulated-caller evaluation harness.
Inspired by the problem space of AI revenue engines for essential services. **Independent project, not affiliated with any company. All businesses, zips, prices and callers are synthetic demo data.**

## Status

| Piece | State |
|---|---|
| Multi-agent booking brain (intake / policy / scheduler + orchestrator) | Built, tested |
| Mock FSM with technician capacity, after-hours pricing, atomic booking, slot holds | Built, tested |
| Simulated-caller harness: 14 scenario kinds x 3 tenants, concurrent runs, A/B variants, z-test, policy audit | Built, tested |
| FastAPI service (text turns, slots, jobs, latest eval run) | Built, tested |
| Anthropic LLM backend | Written; only tested against a fake client, **not yet run against the live API** |
| Voice loop: Deepgram streaming STT, ElevenLabs streaming TTS, utterance assembly, barge-in, per-stage latency | Built; logic tested with fakes, request shapes tested against mock HTTP. **Never run against the real Deepgram/ElevenLabs services** (needs keys) |
| Browser voice test page (`/voice`) and WebSocket `/v1/voice/{tenant}` | Built; WebSocket tested with fakes, **page not tried with a real microphone** |
| Voice round-trip eval (TTS -> STT -> agent vs plain text) | Built; tested with fakes. Real run needs keys and spends credits |
| React/TypeScript dashboard (`/dashboard`): variant comparison, accuracy by scenario, kind x customer heatmap, latency histogram, failed-call transcripts, try-the-agent chat | Built; typechecked, unit-tested, loaded and clicked through in a browser |
| RAG onboarding: handbook -> Chroma vector index -> retrieval -> config with cited evidence -> validation -> generated tests -> go-live gate | Built, tested. Offline extractor + lexical embeddings; **LLM extractor only tested against a fake client** |
| Fine-tuned intent model vs prompted baseline | Not built yet |
| Docker image, compose stack, OpenTelemetry traces, Prometheus metrics, CI workflow | Built; image built and a traced call inspected in Jaeger locally. **Not deployed to any cloud host.** CI (tests, dashboard build, Docker build and readiness check) passes on GitHub |

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest                      # 78 tests
(cd dashboard && npm install && npm test && npm run build)   # 7 tests, then build to dashboard/dist
.venv/bin/python -m serviceline.harness --calls 1000 --concurrency 250
.venv/bin/uvicorn serviceline.api:app           # then POST /v1/calls, /v1/calls/{id}/turn
```

Set `SERVICELINE_LLM=anthropic` and `ANTHROPIC_API_KEY` to use a real model instead of the offline mock.

### Voice

```bash
cp .env.example .env   # fill in DEEPGRAM_API_KEY, ELEVENLABS_API_KEY, ELEVENLABS_VOICE_ID, then export them
.venv/bin/uvicorn serviceline.api:app
# open http://localhost:8000/voice, use headphones, click "Start call"
```

Audio is 16 kHz mono 16-bit PCM both ways. Each turn reports `stt_ms` (last audio to utterance ready, including the
endpointing wait), `agent_ms`, `tts_ttfb_ms`, and `time_to_first_audio_ms` (what the caller actually feels).
If the caller talks over the agent, playback is cancelled and the client is told to flush its buffer.

Measure how much speech recognition costs you (spends real credits; `--max-chars` caps it):

```bash
.venv/bin/python -m serviceline.voice.roundtrip --calls 28 --max-chars 20000
```

### Dashboard

```bash
.venv/bin/python -m serviceline.harness --calls 600     # create a run to look at
(cd dashboard && npm install && npm run build)
.venv/bin/uvicorn serviceline.api:app                   # open http://localhost:8000/dashboard/
# or live-reload while developing:  uvicorn serviceline.api:app  +  (cd dashboard && npm run dev)
```

### Onboard a new customer from their handbook

```bash
.venv/bin/python -m serviceline.onboarding examples/evergreen_electric --out onboarded/evergreen_electric
.venv/bin/python -m serviceline.onboarding examples/evergreen_electric_incomplete --out onboarded/incomplete   # blocked
SERVICELINE_TENANTS_DIR=onboarded .venv/bin/uvicorn serviceline.api:app   # onboarded customers can now take calls
```

The pipeline: chunk the handbook by section -> embed into a **Chroma** collection -> for each config field (services and
prices, service-area ZIPs, after-hours fee, emergencies, technicians and their skills, work not done) retrieve the
best passages -> extract the field from *only those passages*, keeping a verbatim quote as evidence -> validate ->
generate a test suite for the new customer and run it as a go-live gate.

- **Errors block go-live** (no after-hours fee, no emergency list, a service nobody on the team can perform).
- **Warnings need a human**: two services sharing a phrase, a service phrase resembling an emergency keyword
  ("sparking outlet" vs "sparks"), an unsupported item overlapping a service word ("solar *panel*" vs "breaker *panel*"),
  handbook hours that disagree with the booking system.
- **The gate**: every scenario kind is generated for the new customer; overall accuracy must be >= 95% **and** the
  safety-critical kinds (emergency, out-of-area, unsupported work, after-hours fee, human request) must pass 100%.
- `report.md` shows each extracted value with the sentence it came from.

Honest limits: embeddings are *lexical* (shared words), not semantic, behind an `Embedder` interface so a neural model can
be dropped in. The offline extractor is a deterministic stand-in that understands the example handbooks' phrasing; the
`--extractor anthropic` path reads free-form text but has not been run against the live API. The gate runs the mock
language model, so it validates configuration and policy logic, not real-model behaviour.

## How it works

- **Intake** turns each caller utterance into structured fields (name, phone, zip, job types, day/window, intent).
  Speech-to-text often returns digits as words ("eight five oh oh four"); the mock extractor handles that.
- **Policy** is plain code, not prompt text: unsupported work, out-of-area zips and emergencies are decided deterministically.
- **Scheduler** finds a slot near the caller's preference, **holds** it so no other call is offered it, then books atomically.
- The orchestrator picks the next move and the LLM phrases it. The after-hours surcharge must be stated before booking.

## Evaluation

`python -m serviceline.harness` replays the same scenarios against each agent *variant* on a fresh FSM and reports
accuracy, booking rate, policy violations (checked by an audit independent of the agent), turns, per-turn latency
p50/p95/p99, throughput, and a two-proportion z-test between variants.

Variants: `baseline` (one question per turn), `batched` (all missing questions at once), `no_guardrails`
(deliberately broken, to prove the harness catches regressions).

**Read the latency numbers carefully.** With the mock backend latency is *simulated*, so it is only meaningful for
comparing variants and for regression. Real latency requires `--llm anthropic` (and, later, the voice stack).

### Things the tests found

**Onboarding gate.** The first run of the gate on the sample handbook showed "I'm calling about solar panel installation"
being booked as *Breaker panel service* (the word "panel"). The overall score was 98.6%, which a 95% threshold would have
passed. That is why safety-critical kinds now need 100%, why the validator warns about overlaps like this at config time,
and why the extractor gives "work we don't do" priority over a service word next to it.

### A bug the load test found

At 1,000 concurrent-ish calls, 3 of 1,000 baseline calls timed out. Every agent offered the "first free
technician" at the preferred hour, so simultaneous callers were offered the *same* slot; one won and the rest were
bumped to the next hour, where they collided again in lockstep. Fix: reserve a slot (120 s hold) when it is offered.
`tests/test_serviceline.py::test_concurrent_identical_callers_do_not_collide` reproduces it: without holds 26 of 240
callers book, with holds 240 of 240.

## Known limits

- Scripted callers are deterministic and cover 14 behaviours; they are regression tests, not a substitute for real
  callers. LLM-driven callers are the next addition.
- A/B comparisons run on simulated traffic, not live customers.
- Capacity is scaled with call volume in large runs (`--capacity-multiplier`) so they measure throughput, not calendar size.

## Deploy and observe

```bash
docker compose up --build    # API + dashboard :8000, Jaeger (traces) :16686, Prometheus (metrics) :9090
```

- **Traces (OpenTelemetry).** Each call turn is a trace: `call.turn` with children `llm.extract`, `agent.decide`
  (`scheduler.next_slot`, `fsm.find_slots`, `fsm.hold`), `llm.phrase`, and `fsm.book`. Voice calls nest `voice.turn` and
  `voice.tts` under one `voice.call`. HTTP requests and agent spans share a trace id, and JSON logs carry the same id.
- **Metrics (Prometheus, `/metrics/`).** Per-stage latency histograms, calls started and finished by outcome, slot conflicts,
  LLM tokens, and per-stage voice latency.
- **Privacy.** Spans carry ids, stages, timings, intents and outcomes. Never caller text, names or phone numbers. A test
  checks this (and fails if a leak is introduced). `SERVICELINE_TRACE_CONTENT=1` opts in to content for local debugging only.
- **Expected vs real errors.** Losing a booking race is flagged on the span and counted, but is not marked as an error.
- **Probes.** `/healthz` (liveness) and `/readyz` (booking system answers). The image runs as a non-root user.
- **One replica on purpose.** Call state and the mock booking system live in process memory, so scaling out needs a shared
  store first. Not done, and not claimed.
- **Verified:** image builds, the compose stack starts, a booking call produced the expected trace tree in Jaeger with no
  caller data in it, and Prometheus scraped the metrics. **Not verified:** a cloud deployment (nothing is hosted anywhere).
