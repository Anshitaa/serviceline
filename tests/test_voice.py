import asyncio
import json

import httpx
import pytest
from starlette.testclient import TestClient

from serviceline.agents import VARIANTS, Orchestrator
from serviceline.api import app
from serviceline.fsm import FSM
from serviceline.llm import MockLLM
from serviceline.simulator import build_scenarios
from serviceline.tenants import TENANTS
from serviceline.voice.providers import (
    DeepgramSTT, ElevenLabsTTS, FakeSTT, FakeTTS, NoisySTT, SttEvent, TtsError, VoiceConfigError,
    parse_deepgram_message, pcm_to_wav,
)
from serviceline.voice.roundtrip import run_roundtrip, wer
from serviceline.voice.session import UtteranceAssembler, VoiceSession

CALL = ["Hi, my AC stopped cooling.", "85004", "It's Sam Rivera", "602-555-0142", "tomorrow morning", "Yes, that works."]


# ------------------------------------------------------- parsing and assembly
def test_parse_deepgram_results_and_utterance_end():
    msg = {"type": "Results", "is_final": True, "speech_final": False,
           "channel": {"alternatives": [{"transcript": " my AC stopped ", "confidence": 0.9}]}}
    ev = parse_deepgram_message(msg)
    assert (ev.text, ev.is_final, ev.speech_final) == ("my AC stopped", True, False)
    assert parse_deepgram_message({"type": "UtteranceEnd"}).utterance_end
    assert parse_deepgram_message({"type": "Metadata"}) is None
    assert parse_deepgram_message({"type": "Results", "channel": {"alternatives": []}}).text == ""


def test_assembler_joins_final_fragments_until_speech_final():
    a = UtteranceAssembler()
    assert a.feed(SttEvent("my", is_final=False)) is None  # interim: ignored
    assert a.feed(SttEvent("my AC stopped", is_final=True)) is None
    assert a.feed(SttEvent("cooling", is_final=True, speech_final=True)) == "my AC stopped cooling"
    assert a.feed(SttEvent("", is_final=True, utterance_end=True)) is None  # nothing buffered
    a.feed(SttEvent("hello", is_final=True))
    assert a.feed(SttEvent("", is_final=True, utterance_end=True)) == "hello"  # fallback flush


# ------------------------------------------------------------ provider requests
async def test_deepgram_transcribe_request_shape():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(url=str(req.url), auth=req.headers["authorization"], ctype=req.headers["content-type"], body=req.content)
        return httpx.Response(200, json={"results": {"channels": [{"alternatives": [{"transcript": "hello there"}]}]}})

    stt = DeepgramSTT(api_key="k", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert await stt.transcribe(b"\x00\x01" * 100) == "hello there"
    assert "model=nova-3" in seen["url"] and seen["auth"] == "Token k" and seen["ctype"] == "audio/wav"
    assert seen["body"][:4] == b"RIFF"


def test_deepgram_stream_url_has_expected_params():
    url = DeepgramSTT(api_key="k").stream_url()
    for part in ("model=nova-3", "encoding=linear16", "sample_rate=16000", "interim_results=true", "endpointing=300"):
        assert part in url


async def test_elevenlabs_stream_request_and_even_chunking():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(url=str(req.url), key=req.headers["xi-api-key"], body=json.loads(req.content))
        return httpx.Response(200, content=b"\x01\x02\x03\x04\x05\x06\x07")  # 7 bytes: odd

    tts = ElevenLabsTTS(api_key="k", voice_id="v1", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    chunks = [c async for c in tts.synthesize("hi")]
    assert "/v1/text-to-speech/v1/stream" in seen["url"] and "output_format=pcm_16000" in seen["url"]
    assert seen["key"] == "k" and seen["body"] == {"text": "hi", "model_id": "eleven_flash_v2_5"}
    assert all(len(c) % 2 == 0 for c in chunks)  # a 16-bit sample is never split


async def test_elevenlabs_error_surfaces():
    tts = ElevenLabsTTS(api_key="k", voice_id="v", client=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(401, json={"detail": "bad key"}))))
    with pytest.raises(TtsError):
        [c async for c in tts.synthesize("hi")]


def test_missing_keys_raise_clear_errors(monkeypatch):
    for k in ("DEEPGRAM_API_KEY", "ELEVENLABS_API_KEY", "ELEVENLABS_VOICE_ID"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(VoiceConfigError, match="DEEPGRAM"):
        DeepgramSTT()
    with pytest.raises(VoiceConfigError, match="ELEVENLABS_API_KEY"):
        ElevenLabsTTS()
    with pytest.raises(VoiceConfigError, match="VOICE_ID"):
        ElevenLabsTTS(api_key="k")


def test_pcm_to_wav_roundtrip():
    import io, wave
    w = wave.open(io.BytesIO(pcm_to_wav(b"\x00\x00" * 160, 16000)))
    assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (1, 2, 16000, 160)


# ---------------------------------------------------------------- the session
def _session(tts=None, variant="baseline"):
    fsm = FSM(TENANTS, seed=1)
    orch = Orchestrator(fsm, MockLLM(latency_ms=0), TENANTS, VARIANTS[variant])
    events, audio = [], []

    async def send_audio(b): audio.append(b)
    async def send_event(e): events.append(e)

    async def build():
        state, greeting = await orch.start("demo_hvac")
        return VoiceSession(orch, state, greeting, FakeSTT(), tts or FakeTTS(), send_audio, send_event), fsm
    return build, events, audio


async def _frames(items, gap=0.03):
    for text in items:
        await asyncio.sleep(gap)
        yield text.encode()


async def test_full_voice_call_books_and_reports_stage_metrics():
    build, events, audio = _session()
    session, fsm = await build()
    state = await session.run(_frames(CALL))
    assert state.outcome == "booked" and len(fsm.jobs) == 1
    assert [e["text"] for e in events if e["type"] == "transcript"] == CALL
    assert events[-1] == {"type": "done", "outcome": "booked", "job_id": state.job_id}
    assert len(session.metrics) == len(CALL)
    m = session.metrics[-1]
    assert None not in (m.stt_ms, m.tts_ttfb_ms, m.time_to_first_audio_ms) and not m.interrupted
    spoken = b"".join(audio).decode()
    assert "You're all set" in spoken and spoken.startswith("Thanks for calling")


async def test_barge_in_stops_agent_and_clears_client_buffer():
    build, events, audio = _session(tts=FakeTTS(delay_s=0.02, chunk=4))
    session, _ = await build()

    async def frames():
        yield CALL[0].encode()
        await asyncio.sleep(0.05)  # agent is mid-sentence (slow TTS) when the caller talks again
        yield CALL[1].encode()
        await asyncio.sleep(0.6)

    await session.run(frames())
    assert any(e["type"] == "clear" for e in events)
    assert any(m.interrupted for m in session.metrics)


async def test_emergency_call_escalates_over_voice():
    build, events, _ = _session()
    session, fsm = await build()
    state = await session.run(_frames(["I smell gas near my furnace"]))
    assert state.outcome == "escalated" and not fsm.jobs
    assert "dispatcher" in " ".join(e["text"] for e in events if e["type"] == "reply")


# ------------------------------------------------------------- websocket API
def _drain_until(ws, until_types):
    got_audio, events = b"", []
    while True:
        msg = ws.receive()
        if msg.get("bytes"):
            got_audio += msg["bytes"]
            continue
        ev = json.loads(msg["text"])
        events.append(ev)
        if ev["type"] in until_types:
            return events, got_audio


def test_voice_websocket_end_to_end():
    app.state.voice_providers = (FakeSTT(), FakeTTS())
    try:
        with TestClient(app).websocket_connect("/v1/voice/demo_hvac") as ws:
            seen = []
            for text in CALL:
                ws.send_bytes(text.encode())
                events, _ = _drain_until(ws, {"metrics", "done"})
                seen += events
            if seen[-1]["type"] != "done":
                events, _ = _drain_until(ws, {"done"})
                seen += events
        assert seen[-1]["type"] == "done" and seen[-1]["outcome"] == "booked"
        assert [e["text"] for e in seen if e["type"] == "transcript"] == CALL
    finally:
        del app.state.voice_providers


def test_voice_websocket_reports_missing_keys(monkeypatch):
    for k in ("DEEPGRAM_API_KEY", "ELEVENLABS_API_KEY", "ELEVENLABS_VOICE_ID"):
        monkeypatch.delenv(k, raising=False)
    with TestClient(app).websocket_connect("/v1/voice/demo_hvac") as ws:
        ev = ws.receive_json()
    assert ev["type"] == "error" and "DEEPGRAM_API_KEY" in ev["message"]


def test_voice_page_served():
    r = TestClient(app).get("/voice")
    assert r.status_code == 200 and "ServiceLine voice test" in r.text


# --------------------------------------------------------- round-trip eval
def test_wer():
    assert wer("my zip is 85004", "my zip is 85004") == (0, 4)
    assert wer("my zip is 85004", "my zip is 85009") == (1, 4)
    assert wer("a b c d", "a c d") == (1, 4)


async def test_clean_speech_channel_matches_text_accuracy():
    scs = build_scenarios(TENANTS, 60, seed=3)
    rep = await run_roundtrip(scs, FakeSTT(), FakeTTS(), concurrency=8)
    assert rep["word_error_rate"] == 0 and rep["accuracy"]["voice"] == rep["accuracy"]["text"]


async def test_noisy_recognition_lowers_accuracy_and_is_measured():
    scs = build_scenarios(TENANTS, 90, seed=3)
    rep = await run_roundtrip(scs, NoisySTT(digit_error=0.25, seed=1), FakeTTS(), concurrency=8)
    assert rep["word_error_rate"] > 0
    assert rep["accuracy"]["voice"] < rep["accuracy"]["text"]
    assert rep["mis_heard_samples"]


async def test_spend_cap_stops_runaway_tts():
    with pytest.raises(RuntimeError, match="max-chars"):
        await run_roundtrip(build_scenarios(TENANTS, 20, seed=3), FakeSTT(), FakeTTS(), concurrency=1, max_chars=50)
