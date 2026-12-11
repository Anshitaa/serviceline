"""A live voice call: caller audio in -> speech-to-text -> agent -> text-to-speech -> audio out.

Handles utterance assembly, barge-in (the caller talks over the agent) and per-turn latency
broken down by stage, because "the agent feels slow" is only fixable once you know which stage is slow.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass
from typing import AsyncIterator, Awaitable, Callable

from ..agents import Orchestrator
from ..models import CallState
from ..telemetry import VOICE_SECONDS, set_attrs, stage, tracer
from .providers import STT, TTS, SttEvent


class UtteranceAssembler:
    """Turns Deepgram-style events into complete caller utterances.

    Final fragments are buffered; the utterance is released on `speech_final` (the caller paused)
    or on the UtteranceEnd fallback.
    """

    def __init__(self) -> None:
        self._parts: list[str] = []

    def feed(self, ev: SttEvent) -> str | None:
        if ev.is_final and ev.text and not ev.utterance_end:
            self._parts.append(ev.text)
        if ev.speech_final or ev.utterance_end:
            text = " ".join(self._parts).strip()
            self._parts = []
            return text or None
        return None


@dataclass
class TurnMetrics:
    utterance: str
    reply: str
    stt_ms: float | None  # last audio received -> utterance ready (includes the endpointing wait)
    agent_ms: float  # utterance ready -> reply text
    tts_ttfb_ms: float | None  # reply text -> first audio byte
    time_to_first_audio_ms: float | None  # last caller audio -> first agent audio: what the caller feels
    interrupted: bool = False


class VoiceSession:
    def __init__(self, orch: Orchestrator, state: CallState, greeting: str, stt: STT, tts: TTS,
                 send_audio: Callable[[bytes], Awaitable[None]], send_event: Callable[[dict], Awaitable[None]]):
        self.orch, self.state, self.greeting = orch, state, greeting
        self.stt, self.tts = stt, tts
        self._send_audio, self._send_event = send_audio, send_event
        self._speaking: asyncio.Task | None = None
        self._last_audio = time.perf_counter()
        self.metrics: list[TurnMetrics] = []

    async def _tap(self, audio_in: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
        async for chunk in audio_in:
            self._last_audio = time.perf_counter()
            yield chunk

    def _is_speaking(self) -> bool:
        return self._speaking is not None and not self._speaking.done()

    async def _stop_speaking(self) -> bool:
        if not self._is_speaking():
            return False
        self._speaking.cancel()
        try:
            await self._speaking
        except (asyncio.CancelledError, Exception):
            pass
        await self._send_event({"type": "clear"})  # tell the client to drop audio it has buffered
        return True

    async def _speak(self, text: str, m: TurnMetrics | None, t_reply: float) -> None:
        with tracer.start_as_current_span("voice.tts") as span:
            set_attrs(span, {"tts.chars": len(text), "turn.is_greeting": m is None})
            try:
                await self._speak_inner(text, m, t_reply)
            finally:
                if m is not None:
                    set_attrs(span, {"tts.ttfb_ms": m.tts_ttfb_ms and round(m.tts_ttfb_ms, 1), "tts.interrupted": m.interrupted})

    async def _speak_inner(self, text: str, m: TurnMetrics | None, t_reply: float) -> None:
        first = True
        try:
            async for chunk in self.tts.synthesize(text):
                if first and m is not None:
                    now = time.perf_counter()
                    m.tts_ttfb_ms = (now - t_reply) * 1000
                    m.time_to_first_audio_ms = (now - self._last_audio) * 1000
                    VOICE_SECONDS.labels("tts_first_byte").observe(m.tts_ttfb_ms / 1000)
                    VOICE_SECONDS.labels("first_audio").observe(m.time_to_first_audio_ms / 1000)
                    first = False
                await self._send_audio(chunk)
        except asyncio.CancelledError:
            if m is not None:
                m.interrupted = True
            raise
        finally:
            if m is not None:
                await self._send_event({"type": "metrics", **asdict(m)})

    async def run(self, audio_in: AsyncIterator[bytes]) -> CallState:
        with tracer.start_as_current_span("voice.call") as span:
            set_attrs(span, {"call.id": self.state.call_id, "tenant.id": self.state.tenant_id})
            state = await self._run(audio_in)
            set_attrs(span, {"call.outcome": state.outcome, "voice.turns": len(self.metrics),
                             "voice.interrupted_turns": sum(m.interrupted for m in self.metrics)})
            return state

    async def _run(self, audio_in: AsyncIterator[bytes]) -> CallState:
        await self._send_event({"type": "reply", "text": self.greeting, "stage": self.state.stage})
        self._speaking = asyncio.create_task(self._speak(self.greeting, None, time.perf_counter()))
        assembler = UtteranceAssembler()
        try:
            async for ev in self.stt.stream(self._tap(audio_in)):
                if ev.text and self._is_speaking():  # caller started talking over the agent
                    await self._stop_speaking()
                utterance = assembler.feed(ev)
                if not utterance:
                    continue
                t_utt = time.perf_counter()
                await self._stop_speaking()
                await self._send_event({"type": "transcript", "role": "caller", "text": utterance})
                with tracer.start_as_current_span("voice.turn") as vspan:  # parent of call.turn and of the TTS task
                    reply = await self.orch.handle_turn(self.state, utterance)  # not cancellable: keeps call state consistent
                    t_reply = time.perf_counter()
                    m = TurnMetrics(utterance=utterance, reply=reply, stt_ms=(t_utt - self._last_audio) * 1000,
                                    agent_ms=(t_reply - t_utt) * 1000, tts_ttfb_ms=None, time_to_first_audio_ms=None)
                    self.metrics.append(m)
                    VOICE_SECONDS.labels("stt").observe(m.stt_ms / 1000)
                    VOICE_SECONDS.labels("agent").observe(m.agent_ms / 1000)
                    set_attrs(vspan, {"voice.stt_ms": round(m.stt_ms, 1), "voice.agent_ms": round(m.agent_ms, 1),
                                      "voice.utterance_chars": len(utterance)})
                    await self._send_event({"type": "reply", "text": reply, "stage": self.state.stage})
                    self._speaking = asyncio.create_task(self._speak(reply, m, t_reply))
                if self.state.stage in ("booked", "ended"):
                    await self._speaking  # let the closing line finish
                    break
        finally:
            if self._is_speaking():
                self._speaking.cancel()
        await self._send_event({"type": "done", "outcome": self.state.outcome, "job_id": self.state.job_id})
        return self.state
