"""Speech providers: Deepgram (speech-to-text) and ElevenLabs (text-to-speech), plus test fakes.

Audio on the wire is 16 kHz, 16-bit, mono, little-endian PCM everywhere.

Live-network code (the Deepgram WebSocket and the ElevenLabs stream) follows the providers'
public docs but has NOT been run against the real services in this repo yet: it needs API keys.
The request shapes and message parsing are unit-tested.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import random
import re
import wave
from dataclasses import dataclass
from typing import AsyncIterator, Protocol
from urllib.parse import urlencode

import httpx

SAMPLE_RATE = 16000
DEEPGRAM_HTTP = "https://api.deepgram.com/v1/listen"
DEEPGRAM_WS = "wss://api.deepgram.com/v1/listen"
ELEVENLABS_BASE = "https://api.elevenlabs.io/v1/text-to-speech"


class VoiceConfigError(RuntimeError):
    """A required API key / voice id is missing."""


class TtsError(RuntimeError):
    pass


@dataclass
class SttEvent:
    text: str
    is_final: bool = False
    speech_final: bool = False  # the speaker paused: this utterance is complete
    utterance_end: bool = False  # Deepgram's UtteranceEnd fallback signal


class STT(Protocol):
    async def transcribe(self, pcm: bytes, sample_rate: int = SAMPLE_RATE) -> str: ...
    def stream(self, audio_in: AsyncIterator[bytes]) -> AsyncIterator[SttEvent]: ...


class TTS(Protocol):
    sample_rate: int

    def synthesize(self, text: str) -> AsyncIterator[bytes]: ...


def pcm_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


# ================================================================ Deepgram
def parse_deepgram_message(msg: dict) -> SttEvent | None:
    """Map one Deepgram live-streaming JSON message to an SttEvent (None for ones we ignore)."""
    kind = msg.get("type")
    if kind == "Results":
        alts = (msg.get("channel") or {}).get("alternatives") or [{}]
        return SttEvent(text=(alts[0].get("transcript") or "").strip(), is_final=bool(msg.get("is_final")),
                        speech_final=bool(msg.get("speech_final")))
    if kind == "UtteranceEnd":
        return SttEvent(text="", is_final=True, utterance_end=True)
    return None


class DeepgramSTT:
    def __init__(self, api_key: str | None = None, model: str = "nova-3", endpointing_ms: int = 300,
                 utterance_end_ms: int = 1000, client: httpx.AsyncClient | None = None):
        self.api_key = api_key or os.environ.get("DEEPGRAM_API_KEY")
        if not self.api_key:
            raise VoiceConfigError("DEEPGRAM_API_KEY is not set")
        self.model, self.endpointing_ms, self.utterance_end_ms = model, endpointing_ms, utterance_end_ms
        self._client = client

    @property
    def _headers(self) -> dict:
        return {"Authorization": f"Token {self.api_key}"}

    async def transcribe(self, pcm: bytes, sample_rate: int = SAMPLE_RATE) -> str:
        """Pre-recorded transcription of a whole clip (used by the round-trip eval and the CLI)."""
        client = self._client or httpx.AsyncClient(timeout=60)
        try:
            r = await client.post(
                DEEPGRAM_HTTP, params={"model": self.model, "smart_format": "true"},
                content=pcm_to_wav(pcm, sample_rate), headers={**self._headers, "Content-Type": "audio/wav"},
            )
            r.raise_for_status()
            alts = r.json()["results"]["channels"][0]["alternatives"]
            return (alts[0].get("transcript") or "").strip() if alts else ""
        finally:
            if self._client is None:
                await client.aclose()

    def stream_url(self) -> str:
        return DEEPGRAM_WS + "?" + urlencode({
            "model": self.model, "encoding": "linear16", "sample_rate": SAMPLE_RATE, "channels": 1,
            "smart_format": "true", "interim_results": "true", "endpointing": self.endpointing_ms,
            "utterance_end_ms": self.utterance_end_ms,
        })

    async def stream(self, audio_in: AsyncIterator[bytes]) -> AsyncIterator[SttEvent]:
        import websockets  # imported lazily so the rest of the package works without it

        async with websockets.connect(self.stream_url(), additional_headers=self._headers) as ws:
            async def pump() -> None:
                try:
                    async for chunk in audio_in:
                        await ws.send(chunk)
                finally:
                    try:
                        await ws.send(json.dumps({"type": "CloseStream"}))
                    except Exception:
                        pass

            task = asyncio.create_task(pump())
            try:
                async for msg in ws:
                    if isinstance(msg, bytes):
                        continue
                    ev = parse_deepgram_message(json.loads(msg))
                    if ev:
                        yield ev
            finally:
                task.cancel()


# ============================================================== ElevenLabs
class ElevenLabsTTS:
    sample_rate = SAMPLE_RATE

    def __init__(self, api_key: str | None = None, voice_id: str | None = None,
                 model: str = "eleven_flash_v2_5", client: httpx.AsyncClient | None = None):
        self.api_key = api_key or os.environ.get("ELEVENLABS_API_KEY")
        self.voice_id = voice_id or os.environ.get("ELEVENLABS_VOICE_ID")
        if not self.api_key:
            raise VoiceConfigError("ELEVENLABS_API_KEY is not set")
        if not self.voice_id:
            raise VoiceConfigError("ELEVENLABS_VOICE_ID is not set (pick a voice in your ElevenLabs account)")
        self.model = model
        self._client = client

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        client = self._client or httpx.AsyncClient(timeout=30)
        try:
            async with client.stream(
                "POST", f"{ELEVENLABS_BASE}/{self.voice_id}/stream",
                params={"output_format": "pcm_16000"}, headers={"xi-api-key": self.api_key},
                json={"text": text, "model_id": self.model},
            ) as r:
                if r.status_code >= 400:
                    raise TtsError(f"ElevenLabs {r.status_code}: {(await r.aread())[:200]!r}")
                carry = b""
                async for chunk in r.aiter_bytes():
                    data = carry + chunk
                    n = len(data) // 2 * 2  # never split a 16-bit sample across chunks
                    carry = data[n:]
                    if n:
                        yield data[:n]
        finally:
            if self._client is None:
                await client.aclose()


# ==================================================================== fakes
class FakeTTS:
    """'Audio' is just the UTF-8 text in small chunks, so tests can read it back."""
    sample_rate = SAMPLE_RATE

    def __init__(self, delay_s: float = 0.0, chunk: int = 16):
        self.delay_s, self.chunk, self.calls = delay_s, chunk, []

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        self.calls.append(text)
        data = text.encode()
        for i in range(0, len(data), self.chunk):
            await asyncio.sleep(self.delay_s)
            yield data[i:i + self.chunk]


class FakeSTT:
    """Each audio frame is one complete utterance (its UTF-8 text)."""

    async def transcribe(self, pcm: bytes, sample_rate: int = SAMPLE_RATE) -> str:
        return pcm.decode(errors="ignore")

    async def stream(self, audio_in: AsyncIterator[bytes]) -> AsyncIterator[SttEvent]:
        async for frame in audio_in:
            yield SttEvent(text=frame.decode(errors="ignore"), is_final=True, speech_final=True)


class NoisySTT(FakeSTT):
    """Simulates recognition errors: each digit is misheard with probability p, and words drop sometimes."""

    def __init__(self, digit_error: float = 0.1, word_drop: float = 0.0, seed: int = 0):
        self.digit_error, self.word_drop = digit_error, word_drop
        self._rng = random.Random(seed)

    async def transcribe(self, pcm: bytes, sample_rate: int = SAMPLE_RATE) -> str:
        text = pcm.decode(errors="ignore")
        text = re.sub(r"\d", lambda m: str(self._rng.randint(0, 9)) if self._rng.random() < self.digit_error else m.group(), text)
        if self.word_drop:
            text = " ".join(w for w in text.split() if self._rng.random() >= self.word_drop)
        return text


def make_voice_providers() -> tuple[STT, TTS]:
    return DeepgramSTT(), ElevenLabsTTS()
