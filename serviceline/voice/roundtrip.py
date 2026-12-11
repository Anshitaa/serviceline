"""Voice round-trip evaluation: how much does speech recognition hurt booking?

Every simulated-caller utterance is spoken by TTS (a *caller* voice), transcribed by STT, and only then
reaches the agent. The same scenarios are also run as plain text, so the difference isolates the cost of the
voice channel. Reports word error rate (WER) on the caller side and accuracy by scenario kind for both channels.

    DEEPGRAM_API_KEY=... ELEVENLABS_API_KEY=... ELEVENLABS_CALLER_VOICE_ID=... \
        python -m serviceline.voice.roundtrip --calls 28

This spends real API credits (ElevenLabs bills per character), so --max-chars caps the total spoken text.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from ..agents import VARIANTS, Orchestrator
from ..fsm import FSM
from ..harness import CallResult, run_call, summarize
from ..llm import MockLLM
from ..simulator import Scenario, build_scenarios
from ..tenants import TENANTS
from .providers import STT, TTS, DeepgramSTT, ElevenLabsTTS


def wer(ref: str, hyp: str) -> tuple[int, int]:
    """(word errors, reference words) via edit distance on lowercase words, punctuation ignored."""
    import re
    r = re.findall(r"[a-z0-9']+", ref.lower())
    h = re.findall(r"[a-z0-9']+", hyp.lower())
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)], len(r)


class SpeechChannel:
    """Passes caller text through TTS -> STT and keeps score."""

    def __init__(self, stt: STT, tts: TTS, max_chars: int | None = None):
        self.stt, self.tts, self.max_chars = stt, tts, max_chars
        self.errors = self.words = self.chars = 0
        self.samples: list[tuple[str, str]] = []

    async def __call__(self, text: str) -> str:
        if self.max_chars is not None and self.chars + len(text) > self.max_chars:
            raise RuntimeError(f"--max-chars budget of {self.max_chars} reached")
        self.chars += len(text)
        pcm = b"".join([c async for c in self.tts.synthesize(text)])
        heard = await self.stt.transcribe(pcm, self.tts.sample_rate)
        e, n = wer(text, heard)
        self.errors, self.words = self.errors + e, self.words + n
        if len(self.samples) < 25 and e:
            self.samples.append((text, heard))
        return heard


async def _run(scenarios: list[Scenario], transform, concurrency: int) -> list[CallResult]:
    fsm = FSM(TENANTS, seed=1, utilization=0.0)
    orch = Orchestrator(fsm, MockLLM(latency_ms=0), TENANTS, VARIANTS["baseline"])
    sem = asyncio.Semaphore(concurrency)

    async def one(sc: Scenario) -> CallResult:
        async with sem:
            return await run_call(sc, orch, fsm, transform=transform)

    return list(await asyncio.gather(*(one(sc) for sc in scenarios)))


async def run_roundtrip(scenarios: list[Scenario], stt: STT, tts: TTS, *, concurrency: int = 4,
                        max_chars: int | None = None) -> dict:
    text_results = await _run(scenarios, None, concurrency)
    channel = SpeechChannel(stt, tts, max_chars)
    voice_results = await _run(scenarios, channel, concurrency)
    text_s, voice_s = summarize(text_results, 1.0), summarize(voice_results, 1.0)
    kinds = sorted(text_s["by_kind"])
    return {
        "calls": len(scenarios),
        "word_error_rate": round(channel.errors / channel.words, 4) if channel.words else None,
        "spoken_chars": channel.chars,
        "accuracy": {"text": text_s["accuracy"], "voice": voice_s["accuracy"]},
        "by_kind": {k: {"text": text_s["by_kind"][k]["accuracy"], "voice": voice_s["by_kind"].get(k, {}).get("accuracy")}
                    for k in kinds},
        "voice_failure_patterns": voice_s["failure_patterns"],
        "mis_heard_samples": channel.samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=28)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-chars", type=int, default=20000, help="stop if more than this much text would be spoken")
    ap.add_argument("--out", default="runs/voice_roundtrip.json")
    a = ap.parse_args()
    caller_voice = os.environ.get("ELEVENLABS_CALLER_VOICE_ID") or os.environ.get("ELEVENLABS_VOICE_ID")
    tts = ElevenLabsTTS(voice_id=caller_voice)
    report = asyncio.run(run_roundtrip(build_scenarios(TENANTS, a.calls, seed=a.seed), DeepgramSTT(), tts,
                                       concurrency=a.concurrency, max_chars=a.max_chars))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("calls", "word_error_rate", "spoken_chars", "accuracy")}, indent=2))
    for k, v in report["by_kind"].items():
        print(f"  {k:<24} text={v['text']:.0%} voice={v['voice']:.0%}")


if __name__ == "__main__":
    main()
