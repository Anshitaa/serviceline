"""Observability: traces (OpenTelemetry), metrics (Prometheus) and JSON logs that carry trace ids.

Without configuration this is nearly free: spans are no-ops until an exporter is set up, and the harness and tests run unchanged.

    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318   send traces to an OTLP/HTTP collector (e.g. Jaeger)
    SERVICELINE_TRACE_CONSOLE=1                          also print spans to stdout
    SERVICELINE_TRACE_CONTENT=1                          ALSO record caller/agent text on spans (contains PII: dev only)

Privacy: by default spans carry ids, stage names, timings, intents and outcomes. Never caller text, names or phone numbers.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.trace import Span, Status, StatusCode
from prometheus_client import Counter, Histogram

tracer = trace.get_tracer("serviceline")

_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5)
STAGE_SECONDS = Histogram("serviceline_stage_seconds", "Time spent in each stage of handling a call turn",
                          ["stage"], buckets=_BUCKETS)
CALLS_STARTED = Counter("serviceline_calls_started_total", "Calls started", ["tenant"])
CALLS_FINISHED = Counter("serviceline_calls_finished_total", "Calls finished, by outcome", ["tenant", "outcome"])
SLOT_CONFLICTS = Counter("serviceline_slot_conflicts_total",
                         "Times a slot was lost to another call between offer and booking (hold = at hold time)",
                         ["tenant", "op"])
LLM_TOKENS = Counter("serviceline_llm_tokens_total", "Language-model tokens used", ["backend", "direction"])
VOICE_SECONDS = Histogram("serviceline_voice_seconds", "Per-turn voice latency by stage", ["stage"], buckets=_BUCKETS)


def capture_content() -> bool:
    return os.environ.get("SERVICELINE_TRACE_CONTENT") == "1"


def set_attrs(span: Span, attrs: dict[str, Any]) -> None:
    for k, v in attrs.items():
        if v is not None:
            span.set_attribute(k, v)


@contextmanager
def stage(name: str, attrs: dict[str, Any] | None = None) -> Iterator[Span]:
    """A span that also feeds the per-stage latency histogram.

    Exceptions marked `expected = True` (e.g. losing a booking race) are not recorded as span errors."""
    t0 = time.perf_counter()
    with tracer.start_as_current_span(name, record_exception=False, set_status_on_exception=False) as span:
        if attrs:
            set_attrs(span, attrs)
        try:
            yield span
        except Exception as e:
            if not getattr(e, "expected", False):
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
            raise
        finally:
            STAGE_SECONDS.labels(name).observe(time.perf_counter() - t0)


# ------------------------------------------------------------------ logging
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ctx = trace.get_current_span().get_span_context()
        out = {"ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"), "level": record.levelname,
               "logger": record.name, "msg": record.getMessage()}
        if ctx.is_valid:
            out["trace_id"], out["span_id"] = f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}"
        for k in ("call_id", "tenant", "outcome", "turn"):
            if hasattr(record, k):
                out[k] = getattr(record, k)
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out)


def configure_logging() -> None:
    log = logging.getLogger("serviceline")
    if any(getattr(h, "_serviceline", False) for h in log.handlers):
        return
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(JsonFormatter())
    h._serviceline = True  # type: ignore[attr-defined]
    log.addHandler(h)
    log.setLevel(os.environ.get("SERVICELINE_LOG_LEVEL", "INFO"))
    log.propagate = False


# -------------------------------------------------------------------- setup
def setup_telemetry(app=None) -> TracerProvider:
    """Idempotent. Reuses an SDK tracer provider if one is already installed (tests install their own)."""
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider(resource=Resource.create({
            "service.name": os.environ.get("OTEL_SERVICE_NAME", "serviceline"),
            "service.version": os.environ.get("SERVICELINE_VERSION", "0.1.0"),
            "deployment.environment": os.environ.get("SERVICELINE_ENV", "dev"),
        }))
        if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        if os.environ.get("SERVICELINE_TRACE_CONSOLE") == "1":
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
    configure_logging()
    if app is not None and not getattr(app.state, "_instrumented", False):
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        # receive/send spans would add two spans per WebSocket audio frame: far too noisy
        FastAPIInstrumentor.instrument_app(app, excluded_urls="healthz,readyz,metrics",
                                           exclude_spans=["receive", "send"])
        app.state._instrumented = True
    return provider
