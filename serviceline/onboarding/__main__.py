"""python -m serviceline.onboarding examples/evergreen_electric --out onboarded/evergreen"""
from __future__ import annotations

import argparse
import asyncio

from .build import onboard, run_gate, write_outputs
from .extract import AnthropicExtractor, RuleExtractor


async def main_async(a) -> int:
    extractor = AnthropicExtractor() if a.extractor == "anthropic" else RuleExtractor()
    ob = await onboard(a.docs, extractor=extractor, persist_dir=a.persist)
    gate = await run_gate(ob.tenant, a.calls, a.threshold) if ob.tenant and not ob.errors else None
    ready = bool(gate and gate["passed"] and not ob.errors)
    out = write_outputs(ob, gate, ready, a.out)
    for i in sorted(ob.issues, key=lambda i: i.severity):
        print(f"  {i.severity.upper():<7} {i.field}: {i.message}")
    if gate:
        print(f"  gate: {gate['calls']} generated calls, accuracy {gate['accuracy']:.1%}, violations {gate['calls_with_violations']}")
    print(f"\n{'READY for go-live' if ready else 'NOT READY'}  -> {out}/report.md")
    return 0 if ready else 1


def main() -> None:
    ap = argparse.ArgumentParser(prog="serviceline.onboarding")
    ap.add_argument("docs", help="folder of .md/.txt handbook documents")
    ap.add_argument("--out", default="onboarded/new_customer")
    ap.add_argument("--extractor", choices=["rule", "anthropic"], default="rule")
    ap.add_argument("--calls", type=int, default=140)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--persist", default=None, help="keep the Chroma index in this folder")
    raise SystemExit(asyncio.run(main_async(ap.parse_args())))


if __name__ == "__main__":
    main()
