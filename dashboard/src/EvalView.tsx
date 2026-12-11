import { useState } from "react";
import { Heatmap, KindBars, LatencyHist, variantColor } from "./charts";
import { Failures } from "./Failures";
import { useJson } from "./api";
import { label, ms, pLabel, pct, pts, significant } from "./format";
import type { RunView } from "./types";

export function EvalView() {
  const { data: run, error, loading } = useJson<RunView>("/v1/runs/latest/view");
  const [picked, setPicked] = useState<string | null>(null);
  if (loading) return <p className="muted">Loading the latest run…</p>;
  if (error || !run) {
    return (
      <section className="card">
        <h2>No evaluation run yet</h2>
        <p className="muted">{error}</p>
        <p>Create one with <code>python -m serviceline.harness</code>, then reload.</p>
      </section>
    );
  }
  const names = Object.keys(run.variants);
  const sel = picked && run.variants[picked] ? picked : names[0];
  const v = run.variants[sel];
  const m = run.meta;
  const kinds = Object.keys(v.summary.by_kind);
  const base = names[0];

  return (
    <>
      <section className="card">
        <h2>Latest run</h2>
        <p className="muted">
          {m.calls} calls per variant · {m.concurrency} concurrent · seed {m.seed} · {pct(m.utilization, 0)} of technician
          slots pre-booked · capacity ×{m.capacity_multiplier} · model: <b>{m.llm_backend}</b> · {new Date(m.created).toLocaleString()}
        </p>
        {m.simulated_latency && <p className="note" role="note">{m.note}</p>}
        <div className="scroll">
          <table className="data">
            <thead>
              <tr>
                <th>Variant</th><th>Accuracy</th><th>Booking rate</th><th>Calls with policy violations</th>
                <th>Turns / call</th><th>Turn latency p50</th><th>p95</th><th>Calls / s</th><th>Double bookings</th>
              </tr>
            </thead>
            <tbody>
              {names.map((n) => {
                const s = run.variants[n].summary;
                return (
                  <tr key={n}>
                    <th scope="row"><i className="dot" style={{ background: variantColor(names, n) }} />{n}</th>
                    <td>{pct(s.accuracy)}</td><td>{pct(s.booking_rate)}</td>
                    <td className={s.calls_with_violations ? "bad" : ""}>{s.calls_with_violations}</td>
                    <td>{s.avg_turns}</td><td>{ms(s.turn_latency_ms.p50)}</td><td>{ms(s.turn_latency_ms.p95)}</td>
                    <td>{s.calls_per_second}</td><td className={s.double_bookings ? "bad" : ""}>{s.double_bookings}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {run.comparison.length > 0 && (
          <ul className="ab">
            {run.comparison.map((c) => (
              <li key={c.b}>
                <b>{c.b}</b> vs <b>{c.a}</b>: accuracy {pts(-c.diff)} (z = {-c.z}, p {c.p_value < 0.001 ? "" : "= "}{pLabel(c.p_value)}) —{" "}
                {significant(c.p_value) ? "a real difference" : "not distinguishable from chance"}
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="card">
        <h2>Accuracy by scenario kind</h2>
        <p className="muted">A call counts as correct only if the outcome matches and the independent policy audit found no violations.</p>
        <KindBars view={run} />
      </section>

      <section className="card">
        <div className="row spread">
          <h2>Drill into a variant</h2>
          <label>Variant{" "}
            <select value={sel} onChange={(e) => setPicked(e.target.value)}>
              {names.map((n) => <option key={n}>{n}</option>)}
            </select>
          </label>
        </div>
        <p className="muted">
          Config: {v.config.batch_questions ? "asks all missing questions at once" : "one question per turn"} ·
          guardrails {v.config.enforce_policy ? "on" : "off"} · after-hours fee disclosure {v.config.disclose_fee ? "on" : "off"}
        </p>

        <div className="grid2">
          <div>
            <h3>Where it fails, by customer</h3>
            <p className="muted">Accuracy per scenario and business. A red row across every customer is a platform problem; one red cell is that customer's setup.</p>
            <Heatmap variant={v} />
          </div>
          <div>
            <h3>Per-turn latency</h3>
            <p className="muted">p50 {ms(v.summary.turn_latency_ms.p50)} · p95 {ms(v.summary.turn_latency_ms.p95)} · p99 {ms(v.summary.turn_latency_ms.p99)}</p>
            <LatencyHist hist={v.latency_hist} color={variantColor(names, sel)} />
            {Object.keys(v.summary.violations_by_type).length > 0 && (
              <>
                <h3>Policy violations</h3>
                <ul className="plain">
                  {Object.entries(v.summary.violations_by_type).map(([k, c]) => <li key={k}><b className="bad">{c}</b> {label(k)}</li>)}
                </ul>
              </>
            )}
          </div>
        </div>

        <h3>Failed calls</h3>
        {sel === base && v.summary.accuracy === 1 && <p className="ok">Every call in this variant passed.</p>}
        <Failures key={sel} variant={sel} kinds={kinds} />
      </section>
    </>
  );
}
