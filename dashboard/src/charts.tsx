import { heatColor, label, ms, pct } from "./format";
import type { Histogram, RunView, VariantView } from "./types";

const PALETTE = ["#2f5fd0", "#12857a", "#b3341f", "#8a5cc2", "#a66300"];
export const variantColor = (names: string[], name: string): string => PALETTE[names.indexOf(name) % PALETTE.length];

/** Accuracy per scenario kind, one bar per variant, so a regression shows up as a short bar. */
export function KindBars({ view }: { view: RunView }) {
  const names = Object.keys(view.variants);
  const kinds = Object.keys(view.variants[names[0]].summary.by_kind);
  return (
    <div className="kindbars" role="table" aria-label="Accuracy by scenario kind">
      <div className="legend">
        {names.map((n) => (
          <span key={n}><i style={{ background: variantColor(names, n) }} />{n}</span>
        ))}
      </div>
      {kinds.map((k) => (
        <div className="kindrow" role="row" key={k}>
          <div className="kindlabel" role="cell">{label(k)}</div>
          <div className="bars" role="cell">
            {names.map((n) => {
              const g = view.variants[n].summary.by_kind[k];
              return (
                <div className="bar" key={n} title={`${n}: ${pct(g.accuracy)} of ${g.calls} calls`}>
                  <div className="track">
                    <div className="fill" style={{ width: `${g.accuracy * 100}%`, background: variantColor(names, n) }} />
                  </div>
                  <span>{pct(g.accuracy, 0)}</span>
                </div>
              );
            })}
          </div>
        </div>
      ))}
    </div>
  );
}

/** Scenario kind x customer. Reading across a row shows whether a failure is specific to one business or shared. */
export function Heatmap({ variant }: { variant: VariantView }) {
  const kinds = Object.keys(variant.matrix);
  const tenants = Array.from(new Set(kinds.flatMap((k) => Object.keys(variant.matrix[k])))).sort();
  return (
    <table className="heatmap">
      <thead>
        <tr><th /> {tenants.map((t) => <th key={t}>{label(t)}</th>)}</tr>
      </thead>
      <tbody>
        {kinds.map((k) => (
          <tr key={k}>
            <th scope="row">{label(k)}</th>
            {tenants.map((t) => {
              const c = variant.matrix[k][t];
              return (
                <td key={t} style={{ background: c ? heatColor(c.accuracy) : undefined }}
                    title={c ? `${c.calls} calls` : "no calls"}>
                  {c ? pct(c.accuracy, 0) : "–"}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function LatencyHist({ hist, color }: { hist: Histogram; color: string }) {
  const W = 560, H = 150, pad = { l: 8, r: 8, t: 8, b: 24 };
  const max = Math.max(1, ...hist.counts);
  const bw = (W - pad.l - pad.r) / hist.counts.length;
  const last = hist.edges[hist.edges.length - 1];
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="hist" role="img"
         aria-label={`Per-turn latency histogram, 0 to ${ms(last)}`}>
      {hist.counts.map((c, i) => {
        const h = ((H - pad.t - pad.b) * c) / max;
        return (
          <rect key={i} x={pad.l + i * bw + 1} y={H - pad.b - h} width={Math.max(1, bw - 2)} height={h} fill={color} rx={1}>
            <title>{`${ms(hist.edges[i])} – ${ms(hist.edges[i + 1])}: ${c} turns`}</title>
          </rect>
        );
      })}
      <line x1={pad.l} x2={W - pad.r} y1={H - pad.b} y2={H - pad.b} stroke="#c9cfd8" />
      {[0, 0.5, 1].map((f) => (
        <text key={f} x={pad.l + f * (W - pad.l - pad.r)} y={H - 6} fontSize="11" fill="#5b6573"
              textAnchor={f === 0 ? "start" : f === 1 ? "end" : "middle"}>{ms(last * f)}</text>
      ))}
    </svg>
  );
}
