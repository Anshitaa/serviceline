import { useState } from "react";
import { useJson } from "./api";
import { label } from "./format";
import type { FailedCall } from "./types";

export function Failures({ variant, kinds }: { variant: string; kinds: string[] }) {
  const [kind, setKind] = useState("");
  const [open, setOpen] = useState<string | null>(null);
  const qs = new URLSearchParams({ variant, limit: "40", ...(kind ? { kind } : {}) });
  const { data, error, loading } = useJson<FailedCall[]>(`/v1/runs/latest/failures?${qs}`);
  return (
    <div>
      <div className="row">
        <label>Scenario kind{" "}
          <select value={kind} onChange={(e) => { setKind(e.target.value); setOpen(null); }}>
            <option value="">All</option>
            {kinds.map((k) => <option key={k} value={k}>{label(k)}</option>)}
          </select>
        </label>
        {data && <span className="muted">{data.length === 40 ? "first 40" : `${data.length}`} failed {data.length === 1 ? "call" : "calls"}</span>}
      </div>
      {loading && <p className="muted">Loading…</p>}
      {error && <p className="err">{error}</p>}
      {data && data.length === 0 && <p className="ok">No failed calls for this variant{kind ? " and kind" : ""}.</p>}
      <ul className="fails">
        {data?.map((f) => (
          <li key={f.scenario_id}>
            <button className="failhead" aria-expanded={open === f.scenario_id}
                    onClick={() => setOpen(open === f.scenario_id ? null : f.scenario_id)}>
              <strong>{label(f.kind)}</strong>
              <span className="muted">{label(f.tenant_id)}</span>
              <span>expected <code>{f.expected}</code>, got <code>{f.outcome}</code></span>
              {f.violations.map((v) => <span className="chip" key={v}>{label(v)}</span>)}
            </button>
            {open === f.scenario_id && (
              <ol className="transcript">
                {f.transcript.map((t, i) => <li key={i} className={t.role}><b>{t.role === "agent" ? "Agent" : "Caller"}</b> {t.text}</li>)}
              </ol>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
