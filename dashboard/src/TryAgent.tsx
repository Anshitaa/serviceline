import { FormEvent, useEffect, useRef, useState } from "react";
import { postJson, useJson } from "./api";
import type { TenantInfo, TurnReply } from "./types";

interface Line { who: "agent" | "caller"; text: string }

export function TryAgent() {
  const tenants = useJson<TenantInfo[]>("/v1/tenants");
  const [tenant, setTenant] = useState("demo_hvac");
  const [callId, setCallId] = useState<string | null>(null);
  const [lines, setLines] = useState<Line[]>([]);
  const [status, setStatus] = useState<string>("");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => { end.current?.scrollIntoView({ block: "nearest" }); }, [lines]);

  const start = async () => {
    setBusy(true); setErr(null); setStatus("");
    try {
      const r = await postJson<{ call_id: string; reply: string }>("/v1/calls", { tenant_id: tenant });
      setCallId(r.call_id); setLines([{ who: "agent", text: r.reply }]);
    } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };

  const send = async (e: FormEvent) => {
    e.preventDefault();
    if (!callId || !text.trim() || busy) return;
    const msg = text.trim();
    setText(""); setBusy(true); setErr(null);
    setLines((l) => [...l, { who: "caller", text: msg }]);
    try {
      const r = await postJson<TurnReply>(`/v1/calls/${callId}/turn`, { text: msg });
      setLines((l) => [...l, { who: "agent", text: r.reply }]);
      if (r.stage === "booked" || r.stage === "ended") {
        setStatus(`Call ended: ${r.outcome}${r.job_id ? ` · job ${r.job_id}` : ""}`);
        setCallId(null);
      }
    } catch (e2) { setErr((e2 as Error).message); } finally { setBusy(false); }
  };

  return (
    <section className="card">
      <h2>Try the agent</h2>
      <p className="muted">Type as the caller. This talks to the same agent the evaluation tests. For speech, open the{" "}
        <a href="/voice">voice test page</a>.</p>
      <div className="row">
        <label>Business{" "}
          <select value={tenant} onChange={(e) => setTenant(e.target.value)} disabled={!!callId}>
            {(tenants.data ?? [{ id: "demo_hvac", name: "HVAC" } as TenantInfo]).map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
          </select>
        </label>
        <button onClick={start} disabled={busy || !!callId}>{lines.length ? "Start new call" : "Start call"}</button>
      </div>
      {err && <p className="err" role="alert">{err}</p>}
      <div className="chat" aria-live="polite">
        {lines.length === 0 && <p className="muted">No call yet.</p>}
        {lines.map((l, i) => <p key={i} className={l.who}><b>{l.who === "agent" ? "Agent" : "You"}</b> {l.text}</p>)}
        <div ref={end} />
      </div>
      {status && <p className="ok">{status}</p>}
      <form onSubmit={send} className="row">
        <input value={text} onChange={(e) => setText(e.target.value)} disabled={!callId || busy}
               placeholder={callId ? "e.g. my AC stopped cooling" : "Start a call first"} aria-label="Your message" />
        <button type="submit" disabled={!callId || busy || !text.trim()}>Send</button>
      </form>
    </section>
  );
}
