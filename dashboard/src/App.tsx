import { useState } from "react";
import { EvalView } from "./EvalView";
import { TryAgent } from "./TryAgent";

type Tab = "eval" | "try";

export default function App() {
  const [tab, setTab] = useState<Tab>("eval");
  return (
    <div className="shell">
      <header>
        <div>
          <h1>ServiceLine</h1>
          <p className="muted">Voice-booking agent evaluation · demo businesses and synthetic callers only</p>
        </div>
        <nav role="tablist" aria-label="Views">
          <button role="tab" aria-selected={tab === "eval"} onClick={() => setTab("eval")}>Evaluation</button>
          <button role="tab" aria-selected={tab === "try"} onClick={() => setTab("try")}>Try the agent</button>
        </nav>
      </header>
      <main>{tab === "eval" ? <EvalView /> : <TryAgent />}</main>
    </div>
  );
}
