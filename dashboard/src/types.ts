export interface Meta {
  created: string; calls: number; concurrency: number; seed: number; utilization: number;
  capacity_multiplier: number; llm_backend: string; simulated_latency: boolean; note: string;
}
export interface Latency { p50: number; p95: number; p99: number }
export interface Group { calls: number; accuracy: number }
export interface Summary {
  calls: number; accuracy: number; booking_rate: number | null; calls_with_violations: number;
  violations_by_type: Record<string, number>; avg_turns: number; turn_latency_ms: Latency;
  wall_seconds: number; calls_per_second: number | null; by_kind: Record<string, Group>;
  by_tenant: Record<string, Group>; failure_patterns: Record<string, number>; double_bookings: number;
}
export interface VariantConfig { name: string; batch_questions: boolean; enforce_policy: boolean; disclose_fee: boolean }
export interface Histogram { edges: number[]; counts: number[] }
export interface VariantView {
  config: VariantConfig; summary: Summary; matrix: Record<string, Record<string, Group>>; latency_hist: Histogram;
}
export interface Comparison { a: string; b: string; diff: number; z: number; p_value: number }
export interface RunView { meta: Meta; comparison: Comparison[]; variants: Record<string, VariantView> }
export interface TranscriptTurn { role: "agent" | "caller"; text: string }
export interface FailedCall {
  scenario_id: string; kind: string; tenant_id: string; expected: string; outcome: string;
  violations: string[]; turns: number; transcript: TranscriptTurn[];
}
export interface TenantInfo { id: string; name: string; vertical: string; job_types: string[]; after_hours_fee: number }
export interface TurnReply { reply: string; stage: string; outcome: string | null; job_id: string | null; latency_ms: number }
