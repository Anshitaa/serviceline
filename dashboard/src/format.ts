export const pct = (x: number | null | undefined, digits = 1): string =>
  x == null ? "–" : `${(x * 100).toFixed(digits).replace(/\.0$/, "")}%`;

export const ms = (x: number): string => (x >= 1000 ? `${(x / 1000).toFixed(2)} s` : `${Math.round(x)} ms`);

/** p-values below 0.001 are reported as "<0.001" rather than a misleading 0. */
export const pLabel = (p: number): string => (p < 0.001 ? "<0.001" : p.toFixed(3));

/** Signed difference in percentage points: 0.278 -> "+27.8 pts". */
export const pts = (d: number): string => `${d > 0 ? "+" : d < 0 ? "−" : ""}${Math.abs(d * 100).toFixed(1)} pts`;

export const label = (snake: string): string => {
  const s = snake.replace(/^demo_/, "").replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
};

/** Background for a heatmap cell: perfect cells stay quiet, failures get a red tint that grows with the miss. */
export const heatColor = (accuracy: number): string => {
  if (accuracy >= 0.9999) return "transparent";
  const alpha = Math.min(0.85, 0.15 + (1 - accuracy) * 0.9);
  return `rgba(179, 52, 31, ${alpha.toFixed(2)})`;
};

/** Significant = the A/B difference is unlikely to be chance at the 5% level. */
export const significant = (p: number): boolean => p < 0.05;
