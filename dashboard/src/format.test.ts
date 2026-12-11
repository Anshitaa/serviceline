import { describe, expect, it } from "vitest";
import { heatColor, label, ms, pLabel, pct, pts, significant } from "./format";

describe("format", () => {
  it("formats percentages", () => {
    expect(pct(1)).toBe("100%");
    expect(pct(0.9967)).toBe("99.7%");
    expect(pct(null)).toBe("–");
  });
  it("formats latency", () => {
    expect(ms(384.6)).toBe("385 ms");
    expect(ms(1500)).toBe("1.50 s");
  });
  it("never shows a p-value of exactly 0", () => {
    expect(pLabel(0)).toBe("<0.001");
    expect(pLabel(0.0832)).toBe("0.083");
  });
  it("formats signed point differences", () => {
    expect(pts(0.278)).toBe("+27.8 pts");
    expect(pts(-0.003)).toBe("−0.3 pts");
    expect(pts(0)).toBe("0.0 pts");
  });
  it("makes labels readable", () => {
    expect(label("reject_first_slot")).toBe("Reject first slot");
    expect(label("demo_hvac")).toBe("Hvac");
  });
  it("tints only imperfect heatmap cells, darker for worse", () => {
    expect(heatColor(1)).toBe("transparent");
    const a = Number(heatColor(0.9).split(",")[3].replace(")", ""));
    const b = Number(heatColor(0.2).split(",")[3].replace(")", ""));
    expect(b).toBeGreaterThan(a);
  });
  it("treats p<0.05 as significant", () => {
    expect(significant(0.04)).toBe(true);
    expect(significant(0.083)).toBe(false);
  });
});
