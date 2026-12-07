import { describe, expect, it } from "vitest";
import {
  parseTarget,
  parseTolerance,
  percentileColumns,
  roundUp,
  SECTIONS,
  settledText,
  START_OPEN,
  suggestedSamples,
  summaryColumns,
  targetText,
  toggleSection,
  whyNot,
} from "./results";

const RUN = { inputs: ["labour", "material"], outputs: ["total"], n: 10000 };

describe("the section state", () => {
  it("opens the summary and the distribution of a new run, the others wait", () => {
    expect(SECTIONS.map((s) => s.key)).toEqual([
      "summary",
      "distribution",
      "drivers",
      "relationship",
      "stability",
    ]);
    expect(START_OPEN).toEqual({
      summary: true,
      distribution: true,
      drivers: false,
      relationship: false,
      stability: false,
    });
  });

  it("toggles one section and leaves the others", () => {
    const opened = toggleSection(START_OPEN, "drivers");
    expect(opened.drivers).toBe(true);
    expect(opened.summary).toBe(true);
    expect(toggleSection(opened, "drivers")).toEqual(START_OPEN);
    expect(START_OPEN.drivers).toBe(false); // not changed in place
  });

  it("says why a section does not apply", () => {
    for (const { key } of SECTIONS) expect(whyNot(key, RUN)).toBeUndefined();
    const fixed = { inputs: [], outputs: ["total"], n: 100 };
    expect(whyNot("drivers", fixed)).toMatch(/no uncertain input/);
    expect(whyNot("relationship", fixed)).toMatch(/single variable/);
    expect(whyNot("stability", fixed)).toBeUndefined();
    expect(whyNot("drivers", { inputs: ["a"], outputs: [], n: 100 })).toMatch(/no output/);
    expect(whyNot("stability", { ...RUN, n: 1 })).toMatch(/one sample/);
  });
});

describe("the summary columns", () => {
  const row = { variable: "total", mean: 1, std: 2, min: 0, p5: 1, p50: 2, p95: 3, max: 4, sem: 0 };

  it("list the percentiles in order", () => {
    expect(percentileColumns({ p95: 1, p5: 2, p50: 3, mean: 0 })).toEqual(["p5", "p50", "p95"]);
    expect(percentileColumns(undefined)).toEqual([]);
  });

  it("show the chosen percentiles between min and max", () => {
    expect(summaryColumns(row, ["p95", "p5"])).toEqual(["mean", "std", "min", "p5", "p95", "max"]);
    expect(summaryColumns(row, [])).toEqual(["mean", "std", "min", "max"]);
  });
});

describe("the target value", () => {
  it("is parsed as typed", () => {
    expect(parseTarget("")).toEqual({ state: "empty" });
    expect(parseTarget(" 250 ")).toEqual({ state: "ready", value: 250 });
    expect(parseTarget("-1.5e2")).toEqual({ state: "ready", value: -150 });
    expect(parseTarget("abc").state).toBe("invalid");
    expect(parseTarget("Infinity").state).toBe("invalid");
  });

  it("shows the probability on each side as a share and in per cent", () => {
    expect(targetText("total", 250, 0.9369, 0.0631)).toBe(
      "P(total ≤ 250) = 0.9369 (93.7 %); P(total > 250) = 0.0631 (6.31 %)",
    );
    expect(targetText("x", 0.5, 1, 0)).toBe("P(x ≤ 0.5) = 1 (100 %); P(x > 0.5) = 0 (0 %)");
  });
});

describe("the stability sentence", () => {
  it("says settled within the tolerance", () => {
    const text = settledText(
      "total",
      { statistic: "mean", final: 185.8, change: 0.00141, converged: true },
      0.01,
      10000,
    );
    expect(text).toBe(
      "The mean of total has settled: over the last quarter of the 10,000 samples it moved " +
        "by at most 0.141 %, within the tolerance of 1 %.",
    );
  });

  it("says not settled and suggests more samples", () => {
    const text = settledText(
      "total",
      { statistic: "p90", final: 233, change: 0.0221, converged: false },
      0.001,
      50,
    );
    expect(text).toMatch(/^The 90th percentile of total has not settled: .* up to 2\.21 %/);
    expect(text).toMatch(/Increase the samples, for example to 50,000, and run again\.$/);
  });

  it("suggests at least four times the samples, rounded", () => {
    expect(roundUp(24500)).toBe(50000);
    expect(roundUp(1000)).toBe(1000);
    expect(roundUp(1001)).toBe(2000);
    expect(suggestedSamples(10000, 0.011, 0.01)).toBe(50000);
    expect(suggestedSamples(50, 0.0221, 0.001)).toBe(50000);
    expect(suggestedSamples(100, null, 0.01)).toBe(500);
  });

  it("takes the tolerance in per cent", () => {
    expect(parseTolerance("1")).toEqual({ ok: true, value: 0.01 });
    expect(parseTolerance("0")).toMatchObject({ ok: false });
    expect(parseTolerance("")).toMatchObject({ ok: false });
    expect(parseTolerance("100")).toMatchObject({ ok: false });
  });
});
