import { describe, expect, it } from "vitest";
import type { CommandDocument } from "../engine/engine";
import { asInspection, cellText, chartText, summaryOf, whyNoNumbers, whyNoValues } from "./inspect";

const INSPECTION = asInspection({
  command: "inspect_table",
  warnings: [],
  rows: 3,
  format: "csv",
  seconds: 0.01,
  columns: [
    { name: "cost", type: "number", missing: 1 },
    { name: "site", type: "text", missing: 0 },
    { name: "late", type: "true or false", missing: 0 },
    { name: "gap", type: "number", missing: 3 },
  ],
  head: { columns: ["cost", "site", "late", "gap"], rows: [[1.5, "north", true, null]] },
});

describe("what the Data tab says of a column", () => {
  it("says why a column with no values has no summary or chart", () => {
    const [cost, , , gap] = INSPECTION.columns;
    expect(cost && whyNoValues(INSPECTION, cost)).toBeUndefined();
    expect(gap && whyNoValues(INSPECTION, gap)).toBe(
      "gap has no values: it is missing in every row, so there is nothing to summarize or chart.",
    );
    const empty = { ...INSPECTION, rows: 0 };
    expect(cost && whyNoValues(empty, cost)).toBe(
      "The file has no rows, so this column has no values.",
    );
  });

  it("says why a text or true or false column has no numeric statistics", () => {
    const [cost, site, late] = INSPECTION.columns;
    expect(cost && whyNoNumbers(cost)).toBeUndefined();
    expect(site && whyNoNumbers(site)).toMatch(
      /^site is a text column, so it has no mean, spread or percentiles/,
    );
    expect(late && whyNoNumbers(late)).toMatch(/^late is a true or false column/);
    expect(whyNoNumbers({ name: "n", type: "whole number", missing: 0 })).toBeUndefined();
  });

  it("finds the row of a column in a describe answer", () => {
    const answer: CommandDocument = {
      command: "describe",
      warnings: [],
      numeric: [{ column: "cost", count: 2, mean: 1.25 }],
      categorical: [{ column: "site", count: 3, most_frequent: "north" }],
    };
    expect(summaryOf(answer, "cost")).toEqual({
      kind: "numeric",
      row: { column: "cost", count: 2, mean: 1.25 },
    });
    expect(summaryOf(answer, "site")?.kind).toBe("other");
    expect(summaryOf(answer, "nope")).toBeUndefined();
  });

  it("writes cells and chart texts", () => {
    expect(cellText(null)).toBe("");
    expect(cellText(1234.56789)).toBe("1234.57");
    expect(cellText("north")).toBe("north");
    expect(cellText(true)).toBe("true");
    const histogram = chartText(
      {
        command: "column_chart",
        warnings: [],
        kind: "histogram",
        table: [
          { left: 0, right: 1 },
          { left: 1, right: 2 },
        ],
      },
      "cost",
    );
    expect(histogram.alternative).toBe("2 bins from 0 to 2.");
    const bars = chartText(
      {
        command: "column_chart",
        warnings: [],
        kind: "frequency",
        table: [{ value: "north", count: 2 }],
      },
      "site",
    );
    expect(bars.alternative).toBe("Most frequent: north 2.");
  });
});
