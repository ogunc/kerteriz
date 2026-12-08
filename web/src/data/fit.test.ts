import { describe, expect, it } from "vitest";
import {
  asFitted,
  criterionValue,
  fitLine,
  parametersText,
  sampleText,
  whyNoFit,
  whyNotLinked,
} from "./fit";
import type { Inspection } from "./inspect";

const INSPECTION: Inspection = {
  rows: 10,
  columns: [],
  head: { columns: [], rows: [] },
  format: "csv",
  seconds: 0,
};

const DOCUMENT = {
  command: "fit",
  warnings: [],
  data: "/home/pyodide/data/1/history.csv",
  column: "cost",
  n: 392,
  dropped: 8,
  criterion: "aic",
  best_name: "lognormal",
  table: [
    {
      family: "lognormal",
      rank: 1,
      parameters: { mu: 4.0, sigma: 0.3 },
      k: 2,
      aic: 3500.25,
      bic: 3508.1,
      ks: 0.03,
      test: "ks",
      statistic: 0.03,
      p_value: 0.8,
      skipped: null,
    },
    {
      family: "metalog",
      rank: 2,
      parameters: { coefficients: [55, 10, 1.5, 0.2] },
      k: 4,
      aic: 3502,
      bic: 3510,
      ks: 0.04,
      test: "ks",
      statistic: 0.04,
      p_value: 0.5,
      skipped: null,
    },
    { family: "poisson", rank: null, k: 1, skipped: "needs whole numbers" },
  ],
  charts: { lognormal: "<svg>a</svg>", metalog: "<svg>b</svg>" },
};

describe("whether a column can be fitted", () => {
  it("fits a numeric column with enough values", () => {
    expect(whyNoFit(INSPECTION, { name: "x", type: "number", missing: 2 })).toBeUndefined();
    expect(whyNoFit(INSPECTION, { name: "n", type: "whole number", missing: 0 })).toBeUndefined();
  });

  it("says why a column that is not numbers cannot be fitted", () => {
    expect(whyNoFit(INSPECTION, { name: "site", type: "text", missing: 0 })).toBe(
      "site is a text column: only a column of numbers can be fitted.",
    );
    expect(whyNoFit(INSPECTION, { name: "late", type: "true or false", missing: 0 })).toBe(
      "late is a true or false column: only a column of numbers can be fitted.",
    );
  });

  it("says why a column with no values or too few cannot be fitted", () => {
    expect(whyNoFit(INSPECTION, { name: "gap", type: "number", missing: 10 })).toBe(
      "gap has no values: it is missing in every row, so there is nothing to fit.",
    );
    expect(whyNoFit(INSPECTION, { name: "few", type: "number", missing: 6 })).toBe(
      "few has only 4 values; fitting needs at least 5.",
    );
    expect(whyNoFit(INSPECTION, { name: "one", type: "number", missing: 9 })).toBe(
      "one has only 1 value; fitting needs at least 5.",
    );
  });

  it("offers a link only for a column without missing values", () => {
    expect(whyNotLinked({ name: "x", type: "number", missing: 0 })).toBeUndefined();
    expect(whyNotLinked({ name: "x", type: "number", missing: 1 })).toMatch(
      /^Linked is not offered: x has 1 missing value, /,
    );
  });
});

describe("the candidates of a fit", () => {
  const fitted = asFitted(DOCUMENT);

  it("reads the fitted families in rank order and the skipped ones apart", () => {
    expect(fitted.candidates.map((c) => c.family)).toEqual(["lognormal", "metalog"]);
    expect(fitted.skipped).toEqual([{ family: "poisson", reason: "needs whole numbers" }]);
    expect(fitted.best).toBe("lognormal");
    expect(fitted.charts.metalog).toBe("<svg>b</svg>");
    expect(fitted.sample).toBeUndefined();
    expect(sampleText(fitted)).toBeUndefined();
  });

  it("shows the parameters, the criterion and what was fitted", () => {
    const [lognormal, metalog] = fitted.candidates;
    expect(lognormal && parametersText(lognormal.parameters)).toBe("mu 4, sigma 0.3");
    expect(metalog && parametersText(metalog.parameters)).toBe("coefficients [55, 10, 1.5, 0.2]");
    expect(lognormal && criterionValue(fitted, lognormal)).toBe(3500.25);
    expect(lognormal && criterionValue({ ...fitted, criterion: "bic" }, lognormal)).toBe(3508.1);
    expect(fitLine(fitted)).toBe("392 values, 8 missing left out, ranked by AIC, lower is better.");
  });

  it("says when the fit used a sample", () => {
    const sampled = asFitted({ ...DOCUMENT, n: 600000, subsample: { size: 200000, seed: 0 } });
    expect(sampled.sample).toEqual({ size: 200000, seed: 0 });
    expect(sampleText(sampled)).toBe(
      "The column has more values than the engine fits at once, so every family was fitted " +
        "and ranked on a random sample of 200,000 of the 600,000 values (seed 0); the chart " +
        "shows every value.",
    );
  });
});
