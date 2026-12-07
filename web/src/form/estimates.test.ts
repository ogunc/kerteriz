import { describe, expect, it, vi } from "vitest";
import type { CatalogType } from "./document";
import {
  cardsOf,
  cardsStatus,
  checkFields,
  estimator,
  messageField,
  notOfferedOf,
  percentileWords,
  startFields,
  valueLabel,
  type EstimateAnswer,
  type EstimateFields,
} from "./estimates";
import type { PreviewAnswer } from "./preview";

function fields(values: string[], more: Partial<EstimateFields> = {}): EstimateFields {
  const start = startFields();
  return {
    ...start,
    rows: start.rows.map((row, i) => ({ ...row, value: values[i] ?? "" })),
    ...more,
  };
}

describe("the fields", () => {
  it("start with the 10th, 50th and 90th percentiles and no values", () => {
    const start = startFields();
    expect(start.rows.map((r) => r.percentile)).toEqual(["10", "50", "90"]);
    expect(start.rows.every((r) => r.value === "")).toBe(true);
    expect(checkFields(start)).toEqual({ state: "incomplete" });
  });

  it("are labelled in plain words", () => {
    expect(percentileWords(10)).toBe("Low: only 1 in 10 cases is below this");
    expect(percentileWords(50)).toBe("Middle: half the cases are below this");
    expect(percentileWords(90)).toBe("High: only 1 in 10 cases is above this");
    expect(percentileWords(5)).toBe("Low: only 1 in 20 cases is below this");
    expect(percentileWords(95)).toBe("High: only 1 in 20 cases is above this");
    expect(percentileWords(30)).toBe("Low: only 30 in 100 cases are below this");
    expect(valueLabel({ percentile: "abc", value: "" })).toBe("Value");
  });
});

describe("the request built from the fields", () => {
  it("has the points in row order, as numbers", () => {
    expect(checkFields(fields(["80", "100", "150"]))).toEqual({
      state: "ready",
      request: {
        points: [
          [10, 80],
          [50, 100],
          [90, 150],
        ],
      },
    });
  });

  it("has the limits only when they are given", () => {
    const check = checkFields(fields(["80", "100", "150"], { lower: "0", upper: " 400 " }));
    expect(check).toMatchObject({ state: "ready", request: { lower: 0, upper: 400 } });
    const none = checkFields(fields(["80", "100", "150"], { lower: "  " }));
    expect(none.state === "ready" && "lower" in none.request).toBe(false);
  });

  it("takes changed percentiles and added rows", () => {
    const f = fields(["1", "2", "3"]);
    f.rows = [
      { percentile: "5", value: "1" },
      ...f.rows.slice(1),
      { percentile: "95", value: "9" },
    ];
    expect(checkFields(f)).toMatchObject({
      state: "ready",
      request: {
        points: [
          [5, 1],
          [50, 2],
          [90, 3],
          [95, 9],
        ],
      },
    });
  });
});

describe("the fields are checked before the engine is asked", () => {
  it("waits for every value", () => {
    expect(checkFields(fields(["80", "", "150"]))).toEqual({ state: "incomplete" });
  });

  it.each([
    [{ v1: "abc" }, "v1", "The value must be a number."],
    [{ p0: "0" }, "p0", "The percentile must be between 0 and 100."],
    [{ p2: "100" }, "p2", "The percentile must be between 0 and 100."],
    [{ p0: "" }, "p0", "Enter a percentile."],
    [{ p1: "5" }, "p1", "The percentiles must increase down the rows: 5 after 10."],
    [{ v1: "70" }, "v1", "The values must increase with the percentile: 70 is not above 80."],
    [{ v2: "100" }, "v2", "The values must increase with the percentile: 100 is not above 100."],
    [{ lower: "80" }, "lower", "The values cannot be below 80, but 80 is."],
    [{ lower: "x" }, "lower", "The limit must be a number."],
    [{ upper: "150" }, "upper", "The values cannot be above 150, but 150 is."],
  ])("%j", (change, field, message) => {
    const f = fields(["80", "100", "150"]);
    for (const [key, text] of Object.entries(change)) {
      if (key === "lower" || key === "upper") f[key] = text;
      else {
        const row = f.rows[Number(key.slice(1))];
        if (row) row[key.startsWith("p") ? "percentile" : "value"] = text;
      }
    }
    const check = checkFields(f);
    expect(check.state).toBe("invalid");
    expect(check.state === "invalid" && check.problems).toEqual({ [field]: message });
  });

  it("checks the limits against each other", () => {
    const check = checkFields(fields(["5", "6", "7"], { lower: "4", upper: "4" }));
    expect(check.state === "invalid" && check.problems.upper).toBe(
      "The values cannot be above 4, but 7 is.",
    );
    const crossed = checkFields(fields(["", "", ""], { lower: "4", upper: "3" }));
    expect(crossed.state === "invalid" && crossed.problems.upper).toBe(
      "This limit must be above the lower one.",
    );
  });

  it("ties a limit named by the engine to its field", () => {
    expect(messageField("lower must be below every value: lower is 90")).toBe("lower");
    expect(messageField("upper must be above every value")).toBe("upper");
    expect(messageField("percentile 10 is given more than once")).toBeUndefined();
  });
});

const CATALOG = [
  { type: "normal", name: "Normal", description: "Symmetric bell curve." },
  { type: "metalog", name: "Metalog", description: "Follows almost any shape." },
  { type: "pert", name: "PERT", description: "Smooth three point estimate." },
] as unknown as CatalogType[];

function preview(mean: number): PreviewAnswer {
  return {
    type: "x",
    mean,
    std: 1,
    p5: 0,
    p50: 1,
    p95: 2,
    support: { lower: null, upper: null },
    infinite: {},
    svg: "<svg></svg>",
  };
}

const ANSWER: EstimateAnswer = {
  points: [
    { percentile: 10, value: 80 },
    { percentile: 50, value: 100 },
    { percentile: 90, value: 120 },
  ],
  lower: null,
  upper: null,
  tolerance: 0.01,
  matches: [
    {
      family: "normal",
      parameters: 2,
      distribution: { type: "normal", mean: 100, std: 15.6 },
      achieved: [80, 100, 120],
      miss: 0,
      preview: preview(100),
    },
    {
      family: "pert",
      parameters: 3,
      distribution: { type: "pert", low: 60, mode: 100, high: 140 },
      achieved: [80.1, 100, 119.9],
      miss: 0.003,
      preview: preview(100),
    },
    {
      family: "metalog",
      parameters: 3,
      distribution: { type: "metalog", coefficients: [100, 15.6, 0] },
      achieved: [80, 100, 120],
      miss: 0,
      preview: preview(100),
    },
  ],
  not_offered: [
    { family: "beta", parameters: 2, kind: "limits", reason: "beta needs both limits" },
  ],
};

describe("the cards", () => {
  it("keep the order the engine returns", () => {
    const cards = cardsOf(ANSWER, CATALOG);
    expect(cards.map((c) => c.family)).toEqual(["normal", "pert", "metalog"]);
    const reversed = { ...ANSWER, matches: [...ANSWER.matches].reverse() };
    expect(cardsOf(reversed, CATALOG).map((c) => c.family)).toEqual(["metalog", "pert", "normal"]);
  });

  it("have the catalog's name and description and the wanted and achieved values", () => {
    const [, pert] = cardsOf(ANSWER, CATALOG);
    expect(pert).toMatchObject({
      name: "PERT",
      description: "Smooth three point estimate.",
      distribution: { type: "pert", low: 60, mode: 100, high: 140 },
    });
    expect(pert?.rows).toEqual([
      { percentile: 10, wanted: 80, achieved: 80.1 },
      { percentile: 50, wanted: 100, achieved: 100 },
      { percentile: 90, wanted: 120, achieved: 119.9 },
    ]);
  });

  it("list the close matches after the exact ones, marked as close", () => {
    const answer: EstimateAnswer = {
      ...ANSWER,
      close_tolerance: 0.05,
      close: [
        {
          family: "triangular",
          parameters: 3,
          distribution: { type: "triangular", low: 50, mode: 100, high: 150 },
          achieved: [79, 100, 121],
          miss: 0.025,
          preview: preview(100),
        },
      ],
    };
    const cards = cardsOf(answer, CATALOG);
    expect(cards.map((c) => [c.family, c.close])).toEqual([
      ["normal", false],
      ["pert", false],
      ["metalog", false],
      ["triangular", true],
    ]);
    expect(cards[3]?.rows).toEqual([
      { percentile: 10, wanted: 80, achieved: 79 },
      { percentile: 50, wanted: 100, achieved: 100 },
      { percentile: 90, wanted: 120, achieved: 121 },
    ]);
    expect(cardsStatus(cards)).toBe(
      "3 distributions match; the first fits best. After them, 1 close match.",
    );
    expect(cardsStatus(cards.slice(3))).toBe(
      "No distribution matches these estimates exactly; 1 close match, the first comes closest.",
    );
    expect(cardsStatus(cards.slice(0, 1))).toBe("1 distribution matches; the first fits best.");
    expect(cardsStatus([])).toMatch(/^No distribution matches these estimates\. Try wider/);
  });

  it("take an answer without close matches", () => {
    expect(cardsOf(ANSWER, CATALOG).every((c) => !c.close)).toBe(true);
  });

  it("list the families not offered with their reasons", () => {
    expect(notOfferedOf(ANSWER, CATALOG)).toEqual([
      { family: "beta", name: "beta", reason: "beta needs both limits" },
    ]);
  });
});

describe("the requests", () => {
  it("wait for a pause and show only the latest answer", async () => {
    vi.useFakeTimers();
    try {
      const fetch = vi.fn(() => Promise.resolve(ANSWER));
      const shown: string[] = [];
      const asking = estimator(fetch, (state) => shown.push(state.state), 100);
      asking.request({ points: [[10, 1]] });
      asking.request({ points: [[10, 2]] });
      await vi.advanceTimersByTimeAsync(150);
      expect(fetch).toHaveBeenCalledTimes(1);
      expect(fetch).toHaveBeenCalledWith({ points: [[10, 2]] });
      expect(shown).toEqual(["waiting", "waiting", "ready"]);
      asking.request({ points: [[10, 3]] });
      asking.cancel();
      await vi.advanceTimersByTimeAsync(150);
      expect(fetch).toHaveBeenCalledTimes(1);
    } finally {
      vi.useRealTimers();
    }
  });
});
