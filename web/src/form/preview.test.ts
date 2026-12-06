import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { CatalogType } from "./document";
import {
  messageField,
  previewer,
  previewNumbers,
  previewProblem,
  previewText,
  type PreviewAnswer,
  type PreviewState,
} from "./preview";

const PERT: CatalogType = {
  type: "pert",
  name: "PERT",
  description: "Smooth three point estimate",
  discrete: false,
  truncation: true,
  parameters: [
    { name: "low", description: "", kind: "number", required: true },
    { name: "mode", description: "", kind: "number", required: true },
    { name: "high", description: "", kind: "number", required: true },
    {
      name: "shape",
      description: "",
      kind: "number",
      required: false,
      default: 4,
      bounds: { exclusive_minimum: 0 },
    },
  ],
  rules: ["low <= mode <= high", "low < high"],
  example: { type: "pert", low: 1, mode: 2, high: 4 },
};

const DISCRETE: CatalogType = {
  type: "discrete",
  name: "Discrete",
  description: "",
  discrete: true,
  truncation: false,
  parameters: [
    { name: "values", description: "", kind: "list", required: true, bounds: { min_items: 1 } },
    {
      name: "probabilities",
      description: "",
      kind: "list",
      required: true,
      bounds: { minimum: 0, min_items: 1 },
    },
  ],
  rules: ["as many probabilities as values", "probabilities sum to 1"],
  example: {},
};

function answer(p50: number): PreviewAnswer {
  return {
    type: "pert",
    mean: p50,
    std: 1,
    p5: p50 - 2,
    p50,
    p95: p50 + 2,
    support: { lower: 0, upper: null },
    infinite: {},
    svg: "<svg/>",
  };
}

describe("why a preview cannot be drawn", () => {
  it("names missing and malformed parameters", () => {
    expect(previewProblem(PERT, { type: "pert", low: 1 })).toEqual({
      message: "Enter mode and high to see the distribution.",
      field: "mode",
    });
    expect(previewProblem(PERT, { low: 1, mode: "2x", high: 3 })).toEqual({
      message: "mode must be a number.",
      field: "mode",
    });
    expect(previewProblem(PERT, { low: 1, mode: 2, high: 3, shape: 0 })?.message).toBe(
      "shape must be greater than 0.",
    );
    expect(previewProblem(PERT, { low: 1, mode: 2, high: 3, upper: "x" })?.field).toBe("upper");
    expect(previewProblem(DISCRETE, { values: [1, 2], probabilities: [0.5, -1] })?.message).toBe(
      "each of probabilities must be at least 0.",
    );
  });

  it("checks the catalog's rules", () => {
    expect(previewProblem(PERT, { low: 1, mode: 5, high: 3 })).toEqual({
      message: "mode must be at most high.",
      field: "mode",
    });
    expect(previewProblem(PERT, { low: 3, mode: 3, high: 3 })).toEqual({
      message: "low must be less than high.",
      field: "low",
    });
    expect(previewProblem(PERT, { low: 1, mode: 2, high: 3 })).toBeUndefined();
    // rules in words are left to the engine
    expect(previewProblem(DISCRETE, { values: [1, 2], probabilities: [0.5] })).toBeUndefined();
  });

  it("finds the parameter an engine message is about", () => {
    expect(messageField("std must be > 0, got -1")).toBe("std");
    expect(messageField("probabilities must sum to 1, got 0.5")).toBe("probabilities");
    expect(messageField("truncation bounds leave no probability mass")).toBeUndefined();
  });
});

describe("the numbers of a preview", () => {
  it("shows them as the command line does, and infinity in words", () => {
    expect(previewNumbers(answer(21.2654321))).toEqual([
      ["mean", "21.2654"],
      ["std", "1"],
      ["P5", "19.2654"],
      ["P50", "21.2654"],
      ["P95", "23.2654"],
    ]);
    const heavy = { ...answer(3), mean: null, std: null, infinite: { mean: "inf", std: "inf" } };
    expect(previewNumbers(heavy as PreviewAnswer).slice(0, 2)).toEqual([
      ["mean", "infinite"],
      ["std", "infinite"],
    ]);
    expect(previewText("PERT", answer(3), false)).toBe(
      "Density curve of the PERT distribution, from 0 to infinity: mean 3, standard " +
        "deviation 1, 5th percentile 1, median 3, 95th percentile 5.",
    );
  });
});

describe("preview requests", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  function setup() {
    const asked: { value: number; resolve: (a: PreviewAnswer) => void }[] = [];
    const shown: [PreviewState, number][] = [];
    const requests = previewer<number>(
      (value) =>
        new Promise((resolve) => {
          asked.push({ value, resolve });
        }),
      (state, value) => shown.push([state, value]),
      250,
    );
    return { asked, shown, requests };
  }

  it("waits for typing to pause", () => {
    const { asked, requests } = setup();
    requests.request(1);
    vi.advanceTimersByTime(100);
    requests.request(2);
    vi.advanceTimersByTime(249);
    expect(asked).toEqual([]);
    vi.advanceTimersByTime(1);
    expect(asked.map((a) => a.value)).toEqual([2]);
  });

  it("never lets a slow answer overwrite a newer one", async () => {
    const { asked, shown, requests } = setup();
    requests.request(1);
    vi.advanceTimersByTime(250);
    requests.request(2);
    vi.advanceTimersByTime(250);
    // the answer to 2 comes first, then the slow answer to 1
    asked[1]?.resolve(answer(2));
    await vi.runAllTimersAsync();
    asked[0]?.resolve(answer(1));
    await vi.runAllTimersAsync();
    expect(shown.map(([state, value]) => [state.state, value])).toEqual([["ready", 2]]);
  });

  it("drops every answer after cancel", async () => {
    const { asked, shown, requests } = setup();
    requests.request(1);
    vi.advanceTimersByTime(250);
    requests.cancel();
    asked[0]?.resolve(answer(1));
    await vi.runAllTimersAsync();
    requests.request(3);
    await vi.runAllTimersAsync();
    expect(asked.map((a) => a.value)).toEqual([1, 3]);
    expect(shown).toEqual([]);
  });
});
