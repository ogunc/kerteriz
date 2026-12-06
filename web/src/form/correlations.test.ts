import { describe, expect, it } from "vitest";
import {
  dropQuestion,
  gridOf,
  isCorrelationMessage,
  pairsInMessage,
  pairsOf,
  pairValue,
  readCorrelations,
  removePairs,
  renameInPairs,
  setPair,
  uncertainNames,
  withCorrelations,
  type Pair,
} from "./correlations";

const DOC = {
  name: "m",
  inputs: {
    a: { type: "normal", mean: 0, std: 1 },
    b: { type: "pert", low: 1, mode: 2, high: 4 },
    k: 3,
    c: { type: "fit", data: "history", column: "x" },
  },
  correlations: {
    pairs: [
      { between: ["a", "b"], value: 0.5 },
      { between: ["c", "a"], value: -0.2 },
    ],
  },
  outputs: { y: "a + b + k + c" },
};

describe("the correlations section", () => {
  it("lists every input that is not a fixed number", () => {
    expect(uncertainNames(DOC)).toEqual(["a", "b", "c"]);
  });

  it("turns the pairs into a grid and back", () => {
    const c = readCorrelations(DOC);
    if (!c) throw new Error("not read");
    const names = uncertainNames(DOC);
    const grid = gridOf(names, c.pairs);
    expect(grid).toEqual([
      [1, 0.5, -0.2],
      [0.5, 1, 0],
      [-0.2, 0, 1],
    ]);
    expect(pairsOf(names, grid)).toEqual([
      { a: "a", b: "b", value: 0.5 },
      { a: "a", b: "c", value: -0.2 },
    ]);
  });

  it("mirrors the upper half and keeps the diagonal at 1", () => {
    const names = ["a", "b", "c"];
    const pairs = setPair([], "b", "c", 0.3);
    const grid = gridOf(names, pairs);
    expect(grid[1]?.[2]).toBe(0.3);
    expect(grid[2]?.[1]).toBe(0.3);
    for (let i = 0; i < 3; i++) expect(grid[i]?.[i]).toBe(1);
    expect(pairValue(pairs, "c", "b")).toBe(0.3);
    // a value set from either side changes the one pair
    const changed = setPair(pairs, "c", "b", -0.4);
    expect(changed).toEqual([{ a: "b", b: "c", value: -0.4 }]);
    // empty or 0 removes it
    expect(setPair(changed, "b", "c", undefined)).toEqual([]);
    expect(setPair(changed, "b", "c", 0)).toEqual([]);
  });

  it("writes only the non zero pairs, and no section without pairs", () => {
    const pairs: Pair[] = [
      { a: "a", b: "b", value: 0.5 },
      { a: "a", b: "c", value: 0 },
    ];
    const base = { method: "iman_conover", df: undefined, adjust: false, rest: {} };
    const doc = withCorrelations({ name: "m", inputs: {}, outputs: {} }, { ...base, pairs });
    expect(Object.keys(doc)).toEqual(["name", "inputs", "correlations", "outputs"]);
    expect(doc.correlations).toEqual({ pairs: [{ between: ["a", "b"], value: 0.5 }] });
    expect(withCorrelations(doc, { ...base, pairs: [] })).not.toHaveProperty("correlations");
    const t = withCorrelations(doc, { ...base, method: "t_copula", df: 4, adjust: true, pairs });
    expect(t.correlations).toEqual({
      method: "t_copula",
      df: 4,
      adjust: true,
      pairs: [{ between: ["a", "b"], value: 0.5 }],
    });
    // df only goes with a t copula
    const g = withCorrelations(doc, { ...base, method: "gaussian_copula", df: 4, pairs });
    expect(g.correlations).toEqual({
      method: "gaussian_copula",
      pairs: [{ between: ["a", "b"], value: 0.5 }],
    });
  });

  it("leaves a section of another form to the Text view", () => {
    expect(readCorrelations({ correlations: { pairs: [["a", "b", 0.5]] } })).toBeUndefined();
    expect(readCorrelations({ correlations: { method: "other", pairs: [] } })).toBeUndefined();
    expect(readCorrelations({})?.pairs).toEqual([]);
  });

  it("renames an input in its pairs", () => {
    const doc = renameInPairs(DOC, "a", "x");
    expect(doc.correlations).toEqual({
      pairs: [
        { between: ["x", "b"], value: 0.5 },
        { between: ["c", "x"], value: -0.2 },
      ],
    });
    expect(renameInPairs(DOC, "nope", "x")).toBe(DOC);
  });

  it("removes the pairs of an input, after a question", () => {
    expect(dropQuestion(DOC, "a", "Remove input a")).toBe(
      "Remove input a and remove its 2 correlation pairs?",
    );
    expect(dropQuestion(DOC, "b", "Make b a fixed number")).toBe(
      "Make b a fixed number and remove its correlation pair?",
    );
    expect(dropQuestion(DOC, "k", "Remove input k")).toBeUndefined();
    expect(removePairs(DOC, "b").correlations).toEqual({
      pairs: [{ between: ["c", "a"], value: -0.2 }],
    });
    expect(removePairs(removePairs(DOC, "b"), "a")).not.toHaveProperty("correlations");
  });

  it("finds the pairs an engine message names", () => {
    const pairs = readCorrelations(DOC)?.pairs ?? [];
    const constant = "correlations: pair a-k: input 'k' is a constant and cannot be correlated";
    expect(isCorrelationMessage(constant)).toBe(true);
    expect(pairsInMessage(constant, pairs)).toEqual([["a", "k"]]);
    const range = "invalid model:; correlations.pairs.1.value: Input should be less than 1";
    expect(isCorrelationMessage(range)).toBe(true);
    expect(pairsInMessage(range, pairs)).toEqual([["c", "a"]]);
    expect(isCorrelationMessage("output 'y': unknown name 'z'")).toBe(false);
  });
});
