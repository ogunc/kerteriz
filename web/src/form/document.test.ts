import { describe, expect, it } from "vitest";
import {
  changeKind,
  formulasUsing,
  FUNCTIONS,
  inputRows,
  kindOf,
  otherSections,
  parseList,
  parseNumber,
  renameInFormula,
  renameInFormulas,
  usesName,
  withInputs,
  withKey,
  withOutputs,
  type CatalogType,
} from "./document";
import modelDocs from "../../../docs/model.md?raw";

const PERT: CatalogType = {
  type: "pert",
  name: "PERT",
  description: "three point",
  discrete: false,
  truncation: true,
  parameters: [
    { name: "low", description: "", kind: "number", required: true },
    { name: "mode", description: "", kind: "number", required: true },
    { name: "high", description: "", kind: "number", required: true },
    { name: "shape", description: "", kind: "number", required: false, default: 4 },
  ],
  rules: [],
  example: { type: "pert", low: 1, mode: 3, high: 8 },
};
const NORMAL: CatalogType = {
  ...PERT,
  type: "normal",
  name: "Normal",
  parameters: [
    { name: "mean", description: "", kind: "number", required: true },
    { name: "std", description: "", kind: "number", required: true },
  ],
  example: { type: "normal", mean: 10, std: 2 },
};
const EMPIRICAL: CatalogType = {
  ...PERT,
  type: "empirical",
  truncation: false,
  parameters: [{ name: "values", description: "", kind: "list", required: true }],
  example: { type: "empirical", values: [1, 2] },
};
const CATALOG = [PERT, NORMAL, EMPIRICAL];

describe("the rename rule", () => {
  it("renames whole words only", () => {
    expect(renameInFormula("a + ab + ba + a_1 + a", "a", "x")).toBe("x + ab + ba + a_1 + x");
    expect(renameInFormula("max(a,a)*a2", "a", "cost")).toBe("max(cost,cost)*a2");
    expect(renameInFormula("rate*2 + rate2", "rate", "r")).toBe("r*2 + rate2");
  });

  it("treats digits and letters beyond ASCII as part of a name", () => {
    expect(renameInFormula("é + aé + a", "a", "b")).toBe("é + aé + b");
    expect(renameInFormula("1a + a1 + (a)", "a", "b")).toBe("1a + a1 + (b)");
  });

  it("escapes nothing it should not", () => {
    expect(renameInFormula("a.b + a", "a", "$&")).toBe("$&.b + $&");
    expect(usesName("ab", "a")).toBe(false);
    expect(usesName("x", "")).toBe(false);
  });

  it("finds and renames in every formula, keeping the rest of the document", () => {
    const doc = {
      name: "m",
      inputs: { a: 1 },
      correlations: { pairs: [] },
      outputs: { y: "a * 2", z: "y + ab", w: "a + y" },
    };
    expect(formulasUsing(doc, "a")).toEqual(["y", "w"]);
    const renamed = renameInFormulas(doc, "a", "b");
    expect(renamed.outputs).toEqual({ y: "b * 2", z: "y + ab", w: "b + y" });
    expect(Object.keys(renamed)).toEqual(Object.keys(doc));
    expect(renamed.correlations).toBe(doc.correlations);
    expect(renameInFormulas(doc, "q", "b")).toBe(doc);
  });
});

describe("documents", () => {
  it("adds a section in the order of model.md and keeps the others in place", () => {
    const doc = { name: "m", correlations: { pairs: [] }, optimize: {} };
    expect(Object.keys(withKey(doc, "inputs", { a: 1 }))).toEqual([
      "name",
      "inputs",
      "correlations",
      "optimize",
    ]);
    expect(Object.keys(withKey(doc, "outputs", { y: "1" }))).toEqual([
      "name",
      "correlations",
      "outputs",
      "optimize",
    ]);
    expect(withKey(doc, "name", undefined)).toEqual({ correlations: { pairs: [] }, optimize: {} });
    expect(otherSections(doc)).toEqual(["correlations", "optimize"]);
  });

  it("writes rows back in their order and removes an empty section", () => {
    const doc = { name: "m", inputs: { a: 1, b: 2 }, outputs: { y: "a" } };
    const rows = inputRows(doc).reverse();
    expect(Object.keys(withInputs(doc, rows).inputs as object)).toEqual(["b", "a"]);
    expect(withOutputs(doc, [])).toEqual({ name: "m", inputs: { a: 1, b: 2 } });
  });

  it("tells the kinds of inputs", () => {
    expect(kindOf(3, CATALOG)).toEqual({ kind: "constant" });
    expect(kindOf({ type: "pert", low: 1, mode: 2, high: 3, lower: 1 }, CATALOG).kind).toBe(
      "distribution",
    );
    expect(kindOf({ type: "fit", data: "h", column: "c" }, CATALOG).kind).toBe("other");
    expect(kindOf({ type: "empirical", data: "h", column: "c" }, CATALOG).kind).toBe("other");
    expect(kindOf({ type: "empirical", values: [1] }, CATALOG).kind).toBe("distribution");
    expect(kindOf({ type: "normal", mean: 1, std: 1, extra: 1 }, CATALOG).kind).toBe("other");
    expect(kindOf({ type: "nope" }, CATALOG).kind).toBe("other");
  });

  it("keeps parameters of the same name when the kind changes", () => {
    expect(changeKind({ type: "pert", low: 1, mode: 2, high: 5 }, "normal", CATALOG)).toEqual({
      type: "normal",
      mean: 10,
      std: 2,
    });
    expect(changeKind({ type: "normal", mean: 4, std: 1, lower: 0 }, "pert", CATALOG)).toEqual({
      type: "pert",
      low: 1,
      mode: 3,
      high: 8,
      lower: 0,
    });
    expect(changeKind({ type: "normal", mean: 4, std: 1 }, "constant", CATALOG)).toBe(4);
  });

  it("reads numbers and lists from fields", () => {
    expect(parseNumber(" 1.5 ")).toBe(1.5);
    expect(parseNumber("-2e3")).toBe(-2000);
    expect(parseNumber("")).toBeUndefined();
    expect(parseNumber("1,5")).toBe("1,5");
    expect(parseNumber("0x10")).toBe("0x10");
    expect(parseList("1, 2 3")).toEqual([1, 2, 3]);
    expect(parseList("1, x")).toBe("1, x");
  });

  it("lists the functions docs/model.md allows", () => {
    const row = modelDocs.split("\n").find((line) => line.startsWith("| Functions |")) ?? "";
    const listed = [...row.matchAll(/`(\w+)\(?/g)].map((m) => m[1]);
    expect(FUNCTIONS).toEqual(listed);
  });
});
