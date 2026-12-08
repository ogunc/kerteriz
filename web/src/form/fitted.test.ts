import { describe, expect, it } from "vitest";
import { plainMessage } from "../validation";
import { record, startHistory, undo, redo } from "./history";
import {
  asName,
  linkedName,
  linkedPath,
  nameProblem,
  resolved,
  sourceFor,
  suggestedName,
  takenNames,
  withFittedInput,
  type FittedInput,
} from "./fitted";

const MODEL = {
  name: "project_cost",
  data: { history: { path: "data/history.csv" } },
  inputs: {
    labour: { type: "pert", low: 80, mode: 100, high: 150 },
    rate: 12.5,
  },
  correlations: { pairs: [] },
  outputs: { total: "labour * rate" },
};

const FIXED: FittedInput = {
  name: "cost",
  mode: "fixed",
  family: "lognormal",
  parameters: { mu: 4, sigma: 0.3 },
  column: "Cost (EUR)",
  file: { name: "costs 2024.csv", example: false },
};

describe("the name of a fitted input", () => {
  it("suggests a valid name from the column name", () => {
    expect(asName("Cost (EUR)")).toBe("cost_eur");
    expect(asName("2024 total")).toBe("x_2024_total");
    expect(asName("Ölçü")).toBe("olcu");
    expect(asName("%%")).toBe("input");
    expect(suggestedName("labour", takenNames(MODEL))).toBe("labour_2");
    expect(suggestedName("overrun_pct", takenNames(MODEL))).toBe("overrun_pct");
  });

  it("refuses a name the model already has, and one that is not valid", () => {
    expect(takenNames({ ...MODEL, decisions: { crew: {} } })).toEqual([
      "labour",
      "rate",
      "crew",
      "total",
    ]);
    expect(nameProblem("total", takenNames(MODEL))).toBe(
      "The model already has total. Choose another name.",
    );
    expect(nameProblem("labour", takenNames(MODEL))).toBe(
      "The model already has labour. Choose another name.",
    );
    expect(nameProblem("", [])).toBe("A name is required.");
    expect(nameProblem("1x", [])).toBe(
      "Use letters, digits and _ only, not starting with a digit.",
    );
    expect(nameProblem("cost", takenNames(MODEL))).toBeUndefined();
  });
});

describe("adding a fitted input to the model", () => {
  it("writes a fixed input with its parameters after the other inputs", () => {
    const next = withFittedInput(MODEL, FIXED);
    expect(Object.keys(next)).toEqual(Object.keys(MODEL));
    expect(next.inputs).toEqual({
      ...MODEL.inputs,
      cost: { type: "lognormal", mu: 4, sigma: 0.3 },
    });
    expect(next.data).toBe(MODEL.data);
    expect(Object.keys(next.inputs as object)).toEqual(["labour", "rate", "cost"]);
  });

  it("writes a linked input as a fit input with a data source for the file", () => {
    const next = withFittedInput(MODEL, { ...FIXED, mode: "linked" });
    expect(next.data).toEqual({
      history: { path: "data/history.csv" },
      costs_2024: { path: "files/costs 2024.csv" },
    });
    expect((next.inputs as Record<string, unknown>).cost).toEqual({
      type: "fit",
      data: "costs_2024",
      column: "Cost (EUR)",
      candidates: ["lognormal"],
    });
  });

  it("adds the data section where model.md puts it, in a model without one", () => {
    const bare = { name: "m", outputs: { t: "1" } };
    const next = withFittedInput(bare, { ...FIXED, mode: "linked" });
    expect(Object.keys(next)).toEqual(["name", "data", "inputs", "outputs"]);
  });

  it("reuses a data source that reads the same file", () => {
    const linked = withFittedInput(MODEL, { ...FIXED, mode: "linked" });
    const again = withFittedInput(linked, { ...FIXED, name: "cost2", mode: "linked" });
    expect(Object.keys(again.data as object)).toEqual(["history", "costs_2024"]);
    expect((again.inputs as Record<string, { data?: string }>).cost2?.data).toBe("costs_2024");
    // an example's data file is named where it is in the examples
    const example = { name: "project_cost/data/history.csv", example: true };
    expect(linkedPath(example)).toBe("../examples/project_cost/data/history.csv");
    expect(resolved(linkedPath(example))).toBe(
      "/home/pyodide/examples/project_cost/data/history.csv",
    );
    expect(sourceFor(MODEL, example)).toEqual({ name: "history_2", added: true });
    const own = { data: { h: { path: "../examples/project_cost/./data/history.csv" } } };
    expect(sourceFor(own, example)).toEqual({ name: "h", added: false });
  });

  it("is one step of the form's history, which undo takes back and redo makes again", () => {
    const start = startHistory<Record<string, unknown>>(MODEL);
    const added = record(start, withFittedInput(MODEL, { ...FIXED, mode: "linked" }));
    const undone = undo(added);
    expect(undone.present).toBe(MODEL);
    expect(redo(undone).present).toBe(added.present);
  });
});

describe("a linked file that is not attached", () => {
  it("is said plainly, with where to attach it again", () => {
    expect(linkedName("/home/pyodide/models/files/costs 2024.csv")).toBe("costs 2024.csv");
    expect(linkedName("/home/pyodide/models/data/history.csv")).toBeUndefined();
    expect(
      plainMessage("input 'cost': data file not found: /home/pyodide/models/files/costs.csv"),
    ).toBe(
      "input 'cost': its data file costs.csv is not attached in this visit. Attach it again in " +
        "the Data tab with Attach again…; the model is then checked again.",
    );
    const other = "input 'x': data file not found: /home/pyodide/models/data/gone.csv";
    expect(plainMessage(other)).toBe(other);
  });
});
