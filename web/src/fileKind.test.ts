import { describe, expect, it } from "vitest";
import { fileKind, screenFor, topKeys } from "./fileKind";

const TREE = `# a tree
name: drill_or_not
objective: maximize
parameters:
  p_oil: 0.4
tree:
  type: decision
  name: Drill
`;

const MODEL = `name: project_cost
inputs:
  labour: {type: normal, mean: 1, std: 1}
outputs:
  total: labour
`;

describe("file kind", () => {
  it("reads the top level keys only", () => {
    expect(topKeys(TREE)).toEqual(["name", "objective", "parameters", "tree"]);
    expect(topKeys('"tree":\n  type: decision\n# inputs:\n')).toEqual(["tree"]);
  });

  it("tells a tree from a model, a diagram and a schedule", () => {
    expect(fileKind(TREE)).toBe("tree");
    expect(fileKind(MODEL)).toBe("model");
    expect(fileKind("name: x\noutputs:\n  a: 1\n")).toBe("model");
    expect(fileKind("name: x\nnodes:\n  - a\n")).toBe("diagram");
    expect(fileKind("name: x\ntasks:\n  - a\n")).toBe("schedule");
  });

  it("does not take a nested key for a top level one", () => {
    expect(fileKind("name: x\noutputs:\n  tree: 1\n")).toBe("model");
    expect(fileKind("name: m\ninputs:\n  tasks: {type: normal}\n")).toBe("model");
  });

  it("has no kind when none or more than one matches", () => {
    expect(fileKind("name: x\n")).toBeUndefined();
    expect(fileKind("tree:\n  a: 1\ninputs:\n  b: 1\n")).toBeUndefined();
    expect(fileKind("")).toBeUndefined();
  });
});

describe("screens for the text", () => {
  it("shows the tree screens for a tree and the model screens otherwise", () => {
    expect(screenFor(TREE, "model")).toBe("tree");
    expect(screenFor(MODEL, "tree")).toBe("model");
    expect(screenFor("name: x\ntasks:\n  - a\n", "tree")).toBe("model");
  });

  it("keeps the screens while the kind cannot be told", () => {
    expect(screenFor("name: drill\ntre", "tree")).toBe("tree");
    expect(screenFor("name: drill\ntre", "model")).toBe("model");
    expect(screenFor(undefined, "tree")).toBe("tree");
  });

  it("goes back to the model screens for an empty text", () => {
    expect(screenFor("  \n", "tree")).toBe("model");
  });
});
