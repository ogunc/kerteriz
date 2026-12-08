import { describe, expect, it } from "vitest";
import { EngineError, type CommandDocument } from "./engine/engine";
import {
  eventValuesOf,
  headline,
  informationNote,
  solvedOf,
  TREE_START,
  treeFileName,
  treeReducer,
  treeStatusText,
  whyNoEventValues,
  type Solved,
} from "./tree";

function doc(fields: Record<string, unknown>): CommandDocument {
  return { command: "solve", warnings: [], ...fields };
}

const SOLVE = doc({
  name: "drill_or_not",
  objective: "maximize",
  value: 39.200000016819,
  policy: [
    { path: "Test", node: "Test", choice: "seismic_test", value: 39.2, probability: 1 },
    { path: "Test/no_test/Drill", node: "Drill", choice: "drill", value: 30, probability: 0 },
  ],
  nodes: [
    { path: "Test", name: "Test", type: "decision" },
    { path: "Test/seismic_test/Test result", name: "Test result", type: "chance" },
    { path: "a", name: "Oil", type: "chance" },
    { path: "b", name: "Oil", type: "chance" },
    { path: "c", name: "c", type: "end" },
    { path: "d", name: "d", type: "end" },
  ],
});

function solved(text = "tree: 1"): Solved {
  return solvedOf(text, SOLVE, doc({ svg: "<svg>tree</svg>" }), doc({ svg: "<svg>rp</svg>" }));
}

describe("a solved tree", () => {
  it("reads the numbers, the policy, the events and the charts", () => {
    const s = solved();
    expect(s.value).toBe(39.200000016819);
    expect(s.policy.map((r) => r.choice)).toEqual(["seismic_test", "drill"]);
    expect(s.events).toEqual(["Test result", "Oil"]);
    expect(s.counts).toEqual({ decision: 1, chance: 3, end: 2 });
    expect(s.drawing).toBe("<svg>tree</svg>");
    expect(s.riskProfile).toBe("<svg>rp</svg>");
  });

  it("gives the headline as the command line rounds it", () => {
    expect(headline(solved())).toBe(
      "Best strategy of drill_or_not: expected value 39.2. Best choice at Test: seismic_test.",
    );
  });

  it("says why there are no event values without a chance node", () => {
    expect(whyNoEventValues(solved())).toBeUndefined();
    const none = solvedOf(
      "",
      doc({
        ...SOLVE,
        nodes: [
          { name: "D", type: "decision" },
          { name: "e", type: "end" },
        ],
      }),
      doc({}),
      doc({}),
    );
    expect(whyNoEventValues(none)).toMatch(/no chance node/);
  });

  it("notes that information is worth nothing without a decision", () => {
    expect(informationNote(solved())).toBeUndefined();
    const chanceOnly = solvedOf(
      "",
      doc({ ...SOLVE, policy: [], nodes: [{ name: "C", type: "chance" }] }),
      doc({}),
      doc({}),
    );
    expect(informationNote(chanceOnly)).toMatch(/no decision node/);
    expect(headline(chanceOnly)).toMatch(/has no decision node/);
  });

  it("names its downloads after the tree", () => {
    expect(treeFileName(solved(), "tree", "svg")).toBe("drill_or_not-tree.svg");
    expect(treeFileName(undefined, "report", "html")).toBe("tree-report.html");
  });
});

describe("the tree state", () => {
  it("starts checking, then shows the solved tree", () => {
    expect(treeStatusText(TREE_START)).toBe("Checking the tree…");
    const state = treeReducer(TREE_START, { type: "solved", solved: solved() });
    expect(state.pending).toBe(false);
    expect(treeStatusText(state)).toBe(
      "Valid tree drill_or_not: 1 decision node, 3 chance nodes, 2 end points.",
    );
  });

  it("keeps the last solved tree while the text is not valid", () => {
    const valid = treeReducer(TREE_START, { type: "solved", solved: solved("good") });
    const edited = treeReducer(valid, { type: "edited" });
    expect(edited.pending).toBe(true);
    expect(edited.solved?.text).toBe("good");
    const message = "Test/no_test/Drill/drill/Oil: probabilities sum to 0.5, not 1";
    const broken = treeReducer(edited, {
      type: "failed",
      error: new EngineError("TreeError", message),
    });
    expect(broken.check).toEqual({ state: "invalid", type: "TreeError", message, line: undefined });
    expect(broken.solved?.text).toBe("good");
    expect(treeStatusText(broken)).toBe(
      `Not valid. TreeError: ${message}. The solution shown is of the last valid text.`,
    );
    const repaired = treeReducer(broken, { type: "solved", solved: solved("fixed") });
    expect(repaired.check.state).toBe("valid");
    expect(repaired.solved?.text).toBe("fixed");
    expect(repaired.answers).toBe(3);
  });

  it("finds the line a YAML error names, and has nothing to keep before a first solve", () => {
    const state = treeReducer(TREE_START, {
      type: "failed",
      error: new EngineError("YAMLError", "content: invalid YAML (line 7): bad"),
    });
    expect(state.check).toMatchObject({ state: "invalid", line: 7 });
    expect(state.solved).toBeUndefined();
    expect(treeStatusText(state)).toBe("Not valid. YAMLError: content: invalid YAML (line 7): bad");
  });

  it("is not marked pending twice and starts again on reset", () => {
    const edited = treeReducer(TREE_START, { type: "edited" });
    expect(edited).toBe(TREE_START);
    const valid = treeReducer(TREE_START, { type: "solved", solved: solved() });
    expect(treeReducer(valid, { type: "reset" })).toBe(TREE_START);
  });
});

describe("value of information and control", () => {
  it("reads both from the solve document", () => {
    const values = eventValuesOf(
      doc({
        information: { event: "Oil", value_with: 95.52, value_without: 39.2, difference: 56.32 },
        control: {
          event: "Oil",
          value_with: 180,
          value_without: 39.2,
          difference: 140.8,
          best_outcome: "oil",
          outcomes: [
            { outcome: "oil", probability: 0.4, value: 180 },
            { outcome: "dry", probability: 0.6, value: 0 },
          ],
        },
      }),
    );
    expect(values?.information.difference).toBe(56.32);
    expect(values?.control).toEqual({ with: 180, without: 39.2, difference: 140.8, best: "oil" });
    expect(values?.outcomes.map((o) => o.outcome)).toEqual(["oil", "dry"]);
    expect(eventValuesOf(doc({}))).toBeUndefined();
  });
});
