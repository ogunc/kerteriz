// The state of the decision tree screen: the engine's answer to the latest text, and the last
// tree that solved, which stays on screen while the text is not valid.

import { EngineError, type CommandDocument } from "./engine/engine";
import { number } from "./format";
import { lineOf } from "./validation";

/** One row of the policy: what to choose at a decision node. */
export interface PolicyRow {
  path: string;
  node: string;
  choice: string;
  value: number;
  /** probability of reaching the node under the policy */
  probability: number;
}

export interface TreeCounts {
  decision: number;
  chance: number;
  end: number;
}

/** A solved tree: the numbers of `solve` and the engine's two charts. */
export interface Solved {
  /** the text that was solved */
  text: string;
  name: string;
  objective: string;
  value: number;
  policy: PolicyRow[];
  /** the names of the chance events, each once, in tree order */
  events: string[];
  counts: TreeCounts;
  /** the drawing of the solved tree and the risk profile, SVG */
  drawing: string;
  riskProfile: string;
}

export type TreeCheck =
  | { state: "checking" }
  | { state: "valid" }
  | { state: "invalid"; type: string; message: string; line: number | undefined };

export interface TreeState {
  check: TreeCheck;
  /** whether the text changed since that answer */
  pending: boolean;
  /** the last tree that solved; kept while the text is not valid */
  solved: Solved | undefined;
  /** how many answers the engine gave: a new answer, valid or not, adds one */
  answers: number;
}

export const TREE_START: TreeState = {
  check: { state: "checking" },
  pending: true,
  solved: undefined,
  answers: 0,
};

export type TreeAction =
  | { type: "edited" }
  | { type: "solved"; solved: Solved }
  | { type: "failed"; error: unknown }
  | { type: "reset" };

export function treeReducer(state: TreeState, action: TreeAction): TreeState {
  switch (action.type) {
    case "edited":
      return state.pending ? state : { ...state, pending: true };
    case "solved":
      return {
        check: { state: "valid" },
        pending: false,
        solved: action.solved,
        answers: state.answers + 1,
      };
    case "failed":
      return {
        check: failure(action.error),
        pending: false,
        solved: state.solved,
        answers: state.answers + 1,
      };
    case "reset":
      return TREE_START;
  }
}

function failure(error: unknown): TreeCheck {
  const type = error instanceof EngineError ? error.type : "Error";
  const message = error instanceof Error ? error.message : String(error);
  return { state: "invalid", type, message, line: lineOf(message) };
}

function text(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function numeric(value: unknown): number {
  return typeof value === "number" ? value : NaN;
}

function records(value: unknown): Record<string, unknown>[] {
  return Array.isArray(value) ? (value as Record<string, unknown>[]) : [];
}

/** A solved tree from the documents of `solve` and of the two `chart` commands. */
export function solvedOf(
  solvedText: string,
  solve: CommandDocument,
  drawing: CommandDocument,
  riskProfile: CommandDocument,
): Solved {
  const nodes = records(solve.nodes);
  const counts: TreeCounts = { decision: 0, chance: 0, end: 0 };
  const events: string[] = [];
  for (const node of nodes) {
    const type = text(node.type);
    if (type === "decision" || type === "chance" || type === "end") counts[type] += 1;
    const name = text(node.name);
    if (type === "chance" && !events.includes(name)) events.push(name);
  }
  return {
    text: solvedText,
    name: text(solve.name),
    objective: text(solve.objective),
    value: numeric(solve.value),
    policy: records(solve.policy).map((row) => ({
      path: text(row.path),
      node: text(row.node),
      choice: text(row.choice),
      value: numeric(row.value),
      probability: numeric(row.probability),
    })),
    events,
    counts,
    drawing: text(drawing.svg),
    riskProfile: text(riskProfile.svg),
  };
}

function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

/** The status line under the tree editor. */
export function treeStatusText(state: TreeState): string {
  const { check, solved } = state;
  switch (check.state) {
    case "checking":
      return "Checking the tree…";
    case "valid": {
      if (!solved) return "Checking the tree…";
      const { decision, chance, end } = solved.counts;
      return (
        `Valid tree ${solved.name}: ${plural(decision, "decision node")}, ` +
        `${plural(chance, "chance node")}, ${plural(end, "end point")}.`
      );
    }
    case "invalid":
      return (
        `Not valid. ${check.type}: ${check.message}` +
        (solved
          ? `${/[.!?]$/.test(check.message) ? "" : "."} The solution shown is of the last valid text.`
          : "")
      );
  }
}

/** The chosen branch at the root: the first decision of the best strategy. */
export function firstChoice(solved: Solved): PolicyRow | undefined {
  return solved.policy[0];
}

/** One line with the headline numbers, such as under the editor. */
export function headline(solved: Solved): string {
  const first = firstChoice(solved);
  const what = solved.objective === "minimize" ? "lowest expected value" : "expected value";
  const choice =
    first === undefined
      ? "The tree has no decision node."
      : `Best choice at ${first.node}: ${first.choice}.`;
  return `Best strategy of ${solved.name}: ${what} ${number(solved.value)}. ${choice}`;
}

/**
 * Why value of information and control cannot be shown for a tree, or undefined when they
 * can: they value a chance event, so the tree needs a chance node.
 */
export function whyNoEventValues(solved: Solved): string | undefined {
  if (solved.events.length === 0) {
    return (
      "This tree has no chance node, so there is no uncertain event whose information or " +
      "control could be valued. Add a chance node to see them."
    );
  }
  return undefined;
}

/** A note on value of information when no decision can use it. */
export function informationNote(solved: Solved): string | undefined {
  if (solved.counts.decision === 0) {
    return "The tree has no decision node, so knowing an event first cannot change a choice: its information is worth 0.";
  }
  return undefined;
}

/** Value of information and of control of one event, from `solve` with both options. */
export interface EventValues {
  event: string;
  information: { with: number; without: number; difference: number };
  control: { with: number; without: number; difference: number; best: string };
  /** each outcome with its probability and the root value with the event fixed to it */
  outcomes: { outcome: string; probability: number; value: number }[];
}

export function eventValuesOf(document: CommandDocument): EventValues | undefined {
  const information = document.information as Record<string, unknown> | undefined;
  const control = document.control as Record<string, unknown> | undefined;
  if (!information || !control) return undefined;
  return {
    event: text(control.event),
    information: {
      with: numeric(information.value_with),
      without: numeric(information.value_without),
      difference: numeric(information.difference),
    },
    control: {
      with: numeric(control.value_with),
      without: numeric(control.value_without),
      difference: numeric(control.difference),
      best: text(control.best_outcome),
    },
    outcomes: records(control.outcomes).map((row) => ({
      outcome: text(row.outcome),
      probability: numeric(row.probability),
      value: numeric(row.value),
    })),
  };
}

/** A tree's file name part for downloads: its name, else "tree". */
export function treeFileName(solved: Solved | undefined, what: string, extension: string): string {
  const name = (solved?.name ?? "").replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^[-.]+|-+$/g, "");
  return `${name || "tree"}-${what}.${extension}`;
}
