// The state of the schedule screens, apart from React so it can be tested alone: the plan of
// the latest valid text (the engine's `schedule` and its plan chart), kept on screen while the
// text is not valid, and what the simulation of a schedule gives.

import { EngineError, type CommandDocument } from "./engine/engine";
import { number } from "./format";
import { lineOf } from "./validation";

/** One task of the plan: its baseline times in working days from the start. */
export interface PlanRow {
  task: string;
  /** the task's label, such as its name in an imported plan; empty when it has none */
  label: string;
  duration: number;
  earlyStart: number;
  earlyFinish: number;
  lateStart: number;
  lateFinish: number;
  totalFloat: number;
  critical: boolean;
  /** the calendar dates of the start and the finish, when the schedule has a start date */
  startDate: string | undefined;
  finishDate: string | undefined;
}

/** A schedule's plan without uncertainty: `schedule` and the `plan` chart of one text. */
export interface Plan {
  /** the text the plan is of */
  text: string;
  name: string;
  /** project duration, working days */
  duration: number;
  /** the finish date, when the schedule has a start date */
  finishDate: string | undefined;
  /** the baseline cost, risks left out */
  cost: number;
  criticalTasks: string[];
  rows: PlanRow[];
  /** the bar chart of the plan, SVG */
  chart: string;
}

export type PlanCheck =
  | { state: "checking" }
  | { state: "valid" }
  | { state: "invalid"; type: string; message: string; line: number | undefined };

export interface PlanState {
  check: PlanCheck;
  /** whether the text changed since that answer */
  pending: boolean;
  /** the last plan of a valid text; kept while the text is not valid */
  plan: Plan | undefined;
  /** how many answers the engine gave: a new answer, valid or not, adds one */
  answers: number;
}

export const PLAN_START: PlanState = {
  check: { state: "checking" },
  pending: true,
  plan: undefined,
  answers: 0,
};

export type PlanAction =
  { type: "edited" } | { type: "planned"; plan: Plan } | { type: "failed"; error: unknown };

export function planReducer(state: PlanState, action: PlanAction): PlanState {
  switch (action.type) {
    case "edited":
      return state.pending ? state : { ...state, pending: true };
    case "planned":
      return {
        check: { state: "valid" },
        pending: false,
        plan: action.plan,
        answers: state.answers + 1,
      };
    case "failed":
      return {
        check: failure(action.error),
        pending: false,
        plan: state.plan,
        answers: state.answers + 1,
      };
  }
}

function failure(error: unknown): PlanCheck {
  const type = error instanceof EngineError ? error.type : "Error";
  const message = error instanceof Error ? error.message : String(error);
  return { state: "invalid", type, message, line: lineOf(message) };
}

function text(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function optionalText(value: unknown): string | undefined {
  return typeof value === "string" && value !== "" ? value : undefined;
}

function numeric(value: unknown): number {
  return typeof value === "number" ? value : NaN;
}

function records(value: unknown): Record<string, unknown>[] {
  return Array.isArray(value) ? (value as Record<string, unknown>[]) : [];
}

/** The plan from the documents of `schedule` (without simulating) and of the `plan` chart. */
export function planOf(planText: string, schedule: CommandDocument, chart: CommandDocument): Plan {
  const baseline = (schedule.baseline ?? {}) as Record<string, unknown>;
  // the chart's numbers carry the dates of each task, when there is a start date
  const dates = new Map(records(chart.data).map((row) => [text(row.task), row]));
  return {
    text: planText,
    name: text(schedule.name),
    duration: numeric(baseline.duration),
    finishDate: optionalText(baseline.finish_date),
    cost: numeric(baseline.cost),
    criticalTasks: Array.isArray(baseline.critical_tasks)
      ? (baseline.critical_tasks as unknown[]).map(text)
      : [],
    rows: records(baseline.table).map((row) => {
      const task = text(row.task);
      const dated = dates.get(task);
      return {
        task,
        label: text(row.label),
        duration: numeric(row.duration),
        earlyStart: numeric(row.early_start),
        earlyFinish: numeric(row.early_finish),
        lateStart: numeric(row.late_start),
        lateFinish: numeric(row.late_finish),
        totalFloat: numeric(row.total_float),
        critical: row.critical === true,
        startDate: optionalText(dated?.start_date),
        finishDate: optionalText(dated?.finish_date),
      };
    }),
    chart: text(chart.svg),
  };
}

function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

/** The project duration with the finish date when there is one. */
export function durationText(plan: Plan): string {
  const days = `${number(plan.duration)} working days`;
  return plan.finishDate ? `${days}, finish ${plan.finishDate}` : days;
}

/** The status line under the schedule editor. */
export function planStatusText(state: PlanState): string {
  const { check, plan } = state;
  switch (check.state) {
    case "checking":
      return "Checking the schedule…";
    case "valid":
      if (!plan) return "Checking the schedule…";
      return (
        `Valid schedule ${plan.name}: ${plural(plan.rows.length, "task")}, ` +
        `${plural(plan.criticalTasks.length, "critical task")}.`
      );
    case "invalid":
      return (
        `Not valid. ${check.type}: ${check.message}` +
        (plan
          ? `${/[.!?]$/.test(check.message) ? "" : "."} The plan shown is of the last valid text.`
          : "")
      );
  }
}

/** One line with the headline numbers, such as under the editor. */
export function planHeadline(plan: Plan): string {
  return (
    `Plan of ${plan.name} without uncertainty: ${durationText(plan)}. ` +
    `Critical path: ${plan.criticalTasks.join(", ") || "none"}.`
  );
}

/** A schedule's file name for downloads: its name and what the file is. */
export function scheduleFileName(name: string | undefined, what: string, extension: string) {
  const part = (name ?? "").replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^[-.]+|-+$/g, "");
  return `${part || "schedule"}-${what}.${extension}`;
}

// -- the simulation --------------------------------------------------------------------------

/** One task of a simulation: how often it is critical and how it moves the finish. */
export interface TaskRisk {
  task: string;
  label: string;
  meanDuration: number;
  /** share of samples in which the task is critical */
  criticality: number;
  /** criticality times the correlation of its duration with the project's; NaN without one */
  cruciality: number;
  finishP50: number;
  finishP80: number;
}

/** What `schedule` with `simulate` gives. */
export interface Simulated {
  /** the text that was simulated */
  text: string;
  name: string;
  n: number;
  seed: number | undefined;
  /** the percentiles of the project duration, working days, by key (p10, p50, p80, p90) */
  durations: Record<string, number>;
  /** the finish dates of the same percentiles, when the schedule has a start date */
  finishDates: Record<string, string> | undefined;
  /** the probability of finishing within the baseline duration */
  baselineProbability: number;
  baselineDuration: number;
  tasks: TaskRisk[];
}

export function simulatedOf(simulatedText: string, document: CommandDocument): Simulated {
  const simulation = (document.simulation ?? {}) as Record<string, unknown>;
  const run = (simulation.run ?? {}) as Record<string, unknown>;
  const baseline = (document.baseline ?? {}) as Record<string, unknown>;
  const durations: Record<string, number> = {};
  for (const [key, value] of Object.entries(
    (simulation.duration ?? {}) as Record<string, unknown>,
  )) {
    durations[key] = numeric(value);
  }
  const dates = simulation.finish_dates as Record<string, unknown> | null | undefined;
  const finishDates: Record<string, string> | undefined = dates
    ? Object.fromEntries(Object.entries(dates).map(([key, value]) => [key, text(value)]))
    : undefined;
  return {
    text: simulatedText,
    name: text(document.name),
    n: numeric(run.n),
    seed: typeof run.seed === "number" ? run.seed : undefined,
    durations,
    finishDates,
    baselineProbability: numeric(simulation.baseline_probability),
    baselineDuration: numeric(baseline.duration),
    tasks: records(simulation.tasks).map((row) => ({
      task: text(row.task),
      label: text(row.label),
      meanDuration: numeric(row.mean_duration),
      criticality: numeric(row.criticality),
      cruciality: typeof row.cruciality === "number" ? row.cruciality : NaN,
      finishP50: numeric(row.finish_p50),
      finishP80: numeric(row.finish_p80),
    })),
  };
}

/** The percentile keys of the duration in order, such as p10, p50, p80, p90. */
export function percentileKeys(simulated: Simulated): string[] {
  return Object.keys(simulated.durations).sort((a, b) => Number(a.slice(1)) - Number(b.slice(1)));
}

/** The tasks by how often they are critical, most often first, ties in the engine's order. */
export function byCriticality(tasks: readonly TaskRisk[]): TaskRisk[] {
  return [...tasks].sort((a, b) => b.criticality - a.criticality);
}

/** A share as a percentage with one decimal, such as 78.3 %. */
export function share(value: number): string {
  if (!Number.isFinite(value)) return "n/a";
  return `${(value * 100).toFixed(1)} %`;
}

/** One sentence on the chance of finishing within the baseline. */
export function baselineSentence(simulated: Simulated): string {
  return (
    `The chance of finishing within the plan's ${number(simulated.baselineDuration)} working ` +
    `days is ${share(simulated.baselineProbability)}.`
  );
}

/**
 * Why the cost section has no distribution to show, or undefined when it has one: the
 * schedule has no cost at all, or a cost that is the same in every sample.
 */
export function whyNoCost(cost: Record<string, unknown> | undefined): string | undefined {
  if (!cost) return "The simulation has no cost column.";
  const std = numeric(cost.std);
  const mean = numeric(cost.mean);
  if (std === 0 && mean === 0) {
    return (
      "This schedule has no costs: no task has a fixed or daily cost and no risk has a cost, " +
      "so every sample costs 0. Add a cost to a task or a risk to see its distribution."
    );
  }
  if (std === 0) {
    return (
      `The cost is ${number(mean)} in every sample: no cost depends on an uncertain duration, ` +
      "parameter or risk, so it has no distribution."
    );
  }
  return undefined;
}
