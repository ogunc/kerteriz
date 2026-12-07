// The run logic of the simulation screen, apart from React so it can be tested alone.

import type { CommandDocument } from "./engine/engine";
import type { Checked } from "./screen/useValidation";

export const METHODS = [
  { value: "lhs", label: "Latin hypercube" },
  { value: "mc", label: "Monte Carlo" },
] as const;

export type Method = (typeof METHODS)[number]["value"];

/** The run controls as typed: text fields stay text until a run. */
export interface RunSettings {
  samples: string;
  method: Method;
  /** empty for a new seed each run */
  seed: string;
  /** probability questions such as `total > 200`; empty ones are left out */
  questions: string[];
}

export const DEFAULT_SETTINGS: RunSettings = {
  samples: "10000",
  method: "lhs",
  seed: "",
  questions: [],
};

/** The `simulate` arguments the settings give, apart from the model itself. */
export interface RunArgs {
  n: number;
  method: Method;
  seed?: number;
  probability: string[];
}

export type Parsed = { ok: true; args: RunArgs } | { ok: false; problem: string };

const WHOLE = /^\d+$/;

export function parseSettings(settings: RunSettings): Parsed {
  const samples = settings.samples.trim();
  if (!WHOLE.test(samples) || Number(samples) < 1 || !Number.isSafeInteger(Number(samples))) {
    return { ok: false, problem: "Samples must be a whole number of at least 1." };
  }
  const seed = settings.seed.trim();
  if (seed !== "" && (!WHOLE.test(seed) || !Number.isSafeInteger(Number(seed)))) {
    return { ok: false, problem: "Seed must be empty or a whole number of at least 0." };
  }
  const args: RunArgs = {
    n: Number(samples),
    method: settings.method,
    probability: settings.questions.map((q) => q.trim()).filter((q) => q !== ""),
  };
  if (seed !== "") args.seed = Number(seed);
  return { ok: true, args };
}

/** A finished run: the `simulate` document and how long it took, chart not included. */
export interface RunResult {
  document: CommandDocument;
  seconds: number;
  /** the model text that was run, for its download */
  text?: string;
}

export interface RunError {
  type: string;
  message: string;
}

export type RunState =
  | { phase: "idle" }
  | { phase: "running"; id: number; started: number }
  | { phase: "done"; id: number; result: RunResult }
  | { phase: "failed"; id: number; error: RunError }
  | { phase: "stopped"; id: number };

export type RunAction =
  | { type: "start"; id: number; at: number }
  | { type: "finish"; id: number; result: RunResult }
  | { type: "fail"; id: number; error: RunError }
  | { type: "stop" };

export const IDLE: RunState = { phase: "idle" };

/**
 * One run at a time. An answer counts only for the run in progress with its id: the answer
 * of a stopped run (its engine is gone) or of an older run is ignored.
 */
export function runReducer(state: RunState, action: RunAction): RunState {
  switch (action.type) {
    case "start":
      if (state.phase === "running") return state;
      return { phase: "running", id: action.id, started: action.at };
    case "finish":
      if (state.phase !== "running" || state.id !== action.id) return state;
      return { phase: "done", id: action.id, result: action.result };
    case "fail":
      if (state.phase !== "running" || state.id !== action.id) return state;
      return { phase: "failed", id: action.id, error: action.error };
    case "stop":
      if (state.phase !== "running") return state;
      return { phase: "stopped", id: state.id };
  }
}

/** Why Run cannot start now, or undefined when it can. */
export function blockedBecause(
  ready: boolean,
  checked: Checked,
  state: RunState,
  parsed: Parsed,
): string | undefined {
  if (state.phase === "running") return "A run is in progress.";
  if (!ready) return "The engine is loading.";
  if (checked.pending || checked.validation.state === "checking") {
    return "The model is being checked.";
  }
  if (checked.validation.state === "invalid") return "The model is not valid; see above.";
  if (!parsed.ok) return parsed.problem;
  return undefined;
}

/** Seconds since `started`, for the running line. */
export function elapsed(started: number, now: number): string {
  return `${Math.max(0, (now - started) / 1000).toFixed(1)} s`;
}
