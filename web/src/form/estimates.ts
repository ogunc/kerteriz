// An input from estimates: the fields of the estimate panel (percentiles with values, and
// optional hard limits), checked here before the engine is asked for the distributions that
// match them (estimate_input), and the engine's answer as cards.
//
// The estimates are not stored in the model: only the distribution chosen is.

import { latest } from "../latest";
import { parseNumber, type CatalogType } from "./document";
import type { PreviewAnswer } from "./preview";

/** How long typing must pause before the engine is asked, in milliseconds. */
export const ESTIMATE_PAUSE = 300;
export const MIN_ROWS = 2;
export const MAX_ROWS = 5;

export interface EstimateRow {
  percentile: string;
  value: string;
}

/** The panel's fields, as typed. */
export interface EstimateFields {
  rows: EstimateRow[];
  lower: string;
  upper: string;
}

export function startFields(): EstimateFields {
  return {
    rows: [
      { percentile: "10", value: "" },
      { percentile: "50", value: "" },
      { percentile: "90", value: "" },
    ],
    lower: "",
    upper: "",
  };
}

/** A field of the panel: `p0` and `v0` are the percentile and value of the first row. */
export type FieldKey = `p${number}` | `v${number}` | "lower" | "upper";

/** The arguments of the engine's estimate_input command. */
export interface EstimateRequest {
  points: [number, number][];
  lower?: number;
  upper?: number;
}

export type EstimateCheck =
  /** some fields break a rule: each message is shown at its field */
  | { state: "invalid"; problems: Partial<Record<FieldKey, string>> }
  /** a value is still empty */
  | { state: "incomplete" }
  | { state: "ready"; request: EstimateRequest };

function share(p: number): string {
  const n = 100 / p;
  if (Number.isInteger(n)) return `1 in ${n} cases is`;
  return `${p} in 100 cases are`;
}

/** A percentile in plain words, as the label of its value field. */
export function percentileWords(p: number): string {
  if (p === 50) return "Middle: half the cases are below this";
  if (p < 50) return `Low: only ${share(p)} below this`;
  return `High: only ${share(Math.round((100 - p) * 1e9) / 1e9)} above this`;
}

/** The label of a row's value field: its percentile in plain words when it is a valid one. */
export function valueLabel(row: EstimateRow): string {
  const p = parseNumber(row.percentile);
  if (typeof p === "number" && p > 0 && p < 100) return percentileWords(p);
  return "Value";
}

function limit(text: string): number | string | undefined {
  return parseNumber(text);
}

/** Checks the fields; when they are complete and valid, the request for the engine. */
export function checkFields(fields: EstimateFields): EstimateCheck {
  const problems: Partial<Record<FieldKey, string>> = {};
  const percentiles = fields.rows.map((row) => parseNumber(row.percentile));
  const values = fields.rows.map((row) => parseNumber(row.value));

  percentiles.forEach((p, i) => {
    if (p === undefined) problems[`p${i}`] = "Enter a percentile.";
    else if (typeof p !== "number") problems[`p${i}`] = "The percentile must be a number.";
    else if (!(p > 0 && p < 100)) problems[`p${i}`] = "The percentile must be between 0 and 100.";
  });
  for (let i = 1; i < percentiles.length; i++) {
    const [a, b] = [percentiles[i - 1], percentiles[i]];
    if (problems[`p${i}`] || typeof a !== "number" || typeof b !== "number") continue;
    if (!(b > a))
      problems[`p${i}`] = `The percentiles must increase down the rows: ${b} after ${a}.`;
  }
  values.forEach((v, i) => {
    if (v !== undefined && typeof v !== "number") {
      problems[`v${i}`] = "The value must be a number.";
    }
  });
  for (let i = 1; i < values.length; i++) {
    const [a, b] = [values[i - 1], values[i]];
    if (problems[`v${i}`] || typeof a !== "number" || typeof b !== "number") continue;
    if (!(b > a)) {
      problems[`v${i}`] = `The values must increase with the percentile: ${b} is not above ${a}.`;
    }
  }

  const numbers = values.filter((v): v is number => typeof v === "number");
  const smallest = numbers.length ? Math.min(...numbers) : undefined;
  const largest = numbers.length ? Math.max(...numbers) : undefined;
  const lower = limit(fields.lower);
  const upper = limit(fields.upper);
  if (lower !== undefined && typeof lower !== "number") {
    problems.lower = "The limit must be a number.";
  } else if (typeof lower === "number" && smallest !== undefined && !(lower < smallest)) {
    problems.lower = `The values cannot be below ${lower}, but ${smallest} is.`;
  }
  if (upper !== undefined && typeof upper !== "number") {
    problems.upper = "The limit must be a number.";
  } else if (typeof upper === "number" && largest !== undefined && !(upper > largest)) {
    problems.upper = `The values cannot be above ${upper}, but ${largest} is.`;
  } else if (typeof lower === "number" && typeof upper === "number" && !(lower < upper)) {
    problems.upper = "This limit must be above the lower one.";
  }

  if (Object.keys(problems).length) return { state: "invalid", problems };
  if (values.some((v) => v === undefined)) return { state: "incomplete" };
  const request: EstimateRequest = {
    points: fields.rows.map((_, i) => [percentiles[i] as number, values[i] as number]),
  };
  if (typeof lower === "number") request.lower = lower;
  if (typeof upper === "number") request.upper = upper;
  return { state: "ready", request };
}

/** The field an engine message is about, when it names a limit. */
export function messageField(message: string): FieldKey | undefined {
  const named = /^(lower|upper)\b/.exec(message)?.[1];
  return named === "lower" || named === "upper" ? named : undefined;
}

/** A family the engine offers, as a match or a close match. */
export interface Offered {
  family: string;
  parameters: number;
  distribution: Record<string, unknown>;
  achieved: number[];
  miss: number;
  preview: PreviewAnswer;
}

/** The engine's estimate_input answer. */
export interface EstimateAnswer {
  points: { percentile: number; value: number }[];
  lower: number | null;
  upper: number | null;
  tolerance: number;
  /** the largest miss of a close match, as a fraction of the spread */
  close_tolerance?: number;
  matches: Offered[];
  /** families that miss by more than the tolerance but at most the close tolerance */
  close?: Offered[];
  not_offered: {
    family: string;
    parameters: number;
    kind: "points" | "limits" | "no_match" | "infeasible";
    reason: string;
    achieved?: number[];
    miss?: number;
  }[];
}

/** One matching distribution as the panel shows it. */
export interface Card {
  family: string;
  name: string;
  description: string;
  distribution: Record<string, unknown>;
  preview: PreviewAnswer;
  miss: number;
  /** a close match: it misses by more than the tolerance, at most the close tolerance */
  close: boolean;
  /** the requested and the achieved value at each percentile */
  rows: { percentile: number; wanted: number; achieved: number }[];
}

function nameOf(family: string, catalog: CatalogType[]): CatalogType | undefined {
  return catalog.find((t) => t.type === family);
}

/**
 * The matches as cards, in the engine's order (its order of preference), then the close
 * matches in theirs.
 */
export function cardsOf(answer: EstimateAnswer, catalog: CatalogType[]): Card[] {
  const offered = [
    ...answer.matches.map((m) => ({ m, close: false })),
    ...(answer.close ?? []).map((m) => ({ m, close: true })),
  ];
  return offered.map(({ m, close }) => {
    const type = nameOf(m.family, catalog);
    return {
      family: m.family,
      name: type?.name ?? m.family,
      description: type?.description ?? "",
      distribution: m.distribution,
      preview: m.preview,
      miss: m.miss,
      close,
      rows: answer.points.map((point, i) => ({
        percentile: point.percentile,
        wanted: point.value,
        achieved: m.achieved[i] ?? Number.NaN,
      })),
    };
  });
}

/** The status line over the cards: how many match, and how many come close. */
export function cardsStatus(cards: Card[]): string {
  const exact = cards.filter((c) => !c.close).length;
  const close = cards.length - exact;
  const closeText = `${close} close match${close === 1 ? "" : "es"}`;
  if (exact === 0 && close === 0) {
    return (
      "No distribution matches these estimates. Try wider limits, or check that the values " +
      "increase from low to high."
    );
  }
  if (exact === 0) {
    return `No distribution matches these estimates exactly; ${closeText}, the first comes closest.`;
  }
  const matches = `${exact} distribution${exact === 1 ? " matches" : "s match"}`;
  if (close === 0) return `${matches}; the first fits best.`;
  return `${matches}; the first fits best. After them, ${closeText}.`;
}

/** The families not offered, with their names and reasons. */
export function notOfferedOf(
  answer: EstimateAnswer,
  catalog: CatalogType[],
): { family: string; name: string; reason: string }[] {
  return answer.not_offered.map((n) => ({
    family: n.family,
    name: nameOf(n.family, catalog)?.name ?? n.family,
    reason: n.reason,
  }));
}

export type EstimateState =
  | { state: "waiting" }
  | { state: "ready"; answer: EstimateAnswer }
  | { state: "failed"; message: string };

export interface Estimator {
  request(request: EstimateRequest): void;
  cancel(): void;
}

/** Requests that wait `delay` ms for a newer one; only the answer to the latest is shown. */
export function estimator(
  fetch: (request: EstimateRequest) => Promise<EstimateAnswer>,
  show: (state: EstimateState, request: EstimateRequest) => void,
  delay: number = ESTIMATE_PAUSE,
): Estimator {
  const requests = latest();
  let timer: ReturnType<typeof setTimeout> | undefined;
  return {
    request(request) {
      clearTimeout(timer);
      const isLatest = requests.start();
      show({ state: "waiting" }, request);
      timer = setTimeout(() => {
        fetch(request).then(
          (answer) => {
            if (isLatest()) show({ state: "ready", answer }, request);
          },
          (error: unknown) => {
            if (isLatest()) {
              show(
                {
                  state: "failed",
                  message: error instanceof Error ? error.message : String(error),
                },
                request,
              );
            }
          },
        );
      }, delay);
    },
    cancel() {
      clearTimeout(timer);
      requests.cancel();
    },
  };
}
