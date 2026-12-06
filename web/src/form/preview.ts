// The preview of one distribution input: why it cannot be drawn yet, from the catalog's rules,
// or the engine's answer (preview_distribution) as one line of numbers and a text alternative.
//
// Requests wait until typing pauses, and when they overlap only the answer to the latest one
// is shown, so a slow answer never overwrites a newer one.

import { number } from "../format";
import { latest } from "../latest";
import { TRUNCATION, type CatalogParameter, type CatalogType } from "./document";

/** How long typing must pause before a preview is asked for, in milliseconds. */
export const PREVIEW_PAUSE = 250;

/** The engine's preview_distribution answer. */
export interface PreviewAnswer {
  type: string;
  mean: number | null;
  std: number | null;
  p5: number;
  p50: number;
  p95: number;
  support: { lower: number | null; upper: number | null };
  infinite: Partial<Record<"mean" | "std", "inf" | "-inf">>;
  svg: string;
}

/** Why a distribution cannot be drawn, and the field that causes it, if one does. */
export interface Problem {
  message: string;
  field?: string | undefined;
}

function isNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function boundProblem(p: CatalogParameter, value: number, what = p.name): string | undefined {
  const b = p.bounds ?? {};
  if (b.exclusive_minimum !== undefined && !(value > b.exclusive_minimum)) {
    return `${what} must be greater than ${b.exclusive_minimum}.`;
  }
  if (b.minimum !== undefined && value < b.minimum) {
    return `${what} must be at least ${b.minimum}.`;
  }
  if (b.maximum !== undefined && value > b.maximum) {
    return `${what} must be at most ${b.maximum}.`;
  }
  return undefined;
}

function parameterProblem(p: CatalogParameter, value: unknown): string | undefined {
  if (p.kind === "list") {
    if (!Array.isArray(value) || !value.every(isNumber)) {
      return `${p.name} must be numbers separated by commas.`;
    }
    const b = p.bounds ?? {};
    if (b.min_items !== undefined && value.length < b.min_items) {
      return `${p.name} needs at least ${b.min_items} value${b.min_items === 1 ? "" : "s"}.`;
    }
    if (b.max_items !== undefined && value.length > b.max_items) {
      return `${p.name} takes at most ${b.max_items} values.`;
    }
    for (const item of value) {
      const problem = boundProblem(p, item, `each of ${p.name}`);
      if (problem) return problem;
    }
    return undefined;
  }
  if (!isNumber(value)) return `${p.name} must be a number.`;
  if (p.kind === "integer" && !Number.isInteger(value)) return `${p.name} must be a whole number.`;
  return boundProblem(p, value);
}

const WORDS: Record<string, string> = {
  "<": "less than",
  "<=": "at most",
};

/** The first broken rule of the form `a < b` or `a <= b <= c`, of the parameters given. */
function ruleProblem(rule: string, value: Record<string, unknown>): Problem | undefined {
  const parts = rule.trim().split(/\s+/);
  if (parts.length < 3 || parts.length % 2 === 0) return undefined;
  for (let i = 1; i < parts.length; i += 2) {
    if (!((parts[i] ?? "") in WORDS)) return undefined;
  }
  for (let i = 0; i + 2 < parts.length; i += 2) {
    const [a = "", op = "", b = ""] = parts.slice(i, i + 3);
    const x = value[a];
    const y = value[b];
    if (!isNumber(x) || !isNumber(y)) continue;
    if (op === "<" ? !(x < y) : !(x <= y)) {
      return { message: `${a} must be ${WORDS[op] ?? op} ${b}.`, field: a };
    }
  }
  return undefined;
}

/** Why the distribution `value` of `type` cannot be drawn yet, as far as the catalog tells;
 * undefined when the engine should be asked. */
export function previewProblem(
  type: CatalogType,
  value: Record<string, unknown>,
): Problem | undefined {
  const missing = type.parameters.filter((p) => p.required && value[p.name] === undefined);
  if (missing.length) {
    const names = missing.map((p) => p.name);
    const list =
      names.length === 1
        ? names[0]
        : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1] ?? ""}`;
    return { message: `Enter ${list} to see the distribution.`, field: names[0] };
  }
  for (const p of type.parameters) {
    if (value[p.name] === undefined) continue;
    const message = parameterProblem(p, value[p.name]);
    if (message) return { message, field: p.name };
  }
  if (type.truncation) {
    for (const name of TRUNCATION) {
      if (value[name] !== undefined && !isNumber(value[name])) {
        return { message: `${name} must be a number.`, field: name };
      }
    }
    const { lower, upper } = value;
    if (isNumber(lower) && isNumber(upper) && !(lower < upper)) {
      return { message: "lower must be less than upper.", field: "lower" };
    }
  }
  for (const rule of type.rules) {
    const problem = ruleProblem(rule, value);
    if (problem) return problem;
  }
  return undefined;
}

/** A number of the answer as a person reads it, "infinite" where it is. */
function shown(answer: PreviewAnswer, key: "mean" | "std"): string {
  const sign = answer.infinite[key];
  if (sign) return sign === "inf" ? "infinite" : "minus infinite";
  return number(answer[key]);
}

/** The line of numbers under the chart. */
export function previewNumbers(answer: PreviewAnswer): [label: string, text: string][] {
  return [
    ["mean", shown(answer, "mean")],
    ["std", shown(answer, "std")],
    ["P5", number(answer.p5)],
    ["P50", number(answer.p50)],
    ["P95", number(answer.p95)],
  ];
}

/** The parameter an engine message is about, such as `std` in "std must be > 0". */
export function messageField(message: string): string | undefined {
  return /^(?:invalid parameters for '\w+': )?(\w+) must\b/.exec(message)?.[1];
}

/** The chart's text alternative, built from the numbers. */
export function previewText(typeName: string, answer: PreviewAnswer, discrete: boolean): string {
  const { lower, upper } = answer.support;
  const range =
    lower === null && upper === null
      ? "unbounded"
      : `from ${lower === null ? "minus infinity" : number(lower)} to ${
          upper === null ? "infinity" : number(upper)
        }`;
  const shape = discrete ? "Probabilities of the values" : "Density curve";
  const [mean, std, p5, p50, p95] = previewNumbers(answer).map(([, text]) => text);
  return (
    `${shape} of the ${typeName} distribution, ${range}: mean ${mean ?? ""}, ` +
    `standard deviation ${std ?? ""}, 5th percentile ${p5 ?? ""}, median ${p50 ?? ""}, ` +
    `95th percentile ${p95 ?? ""}.`
  );
}

export type PreviewState =
  | { state: "waiting" }
  | { state: "ready"; answer: PreviewAnswer }
  | { state: "failed"; message: string };

export interface Previewer<V> {
  /** Asks for a preview of `value` once requests pause for the delay. */
  request(value: V): void;
  /** Drops the waiting request and every answer still to come. */
  cancel(): void;
}

/** Preview requests: each waits `delay` ms for a newer one, and only the answer to the latest
 * request is shown. */
export function previewer<V>(
  fetch: (value: V) => Promise<PreviewAnswer>,
  show: (state: PreviewState, value: V) => void,
  delay: number = PREVIEW_PAUSE,
): Previewer<V> {
  const requests = latest();
  let timer: ReturnType<typeof setTimeout> | undefined;
  return {
    request(value) {
      clearTimeout(timer);
      const isLatest = requests.start();
      timer = setTimeout(() => {
        fetch(value).then(
          (answer) => {
            if (isLatest()) show({ state: "ready", answer }, value);
          },
          (error: unknown) => {
            if (isLatest()) {
              const message = error instanceof Error ? error.message : String(error);
              show({ state: "failed", message }, value);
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
