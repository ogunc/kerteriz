// The logic of the Results tab's sections, apart from React so it can be tested alone: which
// sections are open, whether a section applies to the run, the summary columns, the target
// value and the sentences the sections show.

import { general, number } from "./format";

export const SECTIONS = [
  { key: "summary", title: "Summary" },
  { key: "distribution", title: "Distribution" },
  { key: "drivers", title: "Drivers" },
  { key: "relationship", title: "Relationship" },
  { key: "stability", title: "Stability" },
] as const;

export type SectionKey = (typeof SECTIONS)[number]["key"];

/** Which sections are open. A section loads what it shows only once it is opened. */
export type Opened = Record<SectionKey, boolean>;

/** A new run opens the summary and the distribution; the other sections wait to be opened. */
export const START_OPEN: Opened = {
  summary: true,
  distribution: true,
  drivers: false,
  relationship: false,
  stability: false,
};

export function toggleSection(opened: Opened, key: SectionKey): Opened {
  return { ...opened, [key]: !opened[key] };
}

/** What a section needs to know of the run. */
export interface RunShape {
  /** the sampled (uncertain) inputs */
  inputs: string[];
  outputs: string[];
  n: number;
}

/** Why a section does not apply to the run, or undefined when it does. */
export function whyNot(key: SectionKey, run: RunShape): string | undefined {
  const variables = run.inputs.length + run.outputs.length;
  switch (key) {
    case "summary":
    case "distribution":
      return variables === 0 ? "The run has no variable to show." : undefined;
    case "drivers":
      if (run.outputs.length === 0)
        return "The model has no output, so there is nothing to explain.";
      if (run.inputs.length === 0) {
        return (
          "The model has no uncertain input: every input is a fixed number, so no input " +
          "drives the outputs."
        );
      }
      return undefined;
    case "relationship":
      return variables < 2 ? "The run has a single variable; a relationship needs two." : undefined;
    case "stability":
      if (run.outputs.length === 0) return "The model has no output to follow.";
      if (run.n < 2) return "A run of one sample has no running mean to follow.";
      return undefined;
  }
}

const PERCENTILE = /^p(\d+(\.\d+)?)$/;

/** The percentile columns of a summary row (p5, p10, ...), in order. */
export function percentileColumns(row: Record<string, unknown> | undefined): string[] {
  if (!row) return [];
  return Object.keys(row)
    .filter((c) => PERCENTILE.test(c))
    .sort((a, b) => Number(a.slice(1)) - Number(b.slice(1)));
}

/** The columns of the summary table, with the chosen percentiles only. */
export function summaryColumns(
  row: Record<string, unknown> | undefined,
  percentiles: readonly string[],
): string[] {
  if (!row) return [];
  const chosen = percentileColumns(row).filter((c) => percentiles.includes(c));
  return ["mean", "std", "min", ...chosen, "max"].filter((c) => c in row);
}

export type TargetField =
  { state: "empty" } | { state: "invalid"; problem: string } | { state: "ready"; value: number };

/** The target value as typed. */
export function parseTarget(text: string): TargetField {
  const trimmed = text.trim();
  if (trimmed === "") return { state: "empty" };
  const value = Number(trimmed);
  if (!Number.isFinite(value)) return { state: "invalid", problem: "The target must be a number." };
  return { state: "ready", value };
}

/** A probability as a share and in per cent: `0.9369 (93.7 %)`. */
export function probability(p: number): string {
  return `${number(p)} (${general(p * 100, 3)} %)`;
}

/** The probability on each side of the target, as the Distribution section shows it. */
export function targetText(variable: string, target: number, below: number, above: number): string {
  const t = number(target);
  return (
    `P(${variable} ≤ ${t}) = ${probability(below)}; ` +
    `P(${variable} > ${t}) = ${probability(above)}`
  );
}

/** What the engine's convergence command gives for one statistic. */
export interface Settled {
  statistic: string;
  final: number;
  change: number | null;
  converged: boolean;
}

function statisticWords(statistic: string): string {
  if (statistic === "mean") return "mean";
  const p = PERCENTILE.exec(statistic);
  return p ? `${ordinal(Number(p[1]))} percentile` : statistic;
}

function ordinal(n: number): string {
  if (!Number.isInteger(n)) return `${n}th`;
  const tens = n % 100;
  if (tens >= 11 && tens <= 13) return `${n}th`;
  return `${n}${["th", "st", "nd", "rd"][n % 10] ?? "th"}`;
}

/** A per cent with up to 3 significant digits: 0.0014 is `0.14 %`. */
export function percent(fraction: number): string {
  return `${general(fraction * 100, 3)} %`;
}

/** A round sample count at or above `n`: 1, 2 or 5 times a power of ten. */
export function roundUp(n: number): number {
  const power = 10 ** Math.floor(Math.log10(Math.max(1, n)));
  for (const step of [1, 2, 5, 10]) {
    if (step * power >= n) return step * power;
  }
  return 10 * power;
}

/**
 * The samples to suggest when a statistic has not settled. The Monte Carlo error shrinks with
 * the square root of the samples, so the change must shrink by change / tolerance: the samples
 * grow by its square, at least four times (half the error).
 */
export function suggestedSamples(n: number, change: number | null, tolerance: number): number {
  const ratio = change === null || !Number.isFinite(change) ? 2 : change / tolerance;
  return roundUp(n * Math.max(4, Math.ceil(ratio * ratio)));
}

/** The plain sentence of the Stability section about one statistic. */
export function settledText(
  variable: string,
  entry: Settled,
  tolerance: number,
  n: number,
): string {
  const what = `The ${statisticWords(entry.statistic)} of ${variable}`;
  const samples = n.toLocaleString("en-US");
  if (entry.change === null) {
    return `${what} is not settled: it is not a finite number over the last quarter of the run.`;
  }
  const moved = percent(entry.change);
  if (entry.converged) {
    return (
      `${what} has settled: over the last quarter of the ${samples} samples it moved by at ` +
      `most ${moved}, within the tolerance of ${percent(tolerance)}.`
    );
  }
  const more = suggestedSamples(n, entry.change, tolerance).toLocaleString("en-US");
  return (
    `${what} has not settled: over the last quarter of the ${samples} samples it moved by up ` +
    `to ${moved}, more than the tolerance of ${percent(tolerance)}. Increase the samples, ` +
    `for example to ${more}, and run again.`
  );
}

export type ToleranceField = { ok: true; value: number } | { ok: false; problem: string };

/** The tolerance as typed, in per cent. */
export function parseTolerance(text: string): ToleranceField {
  const value = Number(text.trim());
  if (text.trim() === "" || !Number.isFinite(value) || !(value > 0) || value >= 100) {
    return { ok: false, problem: "The tolerance must be a per cent above 0 and below 100." };
  }
  return { ok: true, value: value / 100 };
}
