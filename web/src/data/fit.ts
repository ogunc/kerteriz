// Fitting a column of a data file: whether a column can be fitted, and the ranked candidates
// of the engine's fit command (with charts), as the Data tab shows them.

import type { CommandDocument } from "../engine/engine";
import { number } from "../format";
import { isNumericType, type ColumnInfo, type Inspection } from "./inspect";

/** The fewest values a fit takes: MIN_VALUES of kerteriz.fitting. */
export const MIN_VALUES = 5;

/** One fitted family of the fit command's table. */
export interface Candidate {
  family: string;
  rank: number;
  parameters: Record<string, unknown>;
  /** number of fitted parameters */
  k: number;
  aic: number | null;
  bic: number | null;
  ks: number | null;
  /** the goodness of fit test: ks or chi2 */
  test: string;
  statistic: number | null;
  p_value: number | null;
}

/** A family the engine could not fit, with its reason. */
export interface Skipped {
  family: string;
  reason: string;
}

/** The random sample the families were fitted and ranked on, above the engine's row limit. */
export interface Sample {
  size: number;
  seed: number;
}

export interface Fitted {
  column: string;
  /** values fitted (missing values dropped) */
  n: number;
  dropped: number;
  /** aic, bic or ks */
  criterion: string;
  candidates: Candidate[];
  skipped: Skipped[];
  best: string;
  /** set when the fit used a sample of the values */
  sample: Sample | undefined;
  /** the chart of each fitted family, by family */
  charts: Record<string, string>;
}

/** Why `column` cannot be fitted, or undefined when it can. */
export function whyNoFit(inspection: Inspection, column: ColumnInfo): string | undefined {
  if (!isNumericType(column.type)) {
    const what = column.type === "true or false" ? "a true or false" : `a ${column.type}`;
    return `${column.name} is ${what} column: only a column of numbers can be fitted.`;
  }
  const values = Math.max(0, inspection.rows - column.missing);
  if (values === 0) {
    return `${column.name} has no values: it is missing in every row, so there is nothing to fit.`;
  }
  if (values < MIN_VALUES) {
    return (
      `${column.name} has only ${values} value${values === 1 ? "" : "s"}; fitting needs at ` +
      `least ${MIN_VALUES}.`
    );
  }
  return undefined;
}

/**
 * Why a fit of `column` cannot stay tied to the file, or undefined when it can: an input
 * fitted from data needs a column without missing values (see docs/fitting.md).
 */
export function whyNotLinked(column: ColumnInfo): string | undefined {
  if (column.missing === 0) return undefined;
  return (
    `Linked is not offered: ${column.name} has ${column.missing.toLocaleString("en")} missing ` +
    `value${column.missing === 1 ? "" : "s"}, and an input fitted when the model runs needs a ` +
    "column without missing values. Fixed uses the values that are there."
  );
}

function text(value: unknown, otherwise: string): string {
  return typeof value === "string" ? value : otherwise;
}

function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** The fit command's document as the screen reads it. */
export function asFitted(document: CommandDocument): Fitted {
  const rows = (document.table ?? []) as Record<string, unknown>[];
  const candidates: Candidate[] = [];
  const skipped: Skipped[] = [];
  for (const row of rows) {
    const family = String(row.family);
    if (typeof row.skipped === "string" && row.skipped !== "") {
      skipped.push({ family, reason: row.skipped });
      continue;
    }
    candidates.push({
      family,
      rank: Number(row.rank),
      parameters: (row.parameters ?? {}) as Record<string, unknown>,
      k: Number(row.k),
      aic: num(row.aic),
      bic: num(row.bic),
      ks: num(row.ks),
      test: typeof row.test === "string" ? row.test : "",
      statistic: num(row.statistic),
      p_value: num(row.p_value),
    });
  }
  const sub = document.subsample as { size?: unknown; seed?: unknown } | undefined | null;
  return {
    column: text(document.column, ""),
    n: Number(document.n ?? 0),
    dropped: Number(document.dropped ?? 0),
    criterion: text(document.criterion, "aic"),
    candidates,
    skipped,
    best: text(document.best_name, candidates[0]?.family ?? ""),
    sample: sub ? { size: Number(sub.size), seed: Number(sub.seed) } : undefined,
    charts: (document.charts ?? {}) as Record<string, string>,
  };
}

/** The value of the criterion the ranking used, for one candidate. */
export function criterionValue(fitted: Fitted, candidate: Candidate): number | null {
  if (fitted.criterion === "bic") return candidate.bic;
  if (fitted.criterion === "ks") return candidate.ks;
  return candidate.aic;
}

/** The criterion's name as a person reads it. */
export function criterionName(criterion: string): string {
  if (criterion === "bic") return "BIC";
  if (criterion === "ks") return "KS statistic";
  return "AIC";
}

/** A candidate's parameters as text: "mean 3.1, std 0.52". */
export function parametersText(parameters: Record<string, unknown>): string {
  return Object.entries(parameters)
    .map(([name, value]) =>
      Array.isArray(value)
        ? `${name} [${value.map(number).join(", ")}]`
        : `${name} ${number(value)}`,
    )
    .join(", ");
}

/** The line that says what the fit used: the values, the missing ones, the sample. */
export function fitLine(fitted: Fitted): string {
  const parts = [`${fitted.n.toLocaleString("en")} values`];
  if (fitted.dropped > 0) parts.push(`${fitted.dropped.toLocaleString("en")} missing left out`);
  parts.push(`ranked by ${criterionName(fitted.criterion)}, lower is better`);
  return `${parts.join(", ")}.`;
}

/** What the screen says when the fit used a sample, or undefined. */
export function sampleText(fitted: Fitted): string | undefined {
  if (!fitted.sample) return undefined;
  return (
    `The column has more values than the engine fits at once, so every family was fitted and ` +
    `ranked on a random sample of ${fitted.sample.size.toLocaleString("en")} of the ` +
    `${fitted.n.toLocaleString("en")} values (seed ${fitted.sample.seed}); the chart shows every ` +
    "value."
  );
}
