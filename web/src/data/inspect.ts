// What the Data tab shows of a file, from the engine's answers: inspect_table (columns, row
// count, first rows), describe (the numbers of one column) and column_chart (its chart), and
// the reasons a section gives when it has nothing to show.

import type { CommandDocument } from "../engine/engine";
import { number } from "../format";

export interface ColumnInfo {
  name: string;
  /** number, whole number, text, date or true or false */
  type: string;
  missing: number;
}

export interface Inspection {
  rows: number;
  columns: ColumnInfo[];
  head: { columns: string[]; rows: unknown[][] };
  format: string;
  /** seconds the engine took */
  seconds: number;
}

export function asInspection(document: CommandDocument): Inspection {
  const head = (document.head ?? { columns: [], rows: [] }) as Inspection["head"];
  return {
    rows: Number(document.rows ?? 0),
    columns: (document.columns ?? []) as ColumnInfo[],
    head,
    format: typeof document.format === "string" ? document.format : "",
    seconds: Number(document.seconds ?? 0),
  };
}

/** The types describe gives numeric statistics for. */
export const NUMERIC_TYPES = ["number", "whole number"];

export function isNumericType(type: string): boolean {
  return NUMERIC_TYPES.includes(type);
}

/** The numbers shown for a numeric column, in order, with their labels. */
export const NUMERIC_FIELDS: [key: string, label: string][] = [
  ["count", "values"],
  ["missing", "missing"],
  ["mean", "mean"],
  ["std", "standard deviation"],
  ["min", "minimum"],
  ["q1", "25th percentile"],
  ["median", "median"],
  ["q3", "75th percentile"],
  ["max", "maximum"],
];

/** The numbers shown for any other column. */
export const OTHER_FIELDS: [key: string, label: string][] = [
  ["count", "values"],
  ["missing", "missing"],
  ["distinct", "distinct values"],
  ["most_frequent", "most frequent value"],
  ["frequency", "times it occurs"],
];

export type ColumnSummary =
  | { kind: "numeric"; row: Record<string, unknown> }
  | { kind: "other"; row: Record<string, unknown> };

/** The row of `column` in a describe document, numeric or not. */
export function summaryOf(document: CommandDocument, column: string): ColumnSummary | undefined {
  const find = (rows: unknown) =>
    (rows as Record<string, unknown>[] | undefined)?.find((r) => r.column === column);
  const numeric = find(document.numeric);
  if (numeric) return { kind: "numeric", row: numeric };
  const other = find(document.categorical);
  return other ? { kind: "other", row: other } : undefined;
}

/** Why a column has nothing to summarize or chart, or undefined when it has values. */
export function whyNoValues(inspection: Inspection, column: ColumnInfo): string | undefined {
  if (inspection.rows === 0) return "The file has no rows, so this column has no values.";
  if (column.missing >= inspection.rows) {
    return `${column.name} has no values: it is missing in every row, so there is nothing to summarize or chart.`;
  }
  return undefined;
}

/** Why a column has no mean, spread or percentiles, or undefined when it is numeric. */
export function whyNoNumbers(column: ColumnInfo): string | undefined {
  if (isNumericType(column.type)) return undefined;
  const what = column.type === "true or false" ? "a true or false" : `a ${column.type}`;
  return (
    `${column.name} is ${what} column, so it has no mean, spread or percentiles: its counts ` +
    "and its most frequent value are shown instead, and its chart counts each value."
  );
}

/** A value of the first rows or of a summary, as text; empty for a missing value. */
export function cellText(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "number") return number(value);
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

/** The caption of a column's chart, and its text alternative from the chart's numbers. */
export function chartText(
  document: CommandDocument,
  column: string,
): {
  caption: string;
  alternative: string;
} {
  const table = (document.table ?? []) as Record<string, unknown>[];
  if (document.kind === "histogram") {
    const first = table[0];
    const last = table[table.length - 1];
    const range = first && last ? ` from ${cellText(first.left)} to ${cellText(last.right)}` : "";
    return {
      caption:
        `Histogram of ${column}: each bar is the share of the values in its range. ` +
        "The dashed lines mark the 10th, 50th and 90th percentiles.",
      alternative: `${table.length} bins${range}.`,
    };
  }
  const listed = table
    .slice(0, 5)
    .map((r) => `${cellText(r.value)} ${cellText(r.count)}`)
    .join(", ");
  return {
    caption: `The most frequent values of ${column}, the most frequent on top, with their counts.`,
    alternative: listed ? `Most frequent: ${listed}.` : "",
  };
}
