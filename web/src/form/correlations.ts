// The correlations section of a model as the form edits it: rank correlations between pairs of
// uncertain inputs, shown as a symmetric grid (or, for many inputs, a list of pairs) and written
// back as the model's `correlations` section.
//
// The section holds only pairs with a non zero value; with none, the model has no section.

import { inputRows, withKey, type ModelDocument } from "./document";

export const METHODS = [
  {
    value: "iman_conover",
    label: "Iman-Conover",
    description: "The general choice: lands very close to the target, even in small runs.",
  },
  {
    value: "gaussian_copula",
    label: "Gaussian copula",
    description: "The textbook normal dependence: extremes rarely come together.",
  },
  {
    value: "t_copula",
    label: "t copula",
    description:
      "Extremes come together, such as several costs blowing up at once; fewer degrees of " +
      "freedom give more joint extremes.",
  },
] as const;

export const DEFAULT_METHOD = "iman_conover";
/** The degrees of freedom a t copula starts with. */
export const DEFAULT_DF = 5;
/** Above this many uncertain inputs the form lists pairs instead of a grid. */
export const GRID_LIMIT = 8;

export interface Pair {
  a: string;
  b: string;
  /** a number from -1 to 1, or the text typed when it is not a number */
  value: number | string;
}

export interface Correlations {
  method: string;
  df: unknown;
  adjust: boolean;
  pairs: Pair[];
  /** keys of the section the form does not know, kept as they are */
  rest: Record<string, unknown>;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The names of the inputs that can be correlated: every input that is not a fixed number. */
export function uncertainNames(doc: ModelDocument): string[] {
  return inputRows(doc)
    .filter((row) => typeof row.value !== "number" && typeof row.value !== "string")
    .map((row) => row.name);
}

/** The model's correlations as the form reads them; undefined when the section has a form
 * that only the Text view edits. A model without the section has no pairs. */
export function readCorrelations(doc: ModelDocument): Correlations | undefined {
  const section = doc.correlations;
  const empty = { method: DEFAULT_METHOD, df: undefined, adjust: false, pairs: [], rest: {} };
  if (section === undefined || section === null) return empty;
  if (!isRecord(section)) return undefined;
  const { method, df, adjust, pairs, ...rest } = section;
  if (method !== undefined && !METHODS.some((m) => m.value === method)) return undefined;
  if (adjust !== undefined && typeof adjust !== "boolean") return undefined;
  if (pairs !== undefined && !Array.isArray(pairs)) return undefined;
  if (Object.keys(rest).length) return undefined;
  const read: Pair[] = [];
  for (const pair of (pairs ?? []) as unknown[]) {
    if (!isRecord(pair) || Object.keys(pair).some((k) => k !== "between" && k !== "value")) {
      return undefined;
    }
    const between = pair.between;
    if (!Array.isArray(between) || between.length !== 2) return undefined;
    const [a, b] = between as unknown[];
    if (typeof a !== "string" || typeof b !== "string") return undefined;
    const value = pair.value;
    if (typeof value !== "number" && typeof value !== "string") return undefined;
    read.push({ a, b, value });
  }
  return {
    method: typeof method === "string" ? method : DEFAULT_METHOD,
    df,
    adjust: adjust === true,
    pairs: read,
    rest,
  };
}

/** `doc` with its correlations section written from `c`: pairs with a non zero value only, the
 * method when it is not the default or was stated, df for a t copula and adjust when on; no section when no
 * pair is left. */
export function withCorrelations(doc: ModelDocument, c: Correlations): ModelDocument {
  const pairs = c.pairs.filter((p) => p.value !== 0);
  if (pairs.length === 0) return withKey(doc, "correlations", undefined);
  const section: Record<string, unknown> = {};
  const stated = isRecord(doc.correlations) && "method" in doc.correlations;
  if (c.method !== DEFAULT_METHOD || stated) section.method = c.method;
  if (c.method === "t_copula" && c.df !== undefined) section.df = c.df;
  if (c.adjust) section.adjust = true;
  section.pairs = pairs.map((p) => ({ between: [p.a, p.b], value: p.value }));
  return withKey(doc, "correlations", { ...c.rest, ...section });
}

function joins(p: Pair, a: string, b: string): boolean {
  return (p.a === a && p.b === b) || (p.a === b && p.b === a);
}

/** The value of the pair `a`, `b` in either order; 0 when it is not listed. */
export function pairValue(pairs: Pair[], a: string, b: string): number | string {
  if (a === b) return 1;
  return pairs.find((p) => joins(p, a, b))?.value ?? 0;
}

/** `pairs` with the pair `a`, `b` set to `value` (in its place and order when listed, else
 * added at the end), or removed when `value` is 0 or undefined. */
export function setPair(
  pairs: Pair[],
  a: string,
  b: string,
  value: number | string | undefined,
): Pair[] {
  const at = pairs.findIndex((p) => joins(p, a, b));
  if (value === undefined || value === 0) {
    return at === -1 ? pairs : pairs.filter((_, i) => i !== at);
  }
  if (at === -1) return [...pairs, { a, b, value }];
  return pairs.map((p, i) => (i === at ? { ...p, value } : p));
}

/** The symmetric matrix of `names`: ones on the diagonal, the lower half mirroring the upper. */
export function gridOf(names: string[], pairs: Pair[]): (number | string)[][] {
  return names.map((a) => names.map((b) => pairValue(pairs, a, b)));
}

/** The pairs of a grid: the cells above the diagonal with a non zero value, row by row. */
export function pairsOf(names: string[], grid: (number | string)[][]): Pair[] {
  const pairs: Pair[] = [];
  names.forEach((a, i) => {
    names.forEach((b, j) => {
      const value = grid[i]?.[j] ?? 0;
      if (j > i && value !== 0) pairs.push({ a, b, value });
    });
  });
  return pairs;
}

/** The pairs `name` is in. */
export function pairsWith(doc: ModelDocument, name: string): Pair[] {
  return (readCorrelations(doc)?.pairs ?? []).filter((p) => p.a === name || p.b === name);
}

/** `doc` with input `from` renamed to `to` in every pair. */
export function renameInPairs(doc: ModelDocument, from: string, to: string): ModelDocument {
  const c = readCorrelations(doc);
  if (!c || !c.pairs.some((p) => p.a === from || p.b === from)) return doc;
  const pairs = c.pairs.map((p) => ({
    ...p,
    a: p.a === from ? to : p.a,
    b: p.b === from ? to : p.b,
  }));
  return withCorrelations(doc, { ...c, pairs });
}

/** `doc` without the pairs of input `name`. */
export function removePairs(doc: ModelDocument, name: string): ModelDocument {
  const c = readCorrelations(doc);
  if (!c || !c.pairs.some((p) => p.a === name || p.b === name)) return doc;
  return withCorrelations(doc, {
    ...c,
    pairs: c.pairs.filter((p) => p.a !== name && p.b !== name),
  });
}

/** The question asked before dropping the pairs of input `name`, or undefined when it has
 * none. `what` says what happens to the input. */
export function dropQuestion(doc: ModelDocument, name: string, what: string): string | undefined {
  const count = pairsWith(doc, name).length;
  if (count === 0) return undefined;
  return `${what} and remove its ${count === 1 ? "correlation pair" : `${count} correlation pairs`}?`;
}

/** Whether a validation message is about the correlations section. */
export function isCorrelationMessage(message: string): boolean {
  return /^correlations\b/.test(message) || /\bcorrelations\.\w/.test(message);
}

/** The pairs a correlations message names, as [a, b]: `pair a-b`, or `correlations.pairs.N`. */
export function pairsInMessage(message: string, pairs: Pair[]): [string, string][] {
  const found: [string, string][] = [];
  for (const m of message.matchAll(/\bpair ([\p{L}\p{N}_]+)-([\p{L}\p{N}_]+)/gu)) {
    found.push([m[1] ?? "", m[2] ?? ""]);
  }
  for (const m of message.matchAll(/\bcorrelations\.pairs\.(\d+)/g)) {
    const pair = pairs[Number(m[1])];
    if (pair) found.push([pair.a, pair.b]);
  }
  return found;
}
