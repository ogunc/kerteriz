// The downloads of the Results tab: their file names, the summary as CSV, the notice before a
// large sample download, and saving a file through the browser. Files are made in the page;
// nothing is sent anywhere.

/** The estimated size of a sample download, in bytes, above which a person is told first. */
export const LARGE_SAMPLES = 10_000_000;
/** The estimated bytes of one value in the samples CSV (digits, sign, point and comma). */
export const BYTES_PER_VALUE = 19;
/** The rows offered as the limit of a large sample download. */
export const DEFAULT_LIMIT = 100_000;

/** A part of a file name: letters, digits, dot, dash and underscore, the rest as dashes. */
export function namePart(text: string): string {
  const part = text
    .trim()
    .replace(/[^A-Za-z0-9._-]+/g, "-")
    .replace(/^[-.]+|-+$/g, "");
  return part === "" ? "model" : part;
}

/**
 * The name of a download: the model, the seed and what it is, such as
 * `project_cost-seed1-report.html`.
 */
export function downloadName(
  model: string | undefined,
  seed: number | undefined,
  what: string,
  extension: string,
): string {
  const seedPart = seed === undefined ? "" : `-seed${seed}`;
  return `${namePart(model ?? "")}${seedPart}-${namePart(what)}.${extension}`;
}

/** A CSV field, quoted when it holds a comma, a quote or a line break. */
export function csvField(value: unknown): string {
  if (value === null || value === undefined) return "";
  const text =
    typeof value === "number"
      ? Number.isNaN(value)
        ? ""
        : String(value)
      : typeof value === "string"
        ? value
        : JSON.stringify(value);
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

/** The summary table as CSV: one row per variable, every column the engine gave. */
export function summaryCsv(rows: Record<string, unknown>[]): string {
  const columns: string[] = [];
  for (const row of rows) {
    for (const key of Object.keys(row)) if (!columns.includes(key)) columns.push(key);
  }
  const lines = [columns.map(csvField).join(",")];
  for (const row of rows) lines.push(columns.map((c) => csvField(row[c])).join(","));
  return lines.join("\n") + "\n";
}

/** About how many bytes the samples CSV of `rows` rows and `columns` columns takes. */
export function estimatedBytes(rows: number, columns: number): number {
  return rows * columns * BYTES_PER_VALUE;
}

/** A byte count for a person: `512 bytes`, `46 kB`, `12.3 MB`. */
export function sizeText(bytes: number): string {
  if (bytes < 1000) return `${bytes} bytes`;
  if (bytes < 1e6) return `${Math.round(bytes / 1000)} kB`;
  return `${(bytes / 1e6).toFixed(1)} MB`;
}

/**
 * The notice shown before a large sample download, or undefined when the download is small
 * enough to start at once.
 */
export function sampleNotice(rows: number, columns: number): string | undefined {
  const bytes = estimatedBytes(rows, columns);
  if (bytes < LARGE_SAMPLES) return undefined;
  return (
    `The samples are ${rows.toLocaleString("en-US")} rows of ${columns} ` +
    `column${columns === 1 ? "" : "s"}, about ${sizeText(bytes)} as CSV. Download them all, or ` +
    "only the first rows."
  );
}

export type LimitField = { ok: true; value: number } | { ok: false; problem: string };

/** The row limit as typed: a whole number from 1 to the rows of the result. */
export function parseLimit(text: string, rows: number): LimitField {
  const trimmed = text.trim();
  if (!/^\d+$/.test(trimmed) || Number(trimmed) < 1) {
    return { ok: false, problem: "The rows must be a whole number of at least 1." };
  }
  return { ok: true, value: Math.min(Number(trimmed), rows) };
}

export const TYPES = {
  html: "text/html;charset=utf-8",
  csv: "text/csv;charset=utf-8",
  yaml: "application/yaml;charset=utf-8",
  svg: "image/svg+xml;charset=utf-8",
} as const;

/** Saves text as a file through the browser's download, made in the page. */
export function saveFile(name: string, text: string, type: string): void {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.style.display = "none";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 0);
}
