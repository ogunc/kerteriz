// What the Data tab accepts: CSV and Parquet files, within the size the browser engine holds.
//
// The numbers come from the measured limits in docs/browser.md (Pyodide in headless Chromium,
// WebAssembly memory capped at 4 GiB): a whole table of about 1 GB of CSV could be read, 1.5 GB
// could not. Up to a quarter of that, analyses that copy the data still fit.

import { megabytes } from "../format";

/** Up to this size a file is attached without a notice. */
export const NOTICE_BYTES = 250_000_000;
/** Above this size a file is refused: the browser engine cannot hold it. */
export const LIMIT_BYTES = 1_000_000_000;

/** A limit as a round size: 250 MB, 1 GB. */
export function limitText(bytes: number): string {
  return bytes >= 1e9 ? `${bytes / 1e9} GB` : `${bytes / 1e6} MB`;
}

export type DataFormat = "csv" | "parquet";

/** The extensions the engine reads, as kerteriz.data.SUPPORTED_EXTENSIONS lists them. */
export const EXTENSIONS: Record<string, DataFormat> = {
  ".csv": "csv",
  ".parquet": "parquet",
  ".pq": "parquet",
};

/** What `accept` of the file picker lists. */
export const ACCEPT = Object.keys(EXTENSIONS).join(",");

/** The format of a file from its name, or undefined when the engine does not read it. */
export function formatOf(name: string): DataFormat | undefined {
  const dot = name.lastIndexOf(".");
  if (dot < 0) return undefined;
  return EXTENSIONS[name.slice(dot).toLowerCase()];
}

export type Admission =
  | { ok: true; format: DataFormat; notice: string | undefined }
  | { ok: false; type: "UnsupportedFile" | "FileTooLarge"; message: string };

/** Whether a file of this name and size may be attached, with its notice if it is large. */
export function admit(name: string, size: number): Admission {
  const format = formatOf(name);
  if (!format) {
    return {
      ok: false,
      type: "UnsupportedFile",
      message:
        `${name} is not a CSV or Parquet file. The Data tab reads files ending in ` +
        `${Object.keys(EXTENSIONS).join(", ")}.`,
    };
  }
  if (size > LIMIT_BYTES) {
    return {
      ok: false,
      type: "FileTooLarge",
      message:
        `${name} (${megabytes(size)}) is larger than ${limitText(LIMIT_BYTES)}, more than the ` +
        "browser engine can hold. The kerteriz command line can read it, and so can the " +
        "local engine.",
    };
  }
  const notice =
    size > NOTICE_BYTES
      ? `${name} is large (${megabytes(size)}). Some analyses may run out of memory in the ` +
        "browser engine; the kerteriz command line and the local engine have no such limit."
      : undefined;
  return { ok: true, format, notice };
}
