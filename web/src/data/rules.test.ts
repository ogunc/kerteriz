import { describe, expect, it } from "vitest";
import { admit, formatOf, LIMIT_BYTES, limitText, NOTICE_BYTES } from "./rules";

describe("the size rule", () => {
  it("has the measured limits", () => {
    expect(NOTICE_BYTES).toBe(250_000_000);
    expect(LIMIT_BYTES).toBe(1_000_000_000);
    expect(limitText(NOTICE_BYTES)).toBe("250 MB");
    expect(limitText(LIMIT_BYTES)).toBe("1 GB");
  });

  it("attaches up to 250 MB without a notice", () => {
    for (const size of [0, 1, NOTICE_BYTES - 1, NOTICE_BYTES]) {
      expect(admit("table.csv", size)).toEqual({ ok: true, format: "csv", notice: undefined });
    }
  });

  it("gives a notice above 250 MB up to 1 GB", () => {
    for (const size of [NOTICE_BYTES + 1, LIMIT_BYTES - 1, LIMIT_BYTES]) {
      const admission = admit("big.parquet", size);
      expect(admission.ok).toBe(true);
      if (!admission.ok) continue;
      expect(admission.notice).toMatch(
        /^big\.parquet is large \(\d+\.\d MB\)\. Some analyses may run out of memory/,
      );
    }
  });

  it("refuses a file above 1 GB, pointing to the command line and the local engine", () => {
    const admission = admit("huge.csv", LIMIT_BYTES + 1);
    expect(admission).toEqual({
      ok: false,
      type: "FileTooLarge",
      message:
        "huge.csv (1000.0 MB) is larger than 1 GB, more than the browser engine can hold. " +
        "The kerteriz command line can read it, and so can the local engine.",
    });
  });
});

describe("the file kinds", () => {
  it("reads CSV and Parquet by extension, in any case", () => {
    expect(formatOf("a.csv")).toBe("csv");
    expect(formatOf("A.CSV")).toBe("csv");
    expect(formatOf("b.parquet")).toBe("parquet");
    expect(formatOf("c.pq")).toBe("parquet");
    expect(formatOf("d.txt")).toBeUndefined();
    expect(formatOf("csv")).toBeUndefined();
    expect(formatOf("e.csv.gz")).toBeUndefined();
  });

  it("refuses another kind before looking at the size", () => {
    expect(admit("notes.txt", 10)).toEqual({
      ok: false,
      type: "UnsupportedFile",
      message:
        "notes.txt is not a CSV or Parquet file. The Data tab reads files ending in .csv, .parquet, .pq.",
    });
    expect(admit("notes.txt", LIMIT_BYTES * 2).ok).toBe(false);
  });
});
