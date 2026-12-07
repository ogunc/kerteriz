import { describe, expect, it } from "vitest";
import {
  csvField,
  downloadName,
  estimatedBytes,
  LARGE_SAMPLES,
  namePart,
  parseLimit,
  sampleNotice,
  sizeText,
  summaryCsv,
} from "./downloads";

describe("the file names", () => {
  it("carry the model name, the seed and what the file is", () => {
    expect(downloadName("project_cost", 1, "report", "html")).toBe(
      "project_cost-seed1-report.html",
    );
    expect(downloadName("project_cost", 42, "histogram-total", "svg")).toBe(
      "project_cost-seed42-histogram-total.svg",
    );
  });

  it("are safe as file names", () => {
    expect(namePart("my model / v2")).toBe("my-model-v2");
    expect(namePart("../x")).toBe("x");
    expect(namePart("")).toBe("model");
    expect(downloadName(undefined, undefined, "summary", "csv")).toBe("model-summary.csv");
    expect(downloadName("a b", 0, "scatter-x-y", "svg")).toBe("a-b-seed0-scatter-x-y.svg");
  });
});

describe("the summary CSV", () => {
  it("has a row per variable and every column, quoted where needed", () => {
    const text = summaryCsv([
      { variable: "total", mean: 1.5, note: null },
      { variable: "a,b", mean: Number.NaN, extra: 'say "x"' },
    ]);
    expect(text).toBe('variable,mean,note,extra\ntotal,1.5,,\n"a,b",,,"say ""x"""\n');
    expect(csvField(true)).toBe("true");
  });
});

describe("the large download notice", () => {
  it("is not shown for a small download", () => {
    expect(sampleNotice(10000, 5)).toBeUndefined();
  });

  it("gives the rows and the size before a large one", () => {
    expect(estimatedBytes(200000, 5)).toBeGreaterThanOrEqual(LARGE_SAMPLES);
    expect(sampleNotice(200000, 5)).toBe(
      "The samples are 200,000 rows of 5 columns, about 19.0 MB as CSV. Download them all, " +
        "or only the first rows.",
    );
    expect(sampleNotice(1000000, 1)).toMatch(/rows of 1 column,/);
  });

  it("takes a row limit up to the rows of the result", () => {
    expect(parseLimit("100000", 200000)).toEqual({ ok: true, value: 100000 });
    expect(parseLimit("500000", 200000)).toEqual({ ok: true, value: 200000 });
    expect(parseLimit("0", 10)).toMatchObject({ ok: false });
    expect(parseLimit("1.5", 10)).toMatchObject({ ok: false });
  });

  it("writes sizes for a person", () => {
    expect(sizeText(512)).toBe("512 bytes");
    expect(sizeText(46230)).toBe("46 kB");
    expect(sizeText(19_000_000)).toBe("19.0 MB");
  });
});
