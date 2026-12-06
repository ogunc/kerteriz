import { describe, expect, it } from "vitest";
import { general, megabytes, number } from "./format";

describe("number", () => {
  it("writes six significant digits as Python's .6g does", () => {
    expect(number(186.08479431)).toBe("186.085");
    expect(number(0.000123456789)).toBe("0.000123457");
    expect(number(0.0000123456789)).toBe("1.23457e-05");
    expect(number(1234567.89)).toBe("1.23457e+06");
    expect(number(100.0)).toBe("100");
    expect(number(0.5)).toBe("0.5");
    expect(number(-0)).toBe("0");
  });

  it("writes n/a for a missing value", () => {
    expect(number(null)).toBe("n/a");
    expect(number(Number.NaN)).toBe("n/a");
  });

  it("keeps the exponent form short", () => {
    expect(general(1e21, 6)).toBe("1e+21");
    expect(general(-2.5e-7, 6)).toBe("-2.5e-07");
  });
});

describe("megabytes", () => {
  it("writes one decimal", () => {
    expect(megabytes(46_012_345)).toBe("46.0 MB");
  });
});
