// Number formats for what a person reads, as the kerteriz command line writes them.

/** Six significant digits, `n/a` for a missing value: kerteriz.commands.number in Python. */
export function number(value: unknown): string {
  if (value === null || value === undefined) return "n/a";
  if (typeof value === "boolean") return value ? "True" : "False";
  if (typeof value === "string") return value;
  if (typeof value !== "number") return JSON.stringify(value);
  if (Number.isNaN(value)) return "n/a";
  return general(value + 0, 6);
}

/** Python's `format(x, ".<digits>g")`. */
export function general(x: number, digits: number): string {
  if (x === 0) return "0";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  const exponent = Number(x.toExponential(digits - 1).split("e")[1]);
  if (exponent < -4 || exponent >= digits) {
    const [mantissa = "", power = "0"] = x.toExponential(digits - 1).split("e");
    const sign = power.startsWith("-") ? "-" : "+";
    const magnitude = power.replace(/^[-+]/, "").padStart(2, "0");
    return `${trim(mantissa)}e${sign}${magnitude}`;
  }
  return trim(x.toFixed(Math.max(0, digits - 1 - exponent)));
}

function trim(text: string): string {
  return text.includes(".") ? text.replace(/\.?0+$/, "") : text;
}

/** A byte count in megabytes with one decimal. */
export function megabytes(bytes: number): string {
  return `${(bytes / 1e6).toFixed(1)} MB`;
}

/** A file size as a person reads it: bytes, kB or MB (powers of 1000, as megabytes). */
export function fileSize(bytes: number): string {
  if (bytes < 1000) return `${bytes} bytes`;
  if (bytes < 1e6) return `${(bytes / 1e3).toFixed(1)} kB`;
  return megabytes(bytes);
}
