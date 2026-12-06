import { describe, expect, it } from "vitest";
import { targetsOf } from "./messages";

// messages as the engine words them (see kerteriz/model.py)
describe("mapping a message to a row", () => {
  it("finds an output's formula", () => {
    expect(targetsOf("output 'total' uses undefined name(s) 'nope'")).toEqual([
      { section: "output", name: "total", field: "formula" },
    ]);
    expect(targetsOf("output 'y': invalid expression 'a +': invalid syntax")).toEqual([
      { section: "output", name: "y", field: "formula" },
    ]);
  });

  it("finds an input's parameter, or its fixed value", () => {
    const inputs = { a: { type: "normal" }, c: 1 };
    expect(targetsOf("input 'a': std must be > 0, got -1.0", inputs)).toEqual([
      { section: "input", name: "a", field: "std" },
    ]);
    expect(
      targetsOf(
        "input 'a': invalid parameters for 'normal': Normal.__init__() missing 1 required " +
          "positional argument: 'std'",
        inputs,
      ),
    ).toEqual([{ section: "input", name: "a", field: "std" }]);
    expect(targetsOf("input 'c': constant must be finite, got inf", inputs)[0]?.field).toBe(
      "value",
    );
    expect(targetsOf("input 'c': got 'x' (str); expected a number", inputs)[0]?.field).toBe(
      "value",
    );
    expect(targetsOf("input 'a': unknown distribution type 'nope'", inputs)[0]?.field).toBe("kind");
  });

  it("finds names", () => {
    expect(targetsOf("input name '1a' is not a valid identifier")).toEqual([
      { section: "input", name: "1a", field: "name" },
    ]);
    expect(targetsOf("output name 'max' is reserved for a function")).toEqual([
      { section: "output", name: "max", field: "name" },
    ]);
    expect(targetsOf("name(s) 'a', 'b' used for both an input and an output")).toHaveLength(4);
  });

  it("finds every output of a circle", () => {
    expect(targetsOf("circular reference between outputs: y -> z -> y")).toEqual([
      { section: "output", name: "y", field: "formula" },
      { section: "output", name: "z", field: "formula" },
    ]);
  });

  it("finds the model's name", () => {
    expect(targetsOf("invalid model:; name: Field required")).toEqual([
      { section: "model", name: "", field: "name" },
    ]);
  });

  it("finds nothing in other messages", () => {
    expect(targetsOf("correlations: pair a-b: 'b' is not an input")).toEqual([]);
    expect(targetsOf("content: invalid YAML (line 3): oops")).toEqual([]);
  });
});
