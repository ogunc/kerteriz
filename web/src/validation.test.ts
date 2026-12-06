import { describe, expect, it } from "vitest";
import { EngineError } from "./engine/engine";
import { fromDocument, fromError, lineOf, statusText } from "./validation";

describe("validation", () => {
  it("reads the counts of a valid model", () => {
    const validation = fromDocument({
      command: "validate",
      warnings: [],
      kind: "model",
      name: "project_cost",
      counts: { inputs: 4, outputs: 1, decisions: 0, constraints: 0 },
    });
    expect(validation).toEqual({
      state: "valid",
      name: "project_cost",
      counts: { inputs: 4, outputs: 1, decisions: 0 },
    });
    expect(statusText(validation)).toBe(
      "Valid model project_cost: 4 inputs, 1 output, 0 decisions.",
    );
  });

  it("refuses a file of another kind", () => {
    const validation = fromDocument({ command: "validate", warnings: [], kind: "tree" });
    expect(validation.state).toBe("invalid");
    expect(statusText(validation)).toMatch(/this is a tree file/);
  });

  it("keeps the engine's message and finds the line it names", () => {
    const message = "content: invalid YAML (line 5): while parsing a flow sequence";
    const validation = fromError(new EngineError("YAMLError", message));
    expect(validation).toEqual({ state: "invalid", type: "YAMLError", message, line: 5 });
    expect(statusText(validation)).toBe(`Not valid. YAMLError: ${message}`);
  });

  it("finds no line where the message names none", () => {
    expect(lineOf("output 'b' uses undefined name(s) 'zz'")).toBeUndefined();
    expect(lineOf("line 0")).toBeUndefined();
    expect(lineOf("on line 12, column 3")).toBe(12);
    expect(fromError(new Error("boom"))).toMatchObject({ type: "Error", line: undefined });
  });
});
