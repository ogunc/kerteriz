import { describe, expect, it } from "vitest";
import { canRedo, canUndo, LIMIT, record, redo, startHistory, undo } from "./history";

describe("history", () => {
  it("undoes and redoes", () => {
    let h = startHistory("a");
    h = record(h, "b");
    h = record(h, "c");
    expect(canUndo(h)).toBe(true);
    h = undo(h);
    expect(h.present).toBe("b");
    h = undo(h);
    expect(h.present).toBe("a");
    expect(canUndo(h)).toBe(false);
    expect(undo(h)).toBe(h);
    h = redo(h);
    expect(h.present).toBe("b");
    expect(canRedo(h)).toBe(true);
  });

  it("drops what was undone when a new edit comes", () => {
    let h = record(record(startHistory(1), 2), 3);
    h = record(undo(h), 4);
    expect(h.present).toBe(4);
    expect(canRedo(h)).toBe(false);
    expect(redo(h)).toBe(h);
    expect(undo(h).present).toBe(2);
  });

  it("makes one step of edits with the same key", () => {
    let h = startHistory("");
    for (const text of ["1", "1.", "1.5"]) h = record(h, text, "field");
    h = record(h, "x", "other");
    expect(h.past).toEqual(["", "1.5"]);
    h = undo(undo(h));
    expect(h.present).toBe("");
    // after an undo, the same key starts a new step
    h = record(redo(h), "1.55", "field");
    expect(h.past).toEqual(["", "1.5"]);
  });

  it("keeps at most LIMIT steps", () => {
    let h = startHistory(0);
    for (let i = 1; i <= LIMIT + 20; i++) h = record(h, i);
    expect(h.past).toHaveLength(LIMIT);
    expect(h.past[0]).toBe(20);
  });
});
