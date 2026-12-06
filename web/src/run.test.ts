import { describe, expect, it } from "vitest";
import type { CommandDocument } from "./engine/engine";
import {
  blockedBecause,
  DEFAULT_SETTINGS,
  elapsed,
  IDLE,
  parseSettings,
  runReducer,
  type Parsed,
  type RunState,
} from "./run";
import type { Checked } from "./screen/useValidation";

const document: CommandDocument = { command: "simulate", warnings: [] };
const result = { document, seconds: 1 };

describe("parseSettings", () => {
  it("gives the simulate arguments", () => {
    expect(parseSettings(DEFAULT_SETTINGS)).toEqual({
      ok: true,
      args: { n: 10000, method: "lhs", probability: [] },
    });
    expect(
      parseSettings({
        samples: " 500 ",
        method: "mc",
        seed: "7",
        questions: [" total > 200 ", "", "  ", "x < 1"],
      }),
    ).toEqual({
      ok: true,
      args: { n: 500, method: "mc", seed: 7, probability: ["total > 200", "x < 1"] },
    });
  });

  it("leaves the seed out when it is empty, and takes seed 0", () => {
    const empty = parseSettings({ ...DEFAULT_SETTINGS, seed: "  " });
    expect(empty.ok && "seed" in empty.args).toBe(false);
    expect(parseSettings({ ...DEFAULT_SETTINGS, seed: "0" })).toMatchObject({
      ok: true,
      args: { seed: 0 },
    });
  });

  it("refuses samples and seeds that are not whole numbers", () => {
    for (const samples of ["", "0", "-5", "1.5", "1e3", "abc", "99999999999999999999"]) {
      expect(parseSettings({ ...DEFAULT_SETTINGS, samples }).ok).toBe(false);
    }
    for (const seed of ["-1", "2.5", "x"]) {
      expect(parseSettings({ ...DEFAULT_SETTINGS, seed }).ok).toBe(false);
    }
  });
});

describe("runReducer", () => {
  it("runs one at a time: start, then finish or fail", () => {
    let state = runReducer(IDLE, { type: "start", id: 1, at: 10 });
    expect(state).toEqual({ phase: "running", id: 1, started: 10 });
    expect(runReducer(state, { type: "start", id: 2, at: 11 })).toBe(state);
    state = runReducer(state, { type: "finish", id: 1, result });
    expect(state).toEqual({ phase: "done", id: 1, result });
    state = runReducer(state, { type: "start", id: 2, at: 20 });
    state = runReducer(state, { type: "fail", id: 2, error: { type: "ModelError", message: "m" } });
    expect(state).toEqual({ phase: "failed", id: 2, error: { type: "ModelError", message: "m" } });
  });

  it("ignores the answer of a stopped run", () => {
    let state = runReducer(IDLE, { type: "start", id: 1, at: 0 });
    state = runReducer(state, { type: "stop" });
    expect(state).toEqual({ phase: "stopped", id: 1 });
    // the stopped engine rejects the run's request
    const error = { type: "EngineStopped", message: "the engine was stopped" };
    expect(runReducer(state, { type: "fail", id: 1, error })).toBe(state);
    expect(runReducer(state, { type: "finish", id: 1, result })).toBe(state);
  });

  it("ignores the answer of an older run while a newer one runs", () => {
    let state = runReducer(IDLE, { type: "start", id: 1, at: 0 });
    state = runReducer(state, { type: "stop" });
    state = runReducer(state, { type: "start", id: 2, at: 5 });
    const old = runReducer(state, { type: "finish", id: 1, result });
    expect(old).toBe(state);
    expect(runReducer(state, { type: "finish", id: 2, result }).phase).toBe("done");
  });

  it("stops only a run in progress", () => {
    expect(runReducer(IDLE, { type: "stop" })).toBe(IDLE);
    const done: RunState = { phase: "done", id: 1, result };
    expect(runReducer(done, { type: "stop" })).toBe(done);
  });
});

describe("blockedBecause", () => {
  const valid: Checked = {
    validation: { state: "valid", name: "m", counts: { inputs: 1, outputs: 1, decisions: 0 } },
    pending: false,
  };
  const parsed: Parsed = { ok: true, args: { n: 10, method: "lhs", probability: [] } };
  const running: RunState = { phase: "running", id: 1, started: 0 };

  it("lets a valid model with good settings run", () => {
    expect(blockedBecause(true, valid, IDLE, parsed)).toBeUndefined();
    expect(blockedBecause(true, valid, { phase: "stopped", id: 1 }, parsed)).toBeUndefined();
  });

  it("blocks Run while a run is in progress, the engine loads or the model is not known valid", () => {
    expect(blockedBecause(true, valid, running, parsed)).toMatch(/in progress/);
    expect(blockedBecause(false, valid, IDLE, parsed)).toMatch(/loading/);
    expect(blockedBecause(true, { ...valid, pending: true }, IDLE, parsed)).toMatch(/checked/);
    const checking: Checked = { validation: { state: "checking" }, pending: true };
    expect(blockedBecause(true, checking, IDLE, parsed)).toMatch(/checked/);
    const invalid: Checked = {
      validation: { state: "invalid", type: "YAMLError", message: "m", line: 2 },
      pending: false,
    };
    expect(blockedBecause(true, invalid, IDLE, parsed)).toMatch(/not valid/);
  });

  it("blocks Run on bad settings with their problem", () => {
    expect(blockedBecause(true, valid, IDLE, { ok: false, problem: "Samples must be…" })).toBe(
      "Samples must be…",
    );
  });
});

describe("elapsed", () => {
  it("gives tenths of seconds and never less than zero", () => {
    expect(elapsed(1000, 4250)).toBe("3.3 s");
    expect(elapsed(1000, 900)).toBe("0.0 s");
  });
});
