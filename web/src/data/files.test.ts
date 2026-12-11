import { describe, expect, it } from "vitest";
import type { AttachedFile } from "../engine/engine";
import {
  addFile,
  exampleEntries,
  inEngine,
  isRootSource,
  markAttached,
  markGone,
  pathOf,
  rememberedFiles,
  removeEntry,
  replaceMissing,
  restored,
  rootSource,
  type Entry,
} from "./files";

function file(name: string, size = 10): File {
  return { name, size } as File;
}

function attached(name: string, path: string): AttachedFile {
  return { name, size: 10, format: "csv", path, notice: undefined };
}

const EXAMPLES = [
  {
    name: "project_cost/data/history.csv",
    path: "/home/pyodide/examples/project_cost/data/history.csv",
    size: 335,
  },
  { name: "readme.md", path: "/home/pyodide/examples/readme.md", size: 5 },
];

describe("the missing file state", () => {
  it("lists the remembered names as missing after a reload", () => {
    const entries = restored(["sales.csv", "costs.parquet"]);
    expect(entries.map((e) => [e.name, e.state])).toEqual([
      ["sales.csv", "missing"],
      ["costs.parquet", "missing"],
    ]);
    expect(entries.map(pathOf)).toEqual([undefined, undefined]);
    expect(rememberedFiles(entries)).toEqual(["sales.csv", "costs.parquet"]);
  });

  it("attaching a file of the same name restores the missing entry in its place", () => {
    const entries = restored(["sales.csv", "costs.parquet"]);
    const [next, id] = addFile(entries, file("sales.csv"), "file:1");
    expect(id).toBe(entries[0]?.id);
    expect(next.map((e) => [e.name, e.state])).toEqual([
      ["sales.csv", "attaching"],
      ["costs.parquet", "missing"],
    ]);
    const done = markAttached(
      next,
      id,
      attached("sales.csv", "/home/pyodide/data/1/sales.csv"),
      "engine",
    );
    expect(done[0]).toMatchObject({ state: "attached", path: "/home/pyodide/data/1/sales.csv" });
    expect(pathOf(done[0])).toBe("/home/pyodide/data/1/sales.csv");
    expect(rememberedFiles(done)).toEqual(["sales.csv", "costs.parquet"]);
  });

  it("attach again takes any file into the missing entry", () => {
    const entries = restored(["sales.csv"]);
    const id = entries[0]?.id ?? "";
    const next = replaceMissing(entries, id, file("sales-2024.csv"));
    expect(next).toHaveLength(1);
    expect(next[0]).toMatchObject({ id, state: "attaching", name: "sales-2024.csv" });
    expect(rememberedFiles(next)).toEqual(["sales-2024.csv"]);
  });

  it("a new name goes at the end; removing forgets a name", () => {
    const [next, id] = addFile(restored(["a.csv"]), file("b.csv"), "file:7");
    expect(id).toBe("file:7");
    expect(next.map((e) => e.name)).toEqual(["a.csv", "b.csv"]);
    const first = next[0]?.id ?? "";
    expect(rememberedFiles(removeEntry(next, first))).toEqual(["b.csv"]);
  });
});

describe("the examples and the engine", () => {
  it("lists the examples' CSV and Parquet files, not remembered", () => {
    const examples = exampleEntries(EXAMPLES);
    expect(examples).toEqual([
      {
        id: "example:project_cost/data/history.csv",
        state: "example",
        name: "project_cost/data/history.csv",
        path: "/home/pyodide/examples/project_cost/data/history.csv",
        size: 335,
        format: "csv",
      },
    ]);
    expect(rememberedFiles(examples)).toEqual([]);
    expect(removeEntry(examples, examples[0]?.id ?? "")).toEqual(examples);
  });

  it("a file mounted in a replaced engine is attaching again in the new one", () => {
    const [next, id] = addFile([], file("a.csv"), "file:1");
    const done: Entry[] = markAttached(
      next,
      id,
      attached("a.csv", "/home/pyodide/data/1/a.csv"),
      "old",
    );
    expect(inEngine(done, "old")[0]?.state).toBe("attached");
    expect(inEngine(done, "new")[0]).toMatchObject({ state: "attaching", name: "a.csv" });
    expect(inEngine(done, undefined)[0]?.state).toBe("attaching");
  });
});

describe("files of the local engine's root folder", () => {
  it("a root file is a source named by the last part of its path", () => {
    const source = rootSource("survey/2026/site.csv", 1234);
    expect(source).toEqual({
      kind: "root",
      path: "survey/2026/site.csv",
      name: "site.csv",
      size: 1234,
    });
    expect(isRootSource(source)).toBe(true);
    expect(isRootSource(file("a.csv"))).toBe(false);
  });

  it("is added, remembered by its path and restores a missing entry like a picked file", () => {
    const [entries, id] = addFile(restored(["site.csv"]), rootSource("survey/site.csv", 5), "f:1");
    expect(entries).toHaveLength(1);
    expect(entries[0]).toMatchObject({ id, state: "attaching", name: "site.csv", size: 5 });
    const done = markAttached(
      entries,
      id,
      attached("site.csv", "/home/pyodide/data/1/site.csv"),
      "e",
    );
    expect(done[0]).toMatchObject({
      state: "attached",
      file: { kind: "root", path: "survey/site.csv" },
    });
    expect(rememberedFiles(done)).toEqual([{ name: "site.csv", path: "survey/site.csv" }]);
    expect(inEngine(done, "new")[0]).toMatchObject({ state: "attaching", file: { kind: "root" } });
  });

  it("is attached again by its path after a reload, with the size the engine gives", () => {
    const entries = restored(["sales.csv", { name: "site.csv", path: "survey/site.csv" }]);
    expect(entries.map((e) => [e.name, e.state])).toEqual([
      ["sales.csv", "missing"],
      ["site.csv", "attaching"],
    ]);
    const id = entries[1]?.id ?? "";
    expect(entries[1]).toMatchObject({ file: { kind: "root", path: "survey/site.csv" } });
    expect(rememberedFiles(entries)).toEqual([
      "sales.csv",
      { name: "site.csv", path: "survey/site.csv" },
    ]);
    const done = markAttached(
      entries,
      id,
      { ...attached("site.csv", "/home/pyodide/data/1/site.csv"), size: 4321 },
      "e",
    );
    expect(done[1]).toMatchObject({ state: "attached", size: 4321 });
    expect(rememberedFiles(done)).toEqual(rememberedFiles(entries));
  });

  it("is missing, under its name, only once attaching it found it gone", () => {
    const entries = restored([{ name: "site.csv", path: "survey/site.csv" }]);
    const id = entries[0]?.id ?? "";
    const gone = markGone(entries, id);
    expect(gone).toEqual([{ id, state: "missing", name: "site.csv" }]);
    expect(rememberedFiles(gone)).toEqual(["site.csv"]);
    // an attached entry is not marked gone
    const done = markAttached(
      entries,
      id,
      attached("site.csv", "/home/pyodide/data/1/site.csv"),
      "e",
    );
    expect(markGone(done, id)).toEqual(done);
    // attaching the file again from the folder takes the missing entry's place
    const [again, againId] = addFile(gone, rootSource("survey/site.csv", 5), "f:2");
    expect(againId).toBe(id);
    expect(again[0]).toMatchObject({ state: "attaching", file: { kind: "root" } });
  });
});
