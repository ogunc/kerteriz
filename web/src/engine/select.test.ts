import { describe, expect, it } from "vitest";
import { chooseEngine, type DocumentLike } from "./select";

function page(marks: Record<string, string>): DocumentLike {
  return {
    querySelector(selector) {
      const name = /meta\[name="([^"]+)"\]/.exec(selector)?.[1];
      if (name === undefined || !(name in marks)) return null;
      return {
        getAttribute: (attribute) => (attribute === "content" ? (marks[name] ?? null) : null),
      };
    },
  };
}

describe("chooseEngine", () => {
  it("uses the browser engine on a page without the marks (the public site)", () => {
    expect(chooseEngine(page({}))).toEqual({ kind: "browser" });
  });

  it("uses the local engine with its secret on a page kerteriz ui served", () => {
    const marks = { "kerteriz-engine": "local", "kerteriz-key": "s3cret" };
    expect(chooseEngine(page(marks))).toEqual({ kind: "local", key: "s3cret" });
  });

  it("stays in the browser when the secret or the kind is missing", () => {
    expect(chooseEngine(page({ "kerteriz-engine": "local" }))).toEqual({ kind: "browser" });
    expect(chooseEngine(page({ "kerteriz-engine": "local", "kerteriz-key": "" }))).toEqual({
      kind: "browser",
    });
    expect(chooseEngine(page({ "kerteriz-key": "s3cret" }))).toEqual({ kind: "browser" });
    expect(chooseEngine(page({ "kerteriz-engine": "other", "kerteriz-key": "s" }))).toEqual({
      kind: "browser",
    });
  });
});
