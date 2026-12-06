import { describe, expect, it } from "vitest";
import { latest } from "./latest";

describe("latest", () => {
  it("counts only the answer to the latest request", () => {
    const requests = latest();
    const first = requests.start();
    expect(first()).toBe(true);
    const second = requests.start();
    expect(first()).toBe(false);
    expect(second()).toBe(true);
  });

  it("keeps a late answer to an older request from replacing a newer one", async () => {
    const requests = latest();
    const shown: string[] = [];
    function ask(text: string, delay: number) {
      const isLatest = requests.start();
      return new Promise<void>((done) => {
        setTimeout(() => {
          if (isLatest()) shown.push(text);
          done();
        }, delay);
      });
    }
    // the older request answers last
    await Promise.all([ask("old", 30), ask("new", 5)]);
    expect(shown).toEqual(["new"]);
  });

  it("makes every request stale on cancel", () => {
    const requests = latest();
    const one = requests.start();
    requests.cancel();
    expect(one()).toBe(false);
    expect(requests.start()()).toBe(true);
  });
});
