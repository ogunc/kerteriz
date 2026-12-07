import { describe, expect, it } from "vitest";
import { changeQueue } from "./queue";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((yes, no) => {
    resolve = yes;
    reject = no;
  });
  return { promise, resolve, reject };
}

const tick = () => new Promise((done) => setTimeout(done, 0));

function setup() {
  const calls: { doc: string; answer: ReturnType<typeof deferred<string>> }[] = [];
  const applied: string[] = [];
  const failed: string[] = [];
  const steps: boolean[] = [];
  const queue = changeQueue(
    (doc: string) => {
      const answer = deferred<string>();
      calls.push({ doc, answer });
      return answer.promise;
    },
    (answer) => applied.push(answer),
    (_, doc) => failed.push(doc),
    (inStep) => steps.push(inStep),
  );
  return { calls, applied, failed, steps, queue };
}

describe("the order of answers", () => {
  it("sends one change at a time and skips those overtaken while waiting", async () => {
    const { calls, applied, queue } = setup();
    queue.submit("A");
    queue.submit("B");
    queue.submit("C");
    expect(calls.map((c) => c.doc)).toEqual(["A"]);
    calls[0]?.answer.resolve("text A");
    await tick();
    // A's answer is older than the newest change: not applied; C is sent, B skipped
    expect(applied).toEqual([]);
    expect(calls.map((c) => c.doc)).toEqual(["A", "C"]);
    calls[1]?.answer.resolve("text C");
    await tick();
    expect(applied).toEqual(["text C"]);
  });

  it("applies each answer that is still the newest", async () => {
    const { calls, applied, queue } = setup();
    queue.submit("A");
    calls[0]?.answer.resolve("text A");
    await tick();
    queue.submit("B");
    calls[1]?.answer.resolve("text B");
    await tick();
    expect(applied).toEqual(["text A", "text B"]);
  });

  it("never lets a slow answer overwrite a newer edit", async () => {
    const { calls, applied, failed, queue } = setup();
    queue.submit("A");
    queue.submit("B");
    calls[0]?.answer.reject(new Error("slow and failed"));
    await tick();
    expect(failed).toEqual([]);
    calls[1]?.answer.resolve("text B");
    await tick();
    expect(applied).toEqual(["text B"]);
  });

  it("reports a failure of the newest change", async () => {
    const { calls, failed, queue } = setup();
    queue.submit("A");
    calls[0]?.answer.reject(new Error("no"));
    await tick();
    expect(failed).toEqual(["A"]);
  });

  it("drops what is waiting and still to come on cancel", async () => {
    const { calls, applied, queue } = setup();
    queue.submit("A");
    queue.submit("B");
    queue.cancel();
    calls[0]?.answer.resolve("text A");
    await tick();
    expect(applied).toEqual([]);
    expect(calls).toHaveLength(1);
  });
});

describe("being in step", () => {
  it("is out of step from a submit until the newest answer is applied", async () => {
    const { calls, steps, applied, queue } = setup();
    queue.submit("A");
    queue.submit("B");
    expect(steps).toEqual([false, false]);
    calls[0]?.answer.resolve("text A");
    await tick();
    // A's answer is not the newest: still out of step
    expect(steps).toEqual([false, false]);
    calls[1]?.answer.resolve("text B");
    await tick();
    expect(applied).toEqual(["text B"]);
    expect(steps).toEqual([false, false, true]);
  });

  it("is in step after the newest change fails or the queue is cancelled", async () => {
    const { calls, steps, queue } = setup();
    queue.submit("A");
    calls[0]?.answer.reject(new Error("no"));
    await tick();
    expect(steps).toEqual([false, true]);
    queue.submit("B");
    queue.cancel();
    expect(steps).toEqual([false, true, false, true]);
  });
});
