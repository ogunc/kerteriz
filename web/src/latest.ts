// The stale answer rule: when requests overlap, only the answer to the latest one counts.
//
//   const validations = latest();
//   const isLatest = validations.start();      // before each request
//   ...await the answer...
//   if (isLatest()) show(answer);              // false once a later request started

export interface Latest {
  /** Marks the start of a request; the returned check is true until the next start. */
  start(): () => boolean;
  /** Makes every request started so far stale, such as when the engine is replaced. */
  cancel(): void;
}

export function latest(): Latest {
  let last = 0;
  return {
    start() {
      const ticket = ++last;
      return () => ticket === last;
    },
    cancel() {
      last++;
    },
  };
}
