// Form changes sent to the engine one at a time, in order, and only the newest answer used.
//
// While a document is being converted, newer ones wait; when the answer comes, only the
// newest waiting document is sent (those between are skipped), and an answer is applied only
// if no newer document was submitted after its own. So a slow answer never overwrites a newer
// edit, and a burst of keystrokes costs two conversions, not one per keystroke.

export interface Queue<D> {
  submit(document: D): void;
  /** Drops the waiting document and every answer still to come. */
  cancel(): void;
}

export function changeQueue<D, R>(
  convert: (document: D) => Promise<R>,
  apply: (answer: R, document: D) => void,
  fail: (error: unknown, document: D) => void,
): Queue<D> {
  let submitted = 0;
  let busy = false;
  let waiting: { document: D } | undefined;

  function send(document: D, ticket: number) {
    busy = true;
    convert(document)
      .then(
        (answer) => {
          if (ticket === submitted) apply(answer, document);
        },
        (error: unknown) => {
          if (ticket === submitted) fail(error, document);
        },
      )
      .finally(() => {
        busy = false;
        const next = waiting;
        waiting = undefined;
        if (next) send(next.document, submitted);
      });
  }

  return {
    submit(document) {
      submitted++;
      if (busy) waiting = { document };
      else send(document, submitted);
    },
    cancel() {
      submitted++;
      waiting = undefined;
    },
  };
}
