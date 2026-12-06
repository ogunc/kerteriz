// The live preview of a distribution input: a small chart of its shape and one line of numbers,
// or, while its parameters cannot make a distribution, the reason in plain words.

import { useEffect, useRef, useState } from "react";
import type { Engine } from "../engine/engine";
import type { CatalogType } from "../form/document";
import {
  messageField,
  previewer,
  previewNumbers,
  previewProblem,
  previewText,
  type PreviewAnswer,
  type Previewer,
  type PreviewState,
  type Problem,
} from "../form/preview";

export interface Preview {
  /** the answer for the parameters now or, while a newer one is coming, the last one */
  shown: PreviewAnswer | undefined;
  /** whether the parameters changed since the answer shown */
  pending: boolean;
  /** why the parameters now make no distribution */
  problem: Problem | undefined;
}

/** The preview of `value`, a distribution of `type`, asked of the engine once typing pauses. */
export function usePreview(
  engine: Engine | undefined,
  type: CatalogType,
  value: Record<string, unknown>,
): Preview {
  const key = JSON.stringify(value);
  const local = previewProblem(type, value);
  const blocked = local?.message;
  const [answered, setAnswered] = useState<{ key: string; state: PreviewState }>();
  const [last, setLast] = useState<PreviewAnswer>();
  const requests = useRef<{ engine: Engine; previewer: Previewer<string> }>(undefined);

  useEffect(() => {
    if (!engine) return;
    if (requests.current?.engine !== engine) {
      requests.current?.previewer.cancel();
      requests.current = {
        engine,
        previewer: previewer<string>(
          (k) =>
            engine.execute("preview_distribution", {
              distribution: JSON.parse(k) as unknown,
            }) as unknown as Promise<PreviewAnswer>,
          (state, k) => {
            setAnswered({ key: k, state });
            if (state.state === "ready") setLast(state.answer);
          },
        ),
      };
    }
    if (blocked !== undefined) requests.current.previewer.cancel();
    else requests.current.previewer.request(key);
  }, [engine, key, blocked]);

  useEffect(
    () => () => {
      requests.current?.previewer.cancel();
    },
    [],
  );

  if (local) return { shown: undefined, pending: false, problem: local };
  const current = answered?.key === key ? answered.state : undefined;
  if (current?.state === "failed") {
    const field = messageField(current.message);
    return {
      shown: undefined,
      pending: false,
      problem: { message: current.message, ...(field ? { field } : {}) },
    };
  }
  if (current?.state === "ready")
    return { shown: current.answer, pending: false, problem: undefined };
  return { shown: last, pending: true, problem: undefined };
}

export function DistributionPreview({
  id,
  type,
  preview,
}: {
  id: string;
  type: CatalogType;
  preview: Preview;
}) {
  const { shown, pending, problem } = preview;
  if (problem) {
    return (
      <div className="preview" data-testid="preview" data-state="problem">
        <p id={`${id}-problem`} className="preview-problem" data-testid="preview-problem">
          No preview yet: {problem.message}
        </p>
      </div>
    );
  }
  if (!shown) {
    return (
      <div className="preview" data-testid="preview" data-state="waiting" aria-busy="true">
        <p className="muted">Drawing the distribution…</p>
      </div>
    );
  }
  const alt = previewText(type.name, shown, type.discrete);
  return (
    <div
      className="preview"
      data-testid="preview"
      data-state={pending ? "updating" : "ready"}
      aria-busy={pending || undefined}
    >
      <figure className="preview-chart" role="img" aria-label={alt}>
        {/* the engine's own SVG; the figure's label is its text alternative */}
        <div aria-hidden="true" dangerouslySetInnerHTML={{ __html: shown.svg }} />
      </figure>
      <p
        className="preview-numbers"
        data-testid="preview-numbers"
        data-mean={shown.mean ?? ""}
        data-std={shown.std ?? ""}
        data-p5={shown.p5}
        data-p50={shown.p50}
        data-p95={shown.p95}
      >
        {previewNumbers(shown).map(([label, text], i) => (
          <span key={label}>
            {i > 0 && " · "}
            {label} <strong>{text}</strong>
          </span>
        ))}
      </p>
    </div>
  );
}
