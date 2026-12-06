// The status line under the editor: valid with the counts, or the engine's error message.

import { statusText } from "../validation";
import type { Checked } from "./useValidation";

export function ValidationStatus({ id, checked }: { id: string; checked: Checked }) {
  const { validation, pending } = checked;
  return (
    <div className="validation" data-state={validation.state} data-pending={pending}>
      {/* a live region, so the answer is announced; "checking" is shown, not announced */}
      <p id={id} role="status" data-testid="validation" className="validation-text">
        {statusText(validation)}
        {validation.state === "invalid" && validation.line !== undefined && (
          <> Line {validation.line} is marked in the editor.</>
        )}
      </p>
      <span className="muted small validation-pending" aria-hidden="true">
        {pending && validation.state !== "checking" ? "checking…" : ""}
      </span>
    </div>
  );
}
