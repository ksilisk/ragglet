import type { Problem, ProblemIssue } from "../api/client";

/** Launch flow: save, dry-run, confirm warnings, enqueue. Injected steps support the editor, reruns and batch launches with or without saving. */
export type LaunchResult =
  | { kind: "started"; id: string; position: number | null }
  | { kind: "conflict"; problem: Problem } // Save conflict (409).
  | { kind: "invalid" } // Draft or save validation failure; issues are already in the panel.
  | { kind: "problems"; stage: "check" | "submit" } // Dry-run or enqueue validation failure (422).
  | { kind: "cancelled" } // Launch with warnings was declined.
  | { kind: "blocked" }; // Unparseable text.

export type SaveStep = { kind: "saved"; valid: boolean } | { kind: "conflict"; problem: Problem } | { kind: "rejected" } | { kind: "blocked" };
export type CheckStep<R> = { kind: "ok"; warnings: ProblemIssue[]; report: R } | { kind: "problems" } | { kind: "blocked" };
export type SubmitStep = { kind: "accepted"; id: string; position: number | null } | { kind: "problems" };

export interface LaunchSteps<R> {
  save?: () => Promise<SaveStep>;
  check: () => Promise<CheckStep<R>>;
  confirm: (warnings: ProblemIssue[], report: R) => Promise<boolean>;
  submit: () => Promise<SubmitStep>;
  /** Always confirm builds because they recreate collections, even without warnings. */
  confirmAlways?: boolean;
}

export async function launch<R>(steps: LaunchSteps<R>): Promise<LaunchResult> {
  if (steps.save) {
    const saved = await steps.save();
    if (saved.kind === "conflict") return { kind: "conflict", problem: saved.problem };
    if (saved.kind === "blocked") return { kind: "blocked" };
    // A schema-invalid draft would fail dry-run with the same 422.
    if (saved.kind === "rejected" || !saved.valid) return { kind: "invalid" };
  }
  const checked = await steps.check();
  if (checked.kind === "blocked") return { kind: "blocked" };
  if (checked.kind === "problems") return { kind: "problems", stage: "check" };
  if ((checked.warnings.length > 0 || steps.confirmAlways) && !(await steps.confirm(checked.warnings, checked.report))) return { kind: "cancelled" };
  // Enqueue repeats preflight because the index may have changed since validation.
  const submitted = await steps.submit();
  if (submitted.kind === "problems") return { kind: "problems", stage: "submit" };
  return { kind: "started", id: submitted.id, position: submitted.position };
}
