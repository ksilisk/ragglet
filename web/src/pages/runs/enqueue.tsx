import type { ReactNode } from "react";
import { ApiProblem, api, settle, type Problem, type ProblemIssue, type S } from "../../api/client";
import type { CheckStep } from "../../editor/launch";
import { translate, useT } from "../../i18n/i18n";
import { fmtDataset, fmtNumber } from "../../lib/format";
import { IssueList } from "../../ui/ProblemView";

export type DryRun = { ok: true; check: S["RunCheck"] } | { ok: false; problem: Problem };
export type Enqueue = { ok: true; accepted: S["RunAccepted"] } | { ok: false; problem: Problem };

/** Dry-run scenario text: 200 returns preflight; 422 returns issues. */
export async function dryRunScenario(scenario: string, scenarioId: string | null): Promise<DryRun> {
  try {
    const { data } = await settle<S["RunCheck"]>(api.POST("/v1/runs", { body: { scenario, scenario_id: scenarioId, dry_run: true, tags: [] } }));
    return { ok: true, check: data };
  } catch (e) {
    if (e instanceof ApiProblem && e.status === 422) return { ok: false, problem: e.problem };
    throw e;
  }
}

/** Enqueue after server preflight; 202 returns the run ID. */
export async function enqueueScenario(scenario: string, scenarioId: string | null): Promise<Enqueue> {
  try {
    const { data } = await settle<S["RunAccepted"]>(api.POST("/v1/runs", { body: { scenario, scenario_id: scenarioId, dry_run: false, tags: [] } }));
    return { ok: true, accepted: data };
  } catch (e) {
    if (e instanceof ApiProblem && e.status === 422) return { ok: false, problem: e.problem };
    throw e;
  }
}

export function checkStep(result: DryRun): CheckStep<S["RunCheck"]> {
  return result.ok ? { kind: "ok", warnings: result.check.warnings, report: result.check } : { kind: "problems" };
}

/** Compact preflight summary: dataset, queries, repeats and load. */
export function planLine(check: S["RunCheck"]): string {
  const load = Object.entries(check.plan.load)
    .map(([key, value]) => (key === "type" ? String(value) : `${key} ${String(value)}`))
    .join(" ");
  const plan = translate("{queries} запросов × {repeats} = {total}", { queries: fmtNumber(check.dataset.queries), repeats: check.plan.repeats, total: fmtNumber(check.plan.total) });
  return `${fmtDataset(check.dataset.label)} · ${plan} · ${load}`;
}

/** Warning confirmation dialog content. */
export function WarningsBody({ warnings, check }: { warnings: ProblemIssue[]; check: S["RunCheck"] }): ReactNode {
  const t = useT();
  return (
    <>
      <span>{t("Dry-run прошёл: {plan}.", { plan: planLine(check) })}</span>
      <span>
        <b>{t("Предупреждения preflight:")}</b>
      </span>
      <IssueList issues={warnings} />
    </>
  );
}
