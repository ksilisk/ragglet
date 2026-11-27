import type { ProblemIssue } from "../api/client";
import { formatPath, parsePath, patternOf } from "./paths";

/** Map config paths to form sections. Attach issues to the exact field, nearest parent group, root section, or default section. */
export interface Registry<Section extends string = string> {
  sections: ReadonlyArray<{ id: Section; title: string }>;
  /** Map path patterns and section roots to sections. */
  anchors: Readonly<Record<string, Section>>;
  /** Route unknown or missing paths to the dataset and index section. */
  fallback: Section;
  /** Header section (name, description, tags), without a navigation marker. */
  header?: Section;
}

export interface BoundIssue extends ProblemIssue {
  section: string;
  /** Field or group path for an issue; null limits it to the section and panel. */
  anchor: string | null;
}

export function bindIssue(issue: ProblemIssue, registry: Registry): BoundIssue {
  if (!issue.path) return { ...issue, section: registry.fallback, anchor: null };
  const segs = parsePath(issue.path);
  for (let len = segs.length; len >= 1; len -= 1) {
    const prefix = segs.slice(0, len);
    const section = registry.anchors[patternOf(prefix)];
    if (section) return { ...issue, section, anchor: formatPath(prefix) };
  }
  return { ...issue, section: registry.fallback, anchor: null };
}

export function bindIssues(issues: readonly ProblemIssue[], registry: Registry): BoundIssue[] {
  return issues.map((issue) => bindIssue(issue, registry));
}

/** Edits after validation make field issues stale. */
export function isStale(anchor: string | null, touched: ReadonlySet<string>): boolean {
  if (anchor === null) return false;
  for (const path of touched) {
    if (anchor === path || anchor.startsWith(`${path}.`) || anchor.startsWith(`${path}[`)) return true;
  }
  return false;
}

export type SectionMark = "error" | "warning" | null;

export function sectionMarks(issues: readonly BoundIssue[]): Map<string, SectionMark> {
  const marks = new Map<string, SectionMark>();
  for (const issue of issues) {
    if (issue.severity === "error") marks.set(issue.section, "error");
    else if (!marks.get(issue.section)) marks.set(issue.section, "warning");
  }
  return marks;
}

/** Stable field DOM ID for focus and scrolling from the problems panel. */
export function fieldDomId(path: string): string {
  return `f-${path.replace(/[^A-Za-z0-9_-]/g, "_")}`;
}
