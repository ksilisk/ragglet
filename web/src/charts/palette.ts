import type { Metric, Outcome, Stage } from "../analysis/summary";
import type { ChartTheme } from "./theme";

/** Stable entity colors: hiding a series or removing a run must not recolor others. Slots 0-5 map to --series-1..6. */
export const STAGE_SLOT: Record<Stage, number> = { embed: 0, retrieve: 1, merge: 2, rerank: 3, context: 4, generation: 5 };
export const METRIC_SLOT: Record<Metric, number> = { ndcg: 0, recall: 1, hit: 2, mrr: 3, precision: 4, r_cap: 5 };

/** Markers and line styles also distinguish series in grayscale. */
export const SYMBOLS = ["circle", "triangle", "rect", "diamond", "roundRect", "pin"] as const;
export const DASHES: Array<"solid" | number[]> = ["solid", [6, 4], [2, 3], [10, 3, 2, 3], [4, 2], [1, 3]];

/** Use dark text on light palette slots (orange, amber and pink). */
const LABEL_ON = ["#ffffff", "#15181d", "#ffffff", "#ffffff", "#15181d", "#15181d"];

export const slotColor = (theme: ChartTheme, slot: number) => theme.series[slot % theme.series.length]!;
export const slotSymbol = (slot: number) => SYMBOLS[slot % SYMBOLS.length]!;
export const slotDash = (slot: number) => DASHES[slot % DASHES.length]!;
export const labelOn = (slot: number) => LABEL_ON[slot % LABEL_ON.length]!;

/** Outcomes use state colors and redundant shape encoding. */
export function outcomeStyle(theme: ChartTheme, outcome: Outcome | string): { color: string; symbol: string } {
  if (outcome === "timeout") return { color: theme.warning, symbol: "triangle" };
  if (outcome === "error") return { color: theme.danger, symbol: "diamond" };
  return { color: theme.faint, symbol: "circle" };
}
