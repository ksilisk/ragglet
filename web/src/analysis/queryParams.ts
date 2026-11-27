/** Persist query filters under their API parameter names. Omit defaults; changing a filter resets the page and selected query. */
export interface QueryFilters {
  repeat: number;
  outcome: string | null;
  miss_at: number | null;
  min_total_ms: number | null;
  q: string;
  sort: string | null;
  offset: number;
  k: number | null; // Metric-column k; null uses the default.
  qid: string | null; // Query selected in the detail panel.
}

export const DEFAULT_FILTERS: QueryFilters = { repeat: 0, outcome: null, miss_at: null, min_total_ms: null, q: "", sort: null, offset: 0, k: null, qid: null };

const KEYS = Object.keys(DEFAULT_FILTERS) as Array<keyof QueryFilters>;
/** These display options do not reset the page or selected query. */
const VIEW_KEYS = new Set<keyof QueryFilters>(["offset", "qid", "k"]);

const int = (v: string | null) => (v !== null && /^\d+$/.test(v) ? Number(v) : null);
const float = (v: string | null) => (v !== null && v !== "" && Number.isFinite(Number(v)) ? Number(v) : null);

export function readFilters(params: URLSearchParams): QueryFilters {
  const outcome = params.get("outcome");
  return {
    repeat: int(params.get("repeat")) ?? 0,
    outcome: outcome === "ok" || outcome === "timeout" || outcome === "error" ? outcome : null,
    miss_at: int(params.get("miss_at")) || null,
    min_total_ms: float(params.get("min_total_ms")),
    q: params.get("q") ?? "",
    sort: params.get("sort") || null,
    offset: int(params.get("offset")) ?? 0,
    k: int(params.get("k")) || null,
    qid: params.get("qid") || null,
  };
}

/** Preserve unrelated URL keys such as tab and omit default values. */
export function writeFilters(params: URLSearchParams, patch: Partial<QueryFilters>): URLSearchParams {
  const next = new URLSearchParams(params);
  const changesFilter = Object.keys(patch).some((key) => !VIEW_KEYS.has(key as keyof QueryFilters));
  const merged: Partial<QueryFilters> = { ...patch };
  if (changesFilter) {
    if (!("offset" in patch)) merged.offset = 0;
    if (!("qid" in patch)) merged.qid = null;
  }
  for (const key of KEYS) {
    if (!(key in merged)) continue;
    const value = merged[key];
    if (value === null || value === undefined || value === "" || value === DEFAULT_FILTERS[key]) next.delete(key);
    else next.set(key, String(value));
  }
  return next;
}

/** Link from overview or quality to the queries tab with a filter. */
export function queriesSearch(patch: Partial<QueryFilters>): string {
  return `?${writeFilters(new URLSearchParams({ tab: "queries" }), patch).toString()}`;
}
