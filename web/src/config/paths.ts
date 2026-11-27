// API field path, e.g. retrieval.sources[1].params.

export type PathSeg = string | number;
export type Path = PathSeg[];

const SEGMENT = /([^.[\]]+)|\[(\d+)\]/g;

export function parsePath(path: string): Path {
  const out: Path = [];
  for (const match of path.matchAll(SEGMENT)) {
    out.push(match[2] !== undefined ? Number(match[2]) : match[1]!);
  }
  return out;
}

export function formatPath(path: readonly PathSeg[]): string {
  let out = "";
  for (const seg of path) {
    if (typeof seg === "number") out += `[${seg}]`;
    else out += out ? `.${seg}` : seg;
  }
  return out;
}

/** Replace list indices with [] to obtain a path pattern. */
export function patternOf(path: readonly PathSeg[]): string {
  return formatPath(path).replace(/\[\d+\]/g, "[]");
}

export function getAt(data: unknown, path: readonly PathSeg[]): unknown {
  let cur: unknown = data;
  for (const seg of path) {
    if (cur === null || typeof cur !== "object") return undefined;
    cur = (cur as Record<string | number, unknown>)[seg];
  }
  return cur;
}
