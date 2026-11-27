import createClient from "openapi-fetch";
import { translate } from "../i18n/i18n";
import type { components, paths } from "./schema";

export type S = components["schemas"];
export type Problem = S["Problem"];
export type ProblemIssue = S["ProblemIssue"];

// Resolve fetch at request time so tests can replace it.
export const api = createClient<paths>({
  baseUrl: typeof window !== "undefined" ? window.location.origin : "",
  fetch: (request) => globalThis.fetch(request),
});

/** Non-2xx responses contain Problem; status 0 means the API is unreachable. */
export class ApiProblem extends Error {
  readonly status: number;
  readonly problem: Problem;

  constructor(status: number, problem: Problem) {
    super(problem.title);
    this.name = "ApiProblem";
    this.status = status;
    this.problem = problem;
  }

  get issues(): ProblemIssue[] {
    return this.problem.issues;
  }

  has(code: string): boolean {
    return this.problem.issues.some((issue) => issue.code === code);
  }
}

export function isProblem(body: unknown): body is Problem {
  return typeof body === "object" && body !== null && "title" in body && Array.isArray((body as Problem).issues);
}

export function problemOf(title: string, message: string, code = "http.error"): Problem {
  return { title, hint: null, issues: [{ code, severity: "error", path: null, where: null, message }] };
}

interface FetchResult {
  data?: unknown;
  error?: unknown;
  response: Response;
}

/** Unwrap openapi-fetch into data or ApiProblem. Parse all error bodies as Problem, including 422 responses declared as HTTPValidationError. */
export async function settle<T>(request: Promise<FetchResult>): Promise<{ data: T; status: number }> {
  let result: FetchResult;
  try {
    result = await request;
  } catch (e) {
    const reason = e instanceof Error ? e.message : String(e);
    throw new ApiProblem(0, problemOf(translate("API недоступен"), translate("Запущен ли сервер (python3 ragglet start)? {reason}", { reason }), "network.error"));
  }
  const { response } = result;
  if (!response.ok) {
    const body = result.error;
    throw new ApiProblem(
      response.status,
      isProblem(body) ? body : problemOf(`HTTP ${response.status}`, typeof body === "string" && body ? body : response.statusText),
    );
  }
  return { data: result.data as T, status: response.status };
}

export async function unwrap<T>(request: Promise<{ data?: T; error?: unknown; response: Response }>): Promise<T> {
  return (await settle<T>(request)).data;
}
