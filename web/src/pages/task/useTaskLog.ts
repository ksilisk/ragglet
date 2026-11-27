import { useEffect, useRef, useState } from "react";
import { api, unwrap, type S } from "../../api/client";
import { POLL } from "../../api/queries";
import { stripAnsi } from "../../lib/ansi";

/** Limit in-memory log size; the full log remains in task.log. */
export const LOG_CAP = 1 << 20;

export interface TaskLog {
  text: string;
  truncated: boolean;
  complete: boolean;
  error: unknown;
}

/** Read task logs by next_offset, polling active tasks every two seconds and draining completed logs immediately. Strip ANSI sequences. */
export function useTaskLog(kind: S["TaskKind"], id: string, active: boolean): TaskLog {
  const [state, setState] = useState<TaskLog>({ text: "", truncated: false, complete: false, error: null });
  const offset = useRef(0);
  const activeRef = useRef(active);
  activeRef.current = active;

  useEffect(() => {
    let stopped = false;
    let timer: number | undefined;
    offset.current = 0;
    setState({ text: "", truncated: false, complete: false, error: null });

    const tick = async () => {
      try {
        const chunk =
          kind === "run"
            ? await unwrap(api.GET("/v1/runs/{run_id}/log", { params: { path: { run_id: id }, query: { offset: offset.current } } }))
            : await unwrap(api.GET("/v1/builds/{build_id}/log", { params: { path: { build_id: id }, query: { offset: offset.current } } }));
        if (stopped) return;
        offset.current = chunk.next_offset;
        setState((prev) => {
          let text = prev.text + stripAnsi(chunk.text);
          let truncated = prev.truncated;
          if (text.length > LOG_CAP) {
            text = text.slice(text.length - LOG_CAP);
            text = text.slice(text.indexOf("\n") + 1);
            truncated = true;
          }
          return { text, truncated, complete: chunk.complete, error: null };
        });
        if (chunk.complete) return; // Task completed and log fully read.
        // Continue immediately after a chunk; wait for new lines after an empty response.
        const more = chunk.text.length > 0 && (!activeRef.current || chunk.text.length >= 32 * 1024);
        timer = window.setTimeout(tick, more ? 0 : POLL.log);
      } catch (error) {
        if (stopped) return;
        setState((prev) => ({ ...prev, error }));
        timer = window.setTimeout(tick, POLL.log * 2);
      }
    };
    void tick();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [kind, id]);

  return state;
}
