"""
One task process: python -m ragglet.jobs.worker <task directory>. Read task.json, invoke the core
and write progress.json/result.json. stdout and stderr become task.log. Normally launched by the
manager; manual execution is supported for debugging.
"""
from __future__ import annotations

import asyncio
import os
import signal
import sys
import threading
import time
import traceback
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any

import anyio

from ragglet.core.issues import ValidationError
from ragglet.jobs import files
from ragglet.jobs.protocol import ProgressInfo, TaskFailure, TaskKind, TaskSpec, TaskState

# Ignore SIGINT: terminal Ctrl-C reaches both processes, and the server cancels the task.

CANCEL_SIGNALS = (signal.SIGTERM, signal.SIGINT)
CANCELLED_CODE = 143  # 128 + SIGTERM
MESSAGE_LIMIT = 2000
PARENT_CHECK_S = 2.0
ORPHAN_GRACE_S = 10.0


class Cancelled(Exception):
    """Task cancellation by signal, including manager shutdown or parent death."""


class ThrottledProgress:
    """
    Throttle core progress writes to interval, except the first event per stage and completion.
    Never raise: callback errors would fail the query and stop the run.
    """

    def __init__(self, path: Path, interval: float = 1.0, clock: Callable[[], float] = time.time):
        self._path = path
        self._interval = interval
        self._clock = clock
        self._stage: str | None = None
        self._done = self._total = 0
        self._first_at = self._last_at = self._written_at = 0.0

    def __call__(self, stage: str, done: int, total: int) -> None:
        now = self._clock()
        new_stage = stage != self._stage
        if new_stage:
            self._stage, self._first_at = stage, now
        self._done, self._total, self._last_at = done, total, now
        if new_stage or done >= total or now - self._written_at >= self._interval:
            self._written_at = now
            try:
                files.write_json(self._path, files.progress_to_json(self.last))
            except OSError:
                pass  # Missing progress is preferable to a failed measurement.

    @property
    def last(self) -> ProgressInfo | None:
        """Return the latest callback, not the latest disk write, for final_progress."""
        if self._stage is None:
            return None
        return ProgressInfo(self._stage, self._done, self._total,
                            datetime.fromtimestamp(self._first_at, UTC), datetime.fromtimestamp(self._last_at, UTC))


Operation = Callable[[TaskSpec, ThrottledProgress], dict[str, Any] | None]


def _raise_cancelled(signum: int, frame: FrameType | None) -> None:
    raise Cancelled(signal.Signals(signum).name)


async def cancellable[T](fn: Callable[[], Awaitable[T]]) -> T:
    """
    Cancel the scope on signal. The core unwinds at the next await and closes clients in finally;
    synchronous code and active thread calls finish first. No task group is used, so core exceptions
    propagate without ExceptionGroup wrapping.
    """
    loop = asyncio.get_running_loop()
    with anyio.CancelScope() as scope:
        for sig in CANCEL_SIGNALS:
            loop.add_signal_handler(sig, scope.cancel)
        try:
            return await fn()
        finally:
            for sig in CANCEL_SIGNALS:
                loop.remove_signal_handler(sig)
                signal.signal(sig, _raise_cancelled)  # asyncio would restore the default signal handler.
    raise Cancelled("signal")


def run(spec: TaskSpec, progress: ThrottledProgress) -> None:
    from ragglet.bench.run_scenario import run_scenario
    from ragglet.config.scenario import ScenarioConfig

    assert spec.run_dir is not None
    cfg = ScenarioConfig.model_validate(spec.config)
    # Write core artifacts into the task directory.
    cfg = cfg.model_copy(update={"run": cfg.run.model_copy(update={"artifacts_dir": str(spec.run_dir.parent)})})
    anyio.run(cancellable, partial(run_scenario, cfg, progress=progress, run_id=spec.run_dir.name))


def build(spec: TaskSpec, progress: ThrottledProgress) -> dict[str, Any]:
    from ragglet.config.index_profile import IndexProfileConfig
    from ragglet.indexing.build_index import build_index

    res = build_index(IndexProfileConfig.model_validate(spec.config), progress=progress)
    return {"documents": res.documents, "index": res.index}


OPERATIONS: Mapping[TaskKind, Operation] = {TaskKind.RUN: run, TaskKind.BUILD: build}


def watch_parent(interval: float = PARENT_CHECK_S, grace: float = ORPHAN_GRACE_S) -> None:
    """
    Detect parent death through a changed ppid after adoption by init/launchd. Cancel as for
    SIGTERM, then force exit after grace so orphan workers cannot occupy the stand. Checking ppid
    avoids PID-reuse races.
    """
    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(interval)
        print(f"parent process {parent} is gone: cancelling the task", file=sys.stderr, flush=True)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(grace)
        os._exit(CANCELLED_CODE)

    threading.Thread(target=watch, name="ragglet-parent-watch", daemon=True).start()


def failure_of(e: Exception) -> TaskFailure:
    if isinstance(e, ValidationError):
        return TaskFailure(type="ValidationError", message=e.title, title=e.title, hint=e.hint, issues=tuple(e.issues))
    qid = next((note.removeprefix("qid=") for note in getattr(e, "__notes__", ()) if note.startswith("qid=")), None)
    message = str(e)
    if len(message) > MESSAGE_LIMIT:
        message = message[:MESSAGE_LIMIT] + " …"
    return TaskFailure(type=type(e).__name__, message=message, qid=qid)


def _duration(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds < 60 else f"{int(seconds // 60)} min {int(seconds % 60)} s"


def _finish(spec: TaskSpec, progress: ThrottledProgress, started: float, outcome: files.Outcome) -> None:
    signal.pthread_sigmask(signal.SIG_BLOCK, CANCEL_SIGNALS)  # Write the complete outcome.
    assert spec.run_dir is not None
    outcome = files.Outcome(outcome.state, outcome.failure, progress.last, outcome.result)
    files.write_outcome(spec.run_dir, outcome)
    summary = str(outcome.state)
    if outcome.failure is not None:
        summary += f": {outcome.failure.type}: {outcome.failure.message}"
    elif outcome.state is TaskState.CANCELLED and (last := progress.last) is not None:
        summary += f" at {last.stage} {last.done} / {last.total}"
    print(f"== {summary} after {_duration(time.monotonic() - started)} ==", flush=True)


def main(argv: Sequence[str] | None = None, operations: Mapping[TaskKind, Operation] = OPERATIONS) -> int:
    for sig in CANCEL_SIGNALS:  # Install before imports so early signals also count as cancellation.
        signal.signal(sig, _raise_cancelled)
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m ragglet.jobs.worker <task dir>", file=sys.stderr)
        return 2
    spec = files.read_task(Path(args[0]))
    watch_parent()
    progress = ThrottledProgress(Path(args[0]) / files.PROGRESS)
    started = time.monotonic()
    print(f"== {spec.ref.kind} {spec.ref.id} ({spec.name}) started "
          f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}, pid {os.getpid()} ==", flush=True)
    try:
        result = operations[spec.ref.kind](spec, progress)
    except Cancelled:
        _finish(spec, progress, started, files.Outcome(TaskState.CANCELLED))
        return CANCELLED_CODE
    except ValidationError as e:  # Repeat preflight at worker startup.
        print(e, file=sys.stderr, flush=True)
        _finish(spec, progress, started, files.Outcome(TaskState.FAILED, failure_of(e)))
        return 2
    except Exception as e:
        traceback.print_exception(e)
        _finish(spec, progress, started, files.Outcome(TaskState.FAILED, failure_of(e)))
        return 1
    _finish(spec, progress, started, files.Outcome(TaskState.COMPLETED, result=result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
