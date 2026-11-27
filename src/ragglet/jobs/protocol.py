from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from ragglet.core.issues import Issue


class TaskKind(StrEnum):
    RUN = "run"
    BUILD = "build"


class TaskState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATES = frozenset({TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED})


@dataclass(frozen=True)
class TaskRef:
    kind: TaskKind
    id: str  # Run or build ID from the registry; tasks have no separate IDs.


@dataclass(frozen=True)
class TaskSpec:
    ref: TaskRef
    name: str  # Scenario or profile name for queue and header display.
    config: dict[str, Any]  # Validated config; the worker validates it again.
    run_dir: Path | None = None  # Run or build directory created by the registry on enqueue.


@dataclass(frozen=True)
class ProgressInfo:
    stage: str  # queries | corpus | hnsw (ready target collections)
    done: int
    total: int
    first_at: datetime  # First progress event, used for the UI's remaining-time estimate.
    updated_at: datetime


@dataclass(frozen=True)
class TaskFailure:
    type: str  # Exception class name.
    message: str
    qid: str | None = None  # Core exception __notes__.
    title: str | None = None  # ValidationError issues from preflight at worker startup.
    hint: str | None = None
    issues: tuple[Issue, ...] = ()


@dataclass(frozen=True)
class TaskStatus:
    ref: TaskRef
    name: str
    state: TaskState
    position: int | None  # Queue position, starting at 1; None outside the queue.
    enqueued_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    progress: ProgressInfo | None
    failure: TaskFailure | None


@dataclass(frozen=True)
class LogChunk:
    text: str
    next_offset: int
    complete: bool  # Task finished and log fully read.


class TaskFinished(Exception):
    """Cancellation requested for an already finished task."""


class JobManager(Protocol):
    """
    Run one task at a time, update the registry on each transition, and retain progress and logs.
    """

    async def submit(self, spec: TaskSpec) -> TaskStatus: ...

    async def status(self, ref: TaskRef) -> TaskStatus | None:
        """Return None for unknown tasks, e.g. those completed before server restart."""
        ...

    async def cancel(self, ref: TaskRef) -> TaskStatus:
        """
        Remove queued tasks, interrupt running workers, or raise TaskFinished for finished tasks.
        """
        ...

    async def log(self, ref: TaskRef, offset: int = 0, limit: int = 65536) -> LogChunk: ...

    async def queue(self) -> list[TaskStatus]:
        """Return the current task followed by queued tasks in order."""
        ...
