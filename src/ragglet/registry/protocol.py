from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from ragglet.bench.plan import RunPlan
from ragglet.core.issues import Issue
from ragglet.jobs.protocol import JobManager, ProgressInfo, TaskFailure, TaskRef, TaskState
from ragglet.storage.layout import StorageTarget

Origin = Literal["api", "import"]  # import denotes a legacy artifact directory without run.json.


@dataclass(frozen=True)
class NewRun:
    name: str
    scenario_id: str | None  # Library scenario reference supplied in the request.
    scenario: dict[str, Any]  # cfg.model_dump(), identical to scenario.snapshot.
    etag: str  # Scenario text SHA-256; reruns use the matching library revision for change detection.
    tags: list[str]
    dataset: str  # label
    collection: str  # primary target
    plan: RunPlan
    warnings: list[Issue]  # Preflight result at enqueue time.


@dataclass(frozen=True)
class RunMetrics:
    """Run-list metrics from summary.aggregate.json, without recomputation."""

    repeats: int | None
    means: dict[str, float]  # Summary column to <col>_mean_over_repeats, excluding NaN.


@dataclass(frozen=True)
class RunRecord:
    id: str  # <name>_<enqueue UTC>[-N], also the run directory name.
    run_dir: Path
    name: str
    scenario_id: str | None
    scenario: dict[str, Any]
    etag: str | None  # None for imports without scenario text.
    tags: list[str]
    dataset: str
    collection: str
    plan: RunPlan | None  # None for imports without enqueue-time preflight.
    warnings: list[Issue]
    state: TaskState
    enqueued_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    failure: TaskFailure | None = None
    final_progress: ProgressInfo | None = None  # Final progress, including cancelled or failed tasks.
    origin: Origin = "api"  # Not persisted in run.json: imports have no registry file.
    metrics: RunMetrics | None = None  # Derived from summary.aggregate.json; not stored in run.json.


@dataclass(frozen=True)
class NewBuild:
    name: str  # Profile ID.
    profile_id: str | None  # Library profile reference supplied in the request.
    profile: dict[str, Any]
    etag: str
    dataset: str
    targets: list[StorageTarget]  # Collections to recreate.
    warnings: list[Issue]


@dataclass(frozen=True)
class BuildRecord:
    id: str  # <profile ID>_<enqueue UTC>[-N].
    build_dir: Path  # Directory for build.json and task files; passed to TaskSpec as run_dir.
    name: str
    profile_id: str | None
    profile: dict[str, Any]
    etag: str
    dataset: str
    targets: list[StorageTarget]
    warnings: list[Issue]
    state: TaskState
    enqueued_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    failure: TaskFailure | None = None
    final_progress: ProgressInfo | None = None
    result: dict[str, Any] | None = None  # Document count and written metadata.


@dataclass(frozen=True)
class TaskChange:
    """State-transition fields updated by the manager; None leaves a field unchanged."""

    state: TaskState | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    failure: TaskFailure | None = None
    final_progress: ProgressInfo | None = None
    result: dict[str, Any] | None = None


@dataclass(frozen=True)
class RunQuery:
    """Run-list filters."""

    scenario_id: str | None = None
    name: str | None = None
    state: TaskState | None = None
    tag: str | None = None
    since: datetime | None = None
    until: datetime | None = None
    offset: int = 0
    limit: int = 50
    dataset: str | None = None  # hf:BeIR/nfcorpus matches any revision; @revision selects one.
    collection: str | None = None
    text: str | None = None  # Substring in ID, name, description, tags, dataset or collection.
    sort: str = "-enqueued_at"  # RUN_SORT_KEYS entry; prefix - for descending, nulls always last.
    k: int = 10  # Cutoff for nDCG and recall columns.


@dataclass(frozen=True)
class BuildQuery:
    profile_id: str | None = None
    state: TaskState | None = None
    offset: int = 0
    limit: int = 50
    dataset: str | None = None
    collection: str | None = None  # Match among build targets.
    since: datetime | None = None
    until: datetime | None = None
    text: str | None = None
    sort: str = "-enqueued_at"


@dataclass(frozen=True)
class QueryFilter:
    repeat: int = 0
    outcome: str | None = None
    offset: int = 0
    limit: int = 100
    miss_at: int | None = None  # First relevant document ranks below k or is absent.
    min_total_ms: float | None = None
    text: str | None = None  # Substring in qid or query.
    sort: str | None = None  # Artifact column or first_relevant_rank; None preserves file order.
    fields: tuple[str, ...] | None = None  # Requested row columns; unknown columns are skipped.


@dataclass(frozen=True)
class Page[T]:
    items: list[T]
    total: int


@dataclass(frozen=True)
class QueryPage(Page[dict[str, Any]]):
    repeat: int
    repeats: list[int]  # Repeats with recorded artifacts.
    source: str  # "per_query.repeat0.parquet"
    columns: list[str]  # Available columns; legacy formats have fewer.


@dataclass(frozen=True)
class RunSummary:
    repeats: list[dict[str, Any]] = field(default_factory=list)  # summary.json
    aggregate: dict[str, Any] = field(default_factory=dict)  # summary.aggregate.json


@dataclass(frozen=True)
class Artifact:
    name: str
    size: int
    modified_at: datetime


class RegistryError(Exception):
    """Expected artifact-read failure; the API returns a Problem with this status and code."""

    def __init__(self, status: int, code: str, message: str, path: str | None = None):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.path = path  # Affected query parameter.


class Registry(Protocol):
    """Persistent records for all runs and builds."""

    async def create_run(self, new: NewRun) -> RunRecord:
        """Reserve a unique ID, appending -2, -3, etc. on collision."""
        ...

    async def create_build(self, new: NewBuild) -> BuildRecord: ...

    async def update(self, ref: TaskRef, change: TaskChange) -> None: ...

    async def get_run(self, run_id: str) -> RunRecord | None: ...

    async def get_build(self, build_id: str) -> BuildRecord | None: ...

    async def list_runs(self, query: RunQuery) -> Page[RunRecord]: ...

    async def list_builds(self, query: BuildQuery) -> Page[BuildRecord]: ...

    async def summary(self, run_id: str) -> RunSummary | None: ...

    async def manifest(self, run_id: str) -> dict[str, Any] | None: ...

    async def artifacts(self, run_id: str) -> list[Artifact]: ...

    async def queries(self, run_id: str, query: QueryFilter) -> QueryPage:
        """
        Raise RegistryError for missing per-query artifacts, repeats, filter columns or unreadable
        files.
        """
        ...

    async def query_row(self, run_id: str, repeat: int, qid: str) -> dict[str, Any] | None:
        """Return the full per-query row including lists and text, or None for an unknown qid."""
        ...

    async def recover(self, jobs: JobManager) -> None:
        """On startup, finalize queued/running records unknown to the manager."""
        ...
