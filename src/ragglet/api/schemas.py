from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, StringConstraints, model_validator

from ragglet.api.problems import Problem, ProblemIssue, issues_out
from ragglet.config.errors import FieldError
from ragglet.jobs.protocol import ProgressInfo, TaskFailure, TaskKind, TaskState, TaskStatus
from ragglet.registry.protocol import BuildRecord, Origin, RunRecord

ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
ConfigId = Annotated[str, StringConstraints(pattern=ID_PATTERN)]


# Library


class CollectionRef(BaseModel):
    endpoint: str  # "http://localhost:6333"
    collection: str


class ConfigDocument(BaseModel):
    id: str
    yaml: str  # Original YAML, including comments.
    updated_at: datetime  # File mtime.
    etag: str  # First 16 hex characters of the content SHA-256.
    valid: bool
    problem: Problem | None = None  # Validation error for drafts.


class ConfigWrite(BaseModel):
    yaml: str
    etag: str | None = None  # Version being edited; None when creating a file.


class ScenarioCreate(BaseModel):
    """Exactly one of yaml or from_run is required."""

    yaml: str | None = None  # ID comes from name.
    from_run: str | None = None  # Run ID whose snapshot is copied.
    name: ConfigId | None = None  # Required with from_run.

    @model_validator(mode="after")
    def _one_source(self) -> ScenarioCreate:
        if (self.yaml is None) == (self.from_run is None):
            raise FieldError("yaml", "exactly one of yaml and from_run is required")
        if self.from_run is not None and self.name is None:
            raise FieldError("name", "name is required with from_run")
        return self


class IndexProfileCreate(BaseModel):
    yaml: str  # ID comes from the YAML id field.


class Pipeline(BaseModel):
    strategy: str
    sources: int
    rerank: bool
    context: bool
    generation: bool
    cache: bool
    concurrency: int | None
    repeats: int


class RunBrief(BaseModel):
    id: str
    state: TaskState
    enqueued_at: datetime
    ndcg_at_10: float | None = None  # doc_ndcg@10 averaged over repeats; None if absent from summary.


class BuildBrief(BaseModel):
    id: str
    state: TaskState
    enqueued_at: datetime


class ScenarioItem(BaseModel):
    id: str
    updated_at: datetime
    etag: str
    valid: bool
    description: str | None = None
    tags: list[str] = []
    dataset: str | None = None  # E.g. hf:BeIR/nfcorpus; None for drafts without a dataset.
    collections: list[CollectionRef] = []  # Storage targets.
    pipeline: Pipeline | None = None
    last_run: RunBrief | None = None


class IndexProfileItem(BaseModel):
    id: str
    updated_at: datetime
    etag: str
    valid: bool
    dataset: str | None = None
    chunking: str | None = None  # "recursive 800/120"
    embedding_model: str | None = None
    targets: list[CollectionRef] = []
    last_build: BuildBrief | None = None


# Metadata, stand, collections and datasets


class DatasetSourceMeta(BaseModel):
    id: str  # local | hf
    supports_revision: bool


class ScenarioMeta(BaseModel):
    json_schema: dict[str, Any]  # ScenarioConfig.model_json_schema()
    defaults: dict[str, Any]  # Includes default_factory values omitted from JSON Schema.
    load_models: dict[str, dict[str, Any]]  # run.load.type -> parameter JSON Schema.
    dataset_sources: list[DatasetSourceMeta]
    storage_backends: list[str]  # Supported implementations.
    retrieval_strategies: list[str]  # Supported implementations.
    metrics: dict[Literal["doc", "chunk"], list[str]]
    latency_steps: list[str]  # Stages with recorded lat_*_ms values.


class IndexProfileMeta(BaseModel):
    json_schema: dict[str, Any]
    defaults: dict[str, Any]
    dataset_sources: list[DatasetSourceMeta]
    storage_backends: list[str]


class ServiceStatus(BaseModel):
    url: str
    available: bool
    version: str | None = None
    error: str | None = None  # "ConnectError: All connection attempts failed"
    collections: int | None = None  # Qdrant only.


class ProgressOut(BaseModel):
    stage: str
    done: int
    total: int
    first_at: datetime
    updated_at: datetime

    @classmethod
    def build(cls, progress: ProgressInfo | None) -> ProgressOut | None:
        if progress is None:
            return None
        return cls(stage=progress.stage, done=progress.done, total=progress.total,
                   first_at=progress.first_at, updated_at=progress.updated_at)


class TaskItem(BaseModel):
    kind: TaskKind
    id: str
    name: str
    state: TaskState
    position: int | None
    progress: ProgressOut | None
    enqueued_at: datetime
    started_at: datetime | None

    @classmethod
    def build(cls, status: TaskStatus) -> TaskItem:
        return cls(
            kind=status.ref.kind, id=status.ref.id, name=status.name, state=status.state,
            position=status.position, progress=ProgressOut.build(status.progress),
            enqueued_at=status.enqueued_at, started_at=status.started_at,
        )


class StandStatus(BaseModel):
    qdrant: list[ServiceStatus]  # From the server's qdrant_endpoints setting.
    redis: ServiceStatus | None  # None when redis_url is unset.
    compute: dict[str, Any]  # Model execution device, e.g. {"device": "mps"}.
    system: dict[str, Any]
    commit: str | None
    python: str
    env: dict[str, bool]  # generation.api_key_env variable -> whether it is set.
    current: TaskItem | None
    queued: int


class CollectionItem(BaseModel):
    endpoint: str
    name: str
    state: Literal["ready", "optimizing", "incomplete", "foreign"]
    status: str  # green / yellow / grey / red
    points: int | None
    indexed_vectors: int | None
    segments: int
    params: dict[str, Any] | None  # None unless there is a single unnamed vector.
    ragglet: dict[str, Any] | None  # Complete Ragglet metadata; None if missing or incomplete.
    used_by: list[str]  # Scenarios using the collection as a storage target.
    profiles: list[str]  # Profiles that build the collection.


class IndexList(BaseModel):
    endpoints: list[ServiceStatus]
    collections: list[CollectionItem]


class LocalDataset(BaseModel):
    id: str  # Path suitable for dataset.id, e.g. datasets/my-dataset.
    splits: list[str]


class HfDataset(BaseModel):
    id: str  # "BeIR/nfcorpus"
    seen_in: list[str]  # "scenario:nfcorpus_hf", "profile:…", "collection:http://localhost:6333/nfcorpus_v1"


class DatasetList(BaseModel):
    local: list[LocalDataset]
    hf: list[HfDataset]


# Runs and builds


class RunRequest(BaseModel):
    scenario: str  # Scenario YAML content, never a file path.
    scenario_id: ConfigId | None = None  # Source library scenario reference for the registry.
    dry_run: bool = False
    tags: list[str] = []  # Run tags in addition to scenario.tags.


class BuildRequest(BaseModel):
    profile: str  # Profile YAML content.
    profile_id: ConfigId | None = None  # Source library profile reference for the registry.
    dry_run: bool = False


class RunPlanOut(BaseModel):
    repeats: int
    queries_per_repeat: int
    total: int  # Matches total in progress("queries", ...).
    load: dict[str, Any]  # {"type": "closed", "concurrency": 16}


class DatasetCheck(BaseModel):
    label: str  # "hf:BeIR/nfcorpus@b5026a0e…"
    revision: str | None
    split: str
    queries: int
    corpus_sha256: str
    eval_sha256: str


class TargetCheck(BaseModel):
    id: str
    endpoint: str
    collection: str
    status: str
    points: int | None
    indexed_vectors: int | None


class RunCheck(BaseModel):
    scenario: str  # name
    dataset: DatasetCheck
    index: dict[str, Any]  # Primary target's Ragglet metadata.
    params: dict[str, Any] | None  # Primary target's collection parameters.
    targets: list[TargetCheck]
    plan: RunPlanOut
    warnings: list[ProblemIssue]


class BuildTargetCheck(BaseModel):
    id: str
    endpoint: str
    collection: str
    reachable: bool
    error: str | None = None
    exists: bool | None = None  # None when the endpoint is unavailable.
    status: str | None = None
    points: int | None = None
    built_at: str | None = None  # From Ragglet metadata.
    index_profile_id: str | None = None
    used_by: list[str] = []  # Library scenarios.


class BuildCheck(BaseModel):
    profile: str
    dataset: str  # label
    corpus_sha256: str
    documents: int
    targets: list[BuildTargetCheck]
    warnings: list[ProblemIssue]


class RunAccepted(BaseModel):  # 202, Location: /v1/runs/{id}
    id: str
    state: TaskState
    position: int | None
    warnings: list[ProblemIssue]


class BuildAccepted(BaseModel):  # 202, Location: /v1/builds/{id}
    id: str
    state: TaskState
    position: int | None
    warnings: list[ProblemIssue]


class TaskErrorOut(BaseModel):
    type: str
    message: str
    qid: str | None = None
    problem: Problem | None = None  # Preflight failed again when the task started.

    @classmethod
    def build(cls, failure: TaskFailure | None) -> TaskErrorOut | None:
        if failure is None:
            return None
        problem = None
        if failure.title is not None:
            problem = Problem(title=failure.title, hint=failure.hint, issues=issues_out(failure.issues))
        return cls(type=failure.type, message=failure.message, qid=failure.qid, problem=problem)


Phase = Literal["preparing", "progress", "finishing"]


class _Live(BaseModel):
    """Run/build state merged from the registry and job manager."""

    state: TaskState
    phase: Phase | None = None  # Only while running.
    position: int | None = None
    progress: ProgressOut | None = None  # Frozen at completion for finished tasks.
    enqueued_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: TaskErrorOut | None = None


def live_fields(record: RunRecord | BuildRecord, status: TaskStatus | None) -> dict[str, Any]:
    state = status.state if status else record.state
    progress = (status.progress if status else None) or record.final_progress
    phase: Phase | None = None
    if state is TaskState.RUNNING:
        if progress is None:
            phase = "preparing"  # Preflight, model loading and BM25 indexing.
        elif progress.done < progress.total:
            phase = "progress"
        else:
            phase = "finishing"  # Writing summary or metadata.
    return {
        "state": state,
        "phase": phase,
        "position": status.position if status else None,
        "progress": ProgressOut.build(progress),
        "enqueued_at": record.enqueued_at,
        "started_at": (status.started_at if status else None) or record.started_at,
        "finished_at": (status.finished_at if status else None) or record.finished_at,
        "error": TaskErrorOut.build((status.failure if status else None) or record.failure),
    }


class RunSummaryOut(BaseModel):
    repeats: list[dict[str, Any]]
    aggregate: dict[str, Any]


ScenarioFile = Literal["unchanged", "changed", "deleted"]


class RunStatus(_Live):
    id: str
    scenario: str  # name
    scenario_id: str | None  # Source library scenario, if supplied.
    etag: str | None  # None for imported runs without original scenario YAML.
    origin: Origin  # Import: a legacy directory without a registry record.
    run_dir: str  # Server-side path: results/[<group>/]<id>, relative to its working directory.
    scenario_file: ScenarioFile | None = None  # Library file compared with its etag; None without a reference.
    plan: RunPlanOut | None  # None for imported runs without a preflight plan.
    dataset: str
    collection: str
    tags: list[str]
    warnings: list[ProblemIssue]  # Preflight results at enqueue time.
    summary: RunSummaryOut | None = None  # ?include=summary: raw summary.json and summary.aggregate.json.
    manifest: dict[str, Any] | None = None  # ?include=manifest
    scenario_yaml: str | None = None  # ?include=scenario: snapshot for rerunning or creating a scenario.


class BuildStatus(_Live):
    id: str
    profile: str
    profile_id: str | None
    etag: str
    build_dir: str  # Server-side build directory.
    dataset: str
    targets: list[CollectionRef]
    warnings: list[ProblemIssue]
    result: dict[str, Any] | None = None  # Document count and persisted metadata.
    profile_yaml: str | None = None  # ?include=profile


class CompareRun(BaseModel):
    """Run header and raw summary for comparison."""

    id: str
    scenario: str  # name
    state: TaskState
    enqueued_at: datetime
    dataset: str
    collection: str
    tags: list[str]
    has_manifest: bool
    summary: RunSummaryOut | None  # As in ?include=summary; None when unavailable.


class CompareDifference(BaseModel):
    kind: Literal["data", "config", "env"]
    path: str  # "scenario.rerank.enabled", "env.compute.device"
    values: list[Any]  # One value per run in ID order; None for missing keys.


class RunCompare(BaseModel):
    """Run differences from compare_trees and their comparability verdict."""

    runs: list[CompareRun]
    differences: list[CompareDifference]
    quality_comparable: bool | None  # No data differences; None if any manifest is missing.
    latency_comparable: bool | None  # No env.system, env.compute or env.services differences.
    confounders: list[str]  # Other env differences: commit, python, index.build_env.*.
    missing_manifest: list[str]  # Runs without manifests: only configs were compared.


class RunItem(BaseModel):
    """Run list row with summary columns; no per-query reads."""

    id: str
    scenario: str  # name
    scenario_id: str | None
    origin: Origin
    run_dir: str
    state: TaskState
    enqueued_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    duration_s: float | None  # finished_at − started_at
    dataset: str
    collection: str
    tags: list[str]  # Registry and scenario tags.
    repeats: int | None  # From summary.aggregate.
    ndcg: float | None  # doc_ndcg@k averaged over repeats.
    recall: float | None  # doc_recall@k
    p50_ms: float | None  # lat_total_p50
    p95_ms: float | None  # lat_total_p95
    qps: float | None  # throughput_qps
    timeout_rate: float | None


class RunList(BaseModel):
    k: int  # For nDCG and Recall.
    total: int
    items: list[RunItem]


class BuildItem(BaseModel):
    id: str
    profile: str
    profile_id: str | None
    build_dir: str
    state: TaskState
    enqueued_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    duration_s: float | None
    dataset: str
    targets: list[CollectionRef]
    documents: int | None  # From result.


class BuildList(BaseModel):
    total: int
    items: list[BuildItem]


class ArtifactOut(BaseModel):
    name: str
    size: int  # Bytes.
    modified_at: datetime


class QueryPageOut(BaseModel):
    repeat: int
    repeats: list[int]  # Available repeats, including partial results from failed runs.
    source: str  # "per_query.repeat0.parquet"
    columns: list[str]  # Available columns; older formats have fewer.
    total: int
    items: list[dict[str, Any]]  # Scalar per-query columns and first_relevant_rank; NaN becomes null.


class Availability(BaseModel):
    available: bool
    code: str | None = None  # Unavailability reason, e.g. dataset.changed, index.rebuilt or index.unreachable.
    message: str | None = None


class TruthDoc(BaseModel):
    doc_id: str  # From the row's truth_ids.
    doc_rank: int | None  # Rank in final_doc_ids; None if not retrieved.
    grade: int | None = None  # Dataset qrels grade; see QueryDetail.grades if None.
    title: str | None = None  # From the corpus if it still matches the run's dataset.


class ResultChunk(BaseModel):
    rank: int  # One-based position in final_ids.
    chunk_id: str
    doc_id: str  # Derived from the <doc_id>#<chunk_index> chunk ID contract.
    doc_rank: int | None  # Rank in final_doc_ids, used by document-level metrics.
    relevant: bool  # Whether doc_id appears in the row's truth_ids.
    rerank_score: float | None  # Matched by chunk_id in reranked_ids and rerank_scores.
    in_context: bool | None  # None when context is disabled.
    grade: int | None = None  # Document qrels grade; 0 means irrelevant.
    title: str | None = None  # Qdrant payload, falling back to the corpus document title.
    text: str | None = None  # Qdrant payload; see QueryDetail.texts if None.


class QueryDetail(BaseModel):
    qid: str
    repeat: int
    query: str
    row: dict[str, Any]  # Full per-query row: timings, metrics, context and answer.
    truth: list[TruthDoc]
    results: list[ResultChunk]  # Empty for runs without final_doc_ids.
    grades: Availability  # Grades and titles from the run's dataset.
    texts: Availability  # Chunk text from Qdrant while the collection matches the original build.


class LogChunkOut(BaseModel):
    text: str
    offset: int
    next_offset: int
    complete: bool


class RootInfo(BaseModel):
    api: str = "/v1"
    docs: str = "/v1/docs"

