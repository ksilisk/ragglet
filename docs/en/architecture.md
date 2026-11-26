# Architecture

[Documentation](README.md) · [Русский](../ru/architecture.md)

The stand combines a server, task queue, and computation core. Both the CLI and web UI
use one REST API; runs from either client appear in the same registry.

```mermaid
flowchart TD
    CLI[CLI: ragglet] --> API[FastAPI]
    UI[React UI] --> API
    API --> Library[YAML library]
    API --> Registry[File registry]
    API --> Queue[Queue: one task]
    Queue --> Worker[Separate worker process]
    Worker --> Build[build_index]
    Worker --> Run[run_scenario]
    Build --> Qdrant[(Qdrant)]
    Run --> Qdrant
    Run --> Redis[(Redis)]
    Worker --> Artifacts[Result files]
    Registry --> Artifacts
```

## Execution

The API checks inputs and creates a task record. The manager executes tasks
sequentially, each in a fresh process, separating model state and run failures.
Within one run, the load model can execute several queries concurrently.

The core is a Python library: `build_index` and `run_scenario` support dry-run
and a progress callback. Configuration and data errors are returned as `Issue` lists.
The API translates them into HTTP responses; the CLI renders readable diagnostics.

The server and worker communicate through files in the task directory. Cancellation
sends SIGTERM, then SIGKILL after `cancel_grace_s`. An unexpected worker exit without a result
produces `WorkerCrashed`. A graceful server shutdown gives unfinished tasks `ServerShutdown`;
after a crash, leftover queued/running records become `ServerRestart`.

The registry keeps `run.json` for runs and `build.json` for builds, creating an in-memory index at startup.
Lists use this index; heavy per-query files are loaded on demand.
The registry needs no separate database.

## Query path

Retrieval cache lookup → embedding → search → fusion → reranking → context → generation → metrics.
Reranking, context, and generation are optional. A retrieval cache hit skips embedding
and search, but later enabled stages still execute.

Network calls are asynchronous. Local embedding, BM25, and reranking use serialized
calls in worker threads, leaving the event loop available for network work.
Cancellation cannot instantly stop an already running local model call:
it may finish after the budget expires.

## Code map

| Directory / file | Responsibility |
|---|---|
| [ragglet](../../ragglet) | Standard-library CLI and local stand management |
| [api](../../src/ragglet/api) | HTTP, YAML library, response schemas, service overview |
| [jobs](../../src/ragglet/jobs), [registry](../../src/ragglet/registry) | Queue, worker, registry, artifact reading |
| [config](../../src/ragglet/config), [datasets](../../src/ragglet/datasets) | Schemas, sources, data validation |
| [indexing](../../src/ragglet/indexing), [storage](../../src/ragglet/storage) | Indexing and placement |
| [bench](../../src/ragglet/bench) | Preparation, load, query loop, evaluation, summaries |
| [retrieval](../../src/ragglet/retrieval), [stores](../../src/ragglet/stores) | Sources, fusion, timing, failures |
| [cache](../../src/ragglet/cache), [core/lanes.py](../../src/ragglet/core/lanes.py) | Caching and local computation queues |
| [rerank](../../src/ragglet/rerank), [context](../../src/ragglet/context), [generation](../../src/ragglet/generation) | Optional stages |
| [web/src](../../web/src) | React UI, scenario editor, charts, comparison |

Extend load models through `LOAD_MODELS` and dataset sources through `SOURCES`.
When adding capabilities, update preflight, meta API, UI, and documentation.
See [development](development.md) for the workflow.
