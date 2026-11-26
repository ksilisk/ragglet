# REST API

[Documentation](README.md) · [Русский](../ru/api.md)

The API is the shared entry point for the CLI, UI, and scripts.
Start the stand in Docker or native mode using the [quick start](quickstart.md).
[Swagger UI](http://127.0.0.1:8000/v1/docs) and
[OpenAPI](http://127.0.0.1:8000/v1/openapi.json) describe the installed version's contract.
There is no authentication; the server listens on `127.0.0.1:8000` by default.

## Validate and run

Pass configuration as a **YAML string**, not a path on the client machine.
This example needs `curl` and `jq`; it validates a scenario without running an experiment:

```sh
jq -n --rawfile s configs/scenarios/nfcorpus_vector.yaml \
  '{scenario: $s, dry_run: true}' | \
  curl -sS http://127.0.0.1:8000/v1/runs \
    -H 'Content-Type: application/json' --data-binary @-
```

`dry_run: true` responds synchronously: 200 with a plan or 422 with problems.
Without dry-run, successful submission returns 202 and an ID for reading state,
progress, and results. The first HF dataset check may download the dataset.

Index builds use `POST /v1/builds` with `profile` instead of `scenario`.
A normal build recreates target collections; a dry-run does not.
A build check returning 200 confirms valid inputs, not Qdrant availability:
inspect `targets[].reachable`. A run check requires an available, complete index.
The stand executes one task at a time; others wait in the queue.

## Main routes

All paths below start with `/v1`.

| Method and path | Purpose |
|---|---|
| `GET /stand`, `/indexes`, `/datasets` | Stand, collections, and available datasets |
| `GET /meta/scenario`, `/meta/index-profile` | JSON Schema, defaults, implemented capabilities |
| `GET/POST /scenarios`, `/index-profiles` | List and create library files |
| `GET/PUT/DELETE /scenarios/{id}`, `/index-profiles/{id}` | Read, edit, and delete a file |
| `POST /runs`, `/builds` | Validate or enqueue a task |
| `GET /tasks` | Active task and queue |
| `GET /runs`, `/builds` | Filtered, paginated registry |
| `GET /runs/{id}`, `/builds/{id}` | State and progress |
| `POST /runs/{id}/cancel`, `/builds/{id}/cancel` | Cancel |
| `GET /runs/{id}/log`, `/builds/{id}/log` | Log with an `offset` parameter |
| `GET /runs/compare?ids=a,b` | Compare 2–6 runs |
| `GET /runs/{id}/queries` | Query rows |
| `GET /runs/{id}/queries/{qid}` | Query details |
| `GET /runs/{id}/artifacts` | List files |
| `GET /runs/{id}/artifacts/{name}`, `/runs/{id}/artifacts.zip` | Download a file or archive |

Use `?include=summary,manifest,scenario` for a run's heavier fields.
Run lists support `state`, `scenario`, `tag`, `sort`, `offset`, `limit`, and other
OpenAPI filters. Per-query options include `repeat`, `outcome`, `miss_at`,
`min_total_ms`, `q`, and `fields`, such as `fields=qid,lat_total_ms`.

The library returns YAML and an `etag`. Submit an edit with the version you read;
a mismatch returns 409 and requires rereading the file.

## Errors

Application errors use `{title, hint, issues}`. Each issue has
`code`, `severity`, `path`, `where`, and `message`: `path` identifies a configuration
field; `where` points to external data, such as a qrels line.
422 indicates an input problem. An already submitted task reports execution failure
through its `failed` state, so a successful POST alone does not establish success.

## Server settings

Set environment variables or a `.env` file in the server's working directory.
Relative paths resolve from that directory. These are native defaults;
the launcher supplies the built UI directory.
With `./ragglet start`, set the address through `--host` and `--port`:
they override `RAGGLET_HOST` and `RAGGLET_PORT`. Docker launches allow only a local
bind address; `--port` changes the port.

| Variable | Default |
|---|---|
| `RAGGLET_HOST`, `RAGGLET_PORT` | `127.0.0.1`, `8000` |
| `RAGGLET_QDRANT_ENDPOINTS` | `http://localhost:6333`; comma-separated for multiple addresses |
| `RAGGLET_REDIS_URL` | `redis://localhost:6379/0`; an empty value hides Redis in the UI |
| `RAGGLET_SCENARIOS_DIR` | `configs/scenarios` |
| `RAGGLET_INDEX_PROFILES_DIR` | `configs/indexes` |
| `RAGGLET_ARTIFACTS_DIR`, `RAGGLET_BUILDS_DIR` | `results`, `results/builds` |
| `RAGGLET_DATASET_ROOTS` | `datasets`; comma-separated for multiple directories |
| `RAGGLET_UI_DIR` | Unset; no static UI served |
| `RAGGLET_PROBE_TIMEOUT_S` | `2`; service probe budget |
| `RAGGLET_CANCEL_GRACE_S` | `10`; wait after SIGTERM before SIGKILL |

These Qdrant/Redis addresses serve the stand overview; retrieval uses scenario addresses.
Client options `--api` and `RAGGLET_API_URL` select a server rather than configure it.
Container mode does not automatically forward arbitrary host variables:
add extra settings to the Compose `environment` section.
