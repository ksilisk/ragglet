# Configuration

[Documentation](README.md) · [Русский](../ru/configuration.md)

An **index profile** defines data, chunking, the encoder, and index placement.
A **scenario** defines retrieval, load, and metrics. Library files live in
`configs/indexes/` and `configs/scenarios/`; the UI, CLI, and API manage them.

## Getting started

After the [quick start](quickstart.md), change one setting in an existing scenario.
For example, copy `nfcorpus_vector` and open it:

```sh
./ragglet scenarios new my_run --from nfcorpus_vector
./ragglet scenarios edit my_run
```

Set `artifacts_group: my_run` and add `load: {type: closed, concurrency: 4}` under `run`, save the file,
and close the editor. `edit` uses `$VISUAL` or `$EDITOR`, defaulting to `vi`
on macOS/Linux. You can also open and edit the scenario in the UI.

```sh
./ragglet scenarios check my_run
./ragglet run my_run
```

The new run uses the existing NFCorpus index; no profile changes or rebuild are needed.
For your own corpus, follow [dataset setup](datasets.md#connect-a-dataset).
The `profiles` group provides the same actions for index profiles.
`build` and `run` accept either a library ID or a YAML file path.
Library saves use an `etag` version: a concurrent edit causes a conflict.

## Index profile

| Field | Purpose |
|---|---|
| `id` | Profile name |
| `dataset` | Source, ID, and optional [dataset](datasets.md) revision |
| `chunking` | `recursive` (by characters, default 800/120) or `none` |
| `embedding` | SentenceTransformers model, `revision`, `normalize`, `batch_size` |
| `storage` | Qdrant address, collection, and placement |
| `index_params` | `distance`: cosine/dot/euclid; HNSW: `m`, `ef_construct` |

For `recursive`, overlap must be smaller than chunk size; `none` forbids
`chunk_size` and `chunk_overlap`. Model revision and corpus metadata are written
to the collection when the build finishes.


## Scenario

| Section | Purpose and main options |
|---|---|
| `name`, `description`, `tags` | Name, description, and labels |
| `dataset` | Source, ID, `revision`, `split`, `limit` |
| `storage`, `embedding` | Index and encoder; must match the build |
| `retrieval` | `strategy`, `top_k`, `async`, `sources`, `merge`, `failure_policy` |
| `rerank` | `enabled`, `provider`, `model`, `revision`, `input_top_k`, `output_top_n` |
| `context` | `enabled`, `policy`, `max_tokens`, `threshold`, `include_metadata` |
| `generation` | `enabled`, `provider`, `model`, URL, key variable name, saved output |
| `cache` | Redis embeddings and retrieval LRU |
| `run`, `seed` | Repeats, shuffling, row persistence, and load model |
| `timeouts` | Query and stage budgets in milliseconds |
| `metrics` | Quality metrics, latency stages, and percentiles |
| `output` | `format`: csv/parquet/both; `include_debug_fields` is reserved |

Full schemas and defaults are available from a running server:

```sh
curl -s http://127.0.0.1:8000/v1/meta/scenario
curl -s http://127.0.0.1:8000/v1/meta/index-profile
```

Responses include JSON Schema, defaults, and lists of implemented capabilities.
A schema may recognize a reserved option that preflight rejects:
only Qdrant is currently supported; `cascade` is not implemented.

## Retrieval and placement

`single` uses the first vector source, or the primary backend if `sources` is empty.
`fanout_merge` queries the listed sources and combines their results.
`async: true` runs retrieval concurrently; `false` runs it sequentially.
Fanout supports at most one BM25 source (`kind: keyword`); keyword-only `single` is unsupported.

| `merge.method` | Ranking rule |
|---|---|
| `rrf` | Sum of `weight / (rrf_k + rank)`; default `rrf_k: 60` |
| `weighted_sum` | Weighted sum of scores; `normalize: minmax` or `none` |
| `interleave` | Round-robin results; `interleave_weighted: true` accounts for weights |

Weights must be finite and nonnegative; fanout needs at least one positive weight.
A zero weight removes the fusion contribution but does not skip the source request.
Local duplicate `chunk_id` values are removed before fusion. RRF and weighted sum
combine matching chunks; `deduplicate` controls cross-source repetitions for interleave.
Min-max normalizes each local list; equal scores, including singleton lists,
produce zeros.

The `nfcorpus_hybrid` scenario combines vector retrieval and BM25 through RRF:

![Hybrid retrieval settings: vector, BM25, and RRF fusion](../assets/screenshots/en/hybrid-configuration.jpg)

`storage.mode` controls index placement: `single`, `sharded`, or `replicated`.
The latter two require at least two `backends`. Shards are selected by hashing
`routing.key`: `chunk_id` or `doc_id`. Retrieval sources select a backend explicitly
with `params.backend_ref`; the storage mode does not choose a retrieval strategy.

A native Qdrant cluster remains one endpoint to Ragglet (`single`).

## Failures and timeouts

`failure_policy: strict` requires all sources. `allow_partial` merges responses
from available sources; at least one successful source must have a positive weight.
An empty response from a working source counts as success.

`retrieval_ms` limits waiting for sources; merge is included in retrieval latency
and the `total_ms` budget. A total timeout prevents a partial answer.
`rerank_ms` and `llm_ms` limit their respective stages.
All sources must pass the preflight check before execution.
See [metrics](metrics.md#query-outcomes) for error classification and partial response accounting.

## Reranking, context, and generation

Reranking supports `cross_encoder` (requires a model) and `noop`.
Evaluation depth is limited by `retrieval.top_k`, `rerank.input_top_k`, and `rerank.output_top_n`:
each `metrics.quality.k` value must fit every applicable limit.

The `top_n` context policy selects chunks in order within the budget; `threshold` filters
by score, and `adaptive` by min-max scores of the current candidates. A cross-encoder supplies
its own scores. Without reranking or with `noop`, context uses fused RRF/weighted sum scores
or raw single/interleave scores. Thresholds are not equivalent across these scales.

`max_tokens` is a soft budget based on whitespace-separated words, excluding added metadata.
The first selected chunk is kept whole even if it exceeds the budget.
If filtering removes all candidates, the code tries the first original chunk.
This is not a strict LLM token limit.

Generation requires enabled context and a `model`; providers are `noop` and
`openai_compatible`. For an external provider, set `base_url` and `api_key_env`,
the server environment variable holding its key. The question and context are sent
to the provider. `generation.save` controls prompt, answer, and raw_response persistence.

## Load and caches

Scenario fragment with four concurrent queries:

```yaml
run:
  repeats: 3
  shuffle: true
  load:
    type: closed
    concurrency: 4
seed: 42
```

Each `closed` worker takes its next query after finishing the previous one.
Network operations run concurrently; local models handle one call per model at a time,
so their queueing time is included in latency.

Enable caching with `cache.enabled: true` and at least one layer:
`embedding` (`type: redis`, `endpoint`, `ttl_seconds`) or
`retrieval` (`type: memory_lru`, `size`). The retrieval cache is checked first;
a hit skips embedding and search.

Each repeat clears the LRU and Redis keys owned by the run.
For warm embedding starts, execute two separate runs with the same
`cache.embedding.namespace` and `run.repeats: 1`. Ragglet never clears a shared namespace;
TTL or an incomplete first run can leave some queries uncached.

The server replaces scenario `run.artifacts_dir` with `RAGGLET_ARTIFACTS_DIR`.
Optional `run.artifacts_group` selects a subdirectory within that root: ASCII letters,
digits, `_`, and `-`, starting with a letter or digit. Set your own group when copying
an example to keep its results separate. Omitting it preserves the flat directory layout.
`output.format` applies to per-query files; summaries are always saved as CSV and JSON.
See [results](results.md) for artifacts and comparison.
