# Results and comparison

[Documentation](README.md) · [Русский](../ru/results.md)

A run keeps one ID from queue submission to completion.
The `/runs/<id>` page shows progress, logs, errors, or results.

## Web UI

| Tab | Contents |
|---|---|
| Overview | Main metrics, conditions, stage latency, and repeats |
| Quality | Metrics by k, doc/chunk levels, and misses |
| Latency and load | Percentiles, latency distribution, timeline, outcomes, and caches |
| Queries | Filters, retrieved results, relevance, and chunk text; requires saved per-query files |
| Conditions | Dataset, index, configuration, and environment from the manifest |

### Quality

The table and chart show how nDCG, Recall, and MRR change with retrieval depth k.
The example uses hybrid retrieval on NFCorpus, document-level metrics, and two repeats.

![NFCorpus hybrid retrieval quality: metric table and chart by k](../assets/screenshots/en/run-quality.jpg)

### Query details

Open a query row to compare retrieved results with reference documents (qrels)
and inspect a retrieved chunk's text. NFCorpus queries and documents remain
in English regardless of the interface language.

![The maple syrup query: reference documents, retrieved chunks, and result text](../assets/screenshots/en/query-detail.jpg)

Chunk text in query details may be fetched from the current Qdrant collection.
After rebuilding it, text may become unavailable; saved metrics and IDs remain.
Older runs may lack newer diagnostic fields.

### Run comparison

On the runs page, select two to six records and compare them.
The first run is the baseline. The comparison shows comparability, configuration
differences, metrics, and charts. Export charts as SVG/PNG with a light background,
and tables as CSV.

Below is a comparison of vector and hybrid retrieval using the same NFCorpus index.
These are results from specific runs, not a guarantee of better quality or speed.

![Vector versus hybrid retrieval: quality, latency, and throughput](../assets/screenshots/en/run-comparison.jpg)

## CLI

Replace `<id>` with an ID from the run output or list:

```sh
./ragglet runs list --scenario nfcorpus_vector -n 10
./ragglet runs show <id>
./ragglet runs queries <id> --miss -k 10 -n 20
./ragglet runs files <id>
./ragglet runs export <id> --zip -o /tmp
```

`run` waits for completion; `--no-wait` only queues the task.
Ctrl-C while waiting cancels the server task. Use `--tag` to label a series:

```sh
./ragglet run nfcorpus_vector --tag baseline-study --no-wait
./ragglet queue
./ragglet runs list --tag baseline-study
```

`log <id> --follow` follows the task log; `cancel <id>` cancels the task.
`--json` prints the API response. Exit codes: 0 for success, 1 for task failure/cancellation,
2 for configuration, data, or index errors, and 3 for an unreachable server.
Ctrl-C terminates the client with SIGINT (usually shell exit code 130).

## Artifacts

Files live on the server in `results/<id>/` (change the root with
`RAGGLET_ARTIFACTS_DIR`). The ID includes the scenario name and enqueue time.
With `run.artifacts_group`, the path is `results/<group>/<id>/`.
All four bundled examples use separate groups. The registry reads both layouts.

| File | Contents |
|---|---|
| `run.json` | Registry state and record metadata |
| `scenario.snapshot.yaml`, `.json` | Normalized run configuration |
| `manifest.json` | Data hashes, model revisions, index, and environment |
| `per_query.repeat<N>.csv` / `.parquet` | Query rows when `save_per_query: true` |
| `summary.csv`, `.json` | Metrics for each repeat |
| `summary.aggregate.csv`, `.json` | Mean/std/min/max across repeats |
| `task.json`, `task.log`, `progress.json`, `result.json` | Worker task, log, progress, and outcome |

File availability depends on state: queued or failed runs may lack some artifacts.
API/CLI exports exclude internal `task.json`, `progress.json`, and `result.json`;
these are available only in the server directory. `task.log` is exported.
Index build directories live in `results/builds/`.

## Comparability

Quality comparison requires matching `dataset.corpus_sha256` and `dataset.eval_sha256`.
Changed data means a different experimental basis. The UI compares the entire manifest
`dataset` section: different IDs or revisions also trigger a warning, even with matching hashes.
If a run lacks a manifest, only scenarios are compared, without a comparability verdict.

Comparison groups differences as follows:

- `data`: dataset differences; quality is not comparable;
- `config`: scenario, index, and reranker; the settings under study;
- `env`: run and build environment; a possible source of latency differences.

Differences in `system`, `compute`, or `services` make latency noncomparable under UI rules.
Even without warnings, examine repeats and variability: matching metadata does not establish
a statistically significant effect. Mean repeat p95 is not the pooled query p95.

At startup, older runs without `run.json` are imported if they have a readable
`scenario.snapshot.json` and a directory name matching `<name>_<YYYYMMDDTHHMMSSZ>[-N]`.
They are completed when `summary.aggregate.csv` exists, or `RunIncomplete` otherwise.
Import leaves the source files unchanged.
