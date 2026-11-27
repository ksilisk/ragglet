# Quick start

[Documentation](README.md) · [Русский](../ru/quickstart.md)

## Docker mode

You need Git, Python 3.9+, and Docker. On Linux, use Engine 25+ and Compose 2.20.2+.
On macOS, use Docker Desktop 4.34+ with
**Settings → Resources → Network → Enable host networking** enabled; select
**Apply & restart** after changing it. The first build and model download need internet access.

```sh
git clone https://github.com/ksilisk/ragglet.git
cd ragglet
./ragglet start --docker --open
```

The launcher builds the server with its UI, starts Qdrant and Redis, and opens
the [interface](http://127.0.0.1:8000). Computation inside the container uses CPU.
On Windows, run the client as `py ragglet`; use WSL with Docker for the environment
covered by this guide.

## First run

1. On the stand page, build the `nfcorpus` index, confirm collection recreation,
   and wait for the build to finish.
2. Open `nfcorpus_vector` and start the run.
3. Once it finishes, explore the overview, quality, and query tabs.
   A successful run has a completed state and a populated metric summary.

The same workflow through the CLI:

```sh
./ragglet build nfcorpus --dry-run
./ragglet build nfcorpus
./ragglet run nfcorpus_vector --dry-run
./ragglet run nfcorpus_vector
./ragglet runs list
```

`build` recreates its target collections. `--dry-run` checks inputs without
loading models or recreating collections. The first HF dataset check may download
the dataset. The examples need no provider keys.

## Two indexes, four scenarios

| Index | Scenarios | Comparison |
|---|---|---|
| `nfcorpus` | `nfcorpus_vector`, `nfcorpus_hybrid` | Vector retrieval versus vector + BM25 with RRF |
| `scifact` | `scifact_vector`, `scifact_rerank` | Vector retrieval versus the same retrieval with a cross-encoder |

NFCorpus retrieves publications for questions about nutrition and health; SciFact retrieves
scientific evidence for claims. Both datasets are in English and downloaded from Hugging Face.
The full `test` split is used: 323 queries for NFCorpus and 300 for SciFact.
Both indexes use `all-MiniLM-L6-v2`, 800-character chunks with 120-character overlap,
and separate collections. Reranking also downloads `cross-encoder/ms-marco-MiniLM-L-6-v2`.

After the first NFCorpus run, launch its second scenario. Build the SciFact index before its runs:

```sh
./ragglet run nfcorpus_hybrid
./ragglet build scifact
./ragglet run scifact_vector
./ragglet run scifact_rerank
```

On the runs page, select the two scenarios for one dataset and compare them.
Look at nDCG@10, Recall@10, MRR@10, and p95 latency. Each scenario runs two repeats
with one query at a time; a quality improvement is not guaranteed.
Compare quality only within the same dataset's pair.

The stand after running the scenarios: service status, queue, and task history.

![Ragglet stand with completed NFCorpus and SciFact runs](../assets/screenshots/en/stand.jpg)

Results are grouped by `run.artifacts_group`:
`results/nfcorpus_vector/<id>/`, `results/nfcorpus_hybrid/<id>/`,
`results/scifact_vector/<id>/`, `results/scifact_rerank/<id>/`.
Each new run gets a separate directory.

## Native mode

If the Docker stand is running, first run `./ragglet stop --services`.
A repeated `start` reuses a responding server rather than switching modes.

To use a host accelerator, install Python 3.12+, uv, Node.js 22+, and Docker
for local Qdrant and Redis:

```sh
./ragglet start --open
```

The launcher prepares `.venv` from `uv.lock`, builds the UI, and starts the server
in the background. Without uv, it can install through Python 3.12+, but dependency
versions are not pinned. If Node.js is missing or the UI build fails, the API
still works. The run manifest records the device used.

## Manage the stand

```sh
./ragglet status
./ragglet queue
./ragglet stop
./ragglet stop --services
```

`stop` stops the server; `stop --services` also stops its local services.
The client asks for confirmation when tasks are present.
Indexes, results, and the model cache are preserved.

In Docker, the server can write to `configs/` and `results/`; `datasets/` is read-only.
Indexes, Redis data, and the Hugging Face cache use volumes. On Linux, the launcher
passes the user's UID/GID. Native mode logs are saved as `results/server.log`,
`results/env.log`, and `results/web.log`.

For existing Qdrant and Redis services, start with `--no-services` and set their
addresses in the profile and scenario. Set `RAGGLET_QDRANT_ENDPOINTS` and
`RAGGLET_REDIS_URL` before starting to show them in the UI. Point the client at
another server with `--api URL` or `RAGGLET_API_URL`.

Next: [your own data](datasets.md), [scenario configuration](configuration.md),
and [interpreting results](results.md).
