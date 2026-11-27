# Ragglet

**Reproducible experiments with retrieval in RAG.**

[Русский](README.md) · [Documentation](docs/en/README.md) · [Quick start](docs/en/quickstart.md)

Ragglet helps compare retrieval quality and speed: build an index, adjust a scenario,
run an experiment, and inspect the results in a web UI. Each run keeps its
configuration, metrics, and environment metadata together.

![NFCorpus run overview: retrieval quality, latency, and experiment conditions](docs/assets/screenshots/en/run-overview.jpg)

## Features

- BEIR datasets from local files or Hugging Face.
- Qdrant search, hybrid retrieval with BM25, and fusion across multiple sources.
- Reranking, context assembly, and optional answer generation.
- nDCG, Recall, MRR, latency, throughput, and cache analytics.
- Run comparison in the UI; chart, table, and raw result exports.
- One REST API for the web UI, CLI, and scripts.

## Your first experiment

You need Git, Python 3.9+ for the launcher, and Docker with Compose.
On Linux, use Docker Engine 25+ and Compose 2.20.2+; on macOS, use Docker Desktop 4.34+
with **Settings → Resources → Network → Enable host networking** enabled.
The first build and model download need internet access.

```sh
git clone https://github.com/ksilisk/ragglet.git
cd ragglet
./ragglet start --docker --open
```

In the UI, build the `nfcorpus` index, open `nfcorpus_vector`, and run it.
Confirm collection recreation and wait for the build before starting the scenario. NFCorpus downloads
from Hugging Face; no provider keys are needed. Open [localhost:8000](http://127.0.0.1:8000).

The same experiment from the terminal:

```sh
./ragglet build nfcorpus
./ragglet run nfcorpus_vector
./ragglet stop --services
```

Results are saved in `results/nfcorpus_vector/`; stopping the stand preserves indexes and data.
To use a host accelerator, see [native mode](docs/en/quickstart.md#native-mode).

The bundled HF examples are **NFCorpus** (vector/hybrid) and **SciFact**
(vector/rerank). [Run and compare all four scenarios](docs/en/quickstart.md#two-indexes-four-scenarios).

## Result analysis

The table and chart show retrieval quality at different result depths.
The example uses hybrid retrieval on NFCorpus.

![NFCorpus hybrid retrieval quality: metrics and chart by k](docs/assets/screenshots/en/run-quality.jpg)

Run comparison shows changes in quality, latency, and throughput.
Below are vector and hybrid retrieval using the same index; the values describe these runs.
See the [results guide](docs/en/results.md) for details.

![Comparison of vector and hybrid retrieval on NFCorpus](docs/assets/screenshots/en/run-comparison.jpg)

## How it works

```mermaid
flowchart LR
    UI[Web UI] --> API[REST API]
    CLI[CLI and scripts] --> API
    API --> Worker[Queue and worker]
    Worker --> Index[Index build]
    Worker --> Run[Experiment]
    Index --> Qdrant[(Qdrant)]
    Run --> Qdrant
    Run --> Results[Metrics and artifacts]
```

## Repository layout

| Path | Purpose |
|---|---|
| `ragglet` | CLI and local stand launcher |
| `Dockerfile`, `compose.yaml` | Image build and service setup |
| `configs/indexes/`, `configs/scenarios/` | Two index profiles and four scenarios |
| `src/ragglet/` | Server and execution core |
| `web/` | Web UI |
| `tests/` | Python tests and fixtures; UI tests live in `web/src/` |
| `docs/ru/`, `docs/en/` | Russian and English guides |

`datasets/` holds local data; `results/` holds results and logs. Neither directory is tracked in Git.

## Documentation and examples

| Task | Guide |
|---|---|
| Prepare your data and scenario | [Datasets](docs/en/datasets.md), [configuration](docs/en/configuration.md) |
| Understand and compare results | [Metrics](docs/en/metrics.md), [results](docs/en/results.md) |
| Automate experiments | [REST API](docs/en/api.md) |
| Change the code | [Architecture](docs/en/architecture.md), [development](docs/en/development.md) |
| Diagnose an error | [Troubleshooting](docs/en/troubleshooting.md) |

Ragglet is a research stand for retrieval benchmarks. Qdrant is the supported storage
backend; generated answer quality is not evaluated. The API has no authentication
and listens on a local address by default.

License: [MIT](LICENSE).
