# Two and three independent sources in Ragglet

[Русский](README.md) · [Documentation](../../docs/en/README.md)

This example starts three independent Qdrant instances and Ragglet. Each configuration
builds its own index from `tests/fixtures/datasets/demo`, distributing 50 documents by `doc_id`.
Each instance holds a distinct part of the index. Scenarios list vector sources under
`retrieval.sources`, each with its own `backend_ref`. Retrieval runs in parallel;
Ragglet merges the lists using RRF and returns ten documents.

## Reproduce

You need Docker Engine 25+ with Compose 2.20.2+ (Docker Desktop on macOS) and uv.
The first launch downloads the image and embedding model. Run from the repository root.
On Linux, first set `export RAGGLET_UID=$(id -u) RAGGLET_GID=$(id -g)`.

```sh
mkdir -p results/fanout-smoke
RAGGLET_COMMIT=$(git rev-parse HEAD) docker compose -f docker/fanout/compose.yaml up --build -d --wait
uv run --script docker/fanout/check.py
```

The check creates profiles and scenarios in this separate server's library.
Repeated execution rebuilds `fanout_2` and `fanout_3` collections in its containers.
It reads actual documents through each Qdrant API, checks corpus coverage and absence
of copies, then verifies source ordering in the combined top-10 for all 100 queries.
With equal weights and disjoint documents, each source's first result comes before
its second. Ties follow the scenario's source order.
For the first query, it also sends the same vector directly to each Qdrant and checks
all ten merged IDs against Ragglet's response.

After the two normal runs, the check runs the three-source configuration twice more.
After the first successful query, it pauses `source-c` for three seconds, then resumes it.
The retrieval budget is 600 ms. It checks complete results before and after the pause,
an empty timeout result with `strict`, and top-10 from A and B with `allow_partial`.
The number of affected queries depends on pause timing. These runs test a search-time
failure after successful index preflight.

In the [run registry](http://127.0.0.1:18728/runs), normal runs are tagged `healthy`;
paused-source runs are tagged `source-c-paused`. Open a query to inspect source statuses.
The latency tab shows source and fusion timings. A JSON report with run IDs and outcome
examples is saved in `results/fanout-smoke/checks/`. Set `RAGGLET_FANOUT_PORT` before
starting Compose to change the UI port.

Stop the example while preserving data:

```sh
docker compose -f docker/fanout/compose.yaml down
```
