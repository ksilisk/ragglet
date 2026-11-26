# Ragglet with a native Qdrant cluster

[Русский](README.md) · [Documentation](../../docs/en/README.md)

This example starts two Qdrant 1.17.0 peers and a Ragglet server with its UI on a
private Docker network. Ragglet connects only to `peer-a:6333`. Qdrant distributes
`cluster_demo` across two shards, with one copy each. `single` in the profile and
scenario means one application endpoint. Both Qdrant ports stay inside Compose.

## Run from the repository root

You need Docker Engine 25+ with Compose 2.20.2+ (Docker Desktop on macOS)
and Hugging Face access for the first model download.
On Linux, set `export RAGGLET_UID=$(id -u) RAGGLET_GID=$(id -g)` so the container can
write results. From the repository root:

```sh
mkdir -p results/cluster-smoke
RAGGLET_COMMIT=$(git rev-parse HEAD) docker compose -f docker/cluster/compose.yaml up --build -d --wait
docker compose -f docker/cluster/compose.yaml exec -T ragglet python verify.py
```

The check waits for both peers to discover each other. Through Ragglet's HTTP API,
it validates the profile, builds the index, validates the scenario, and runs retrieval.
Repeating it rebuilds only this example's collection. Build and run IDs are printed.
Checks are saved in `results/cluster-smoke/checks/<run-id>.json`, with artifacts in
`results/cluster-smoke/<run-id>/`.

The demo has 50 documents and 100 judged queries. Each document becomes one point.
The check reads shard placement from both peers, requires an active nonempty shard
on each, and compares point counts with the corpus and Ragglet's index catalog.
For every query, it compares the Parquet top-10 with qrels. The number of distinct
relevant documents found must exceed the largest shard's capacity. With one copy,
this confirms that both peers contributed results. It also checks query coverage,
outcomes, and Qdrant text retrieval for query details. Exit code 0 means all checks passed.

## Inspect in the browser

Open the [stand](http://127.0.0.1:18727/). Change the port with `RAGGLET_CLUSTER_PORT`.

1. In indexes, `cluster_demo` should be ready with 50 points. The UI shows Ragglet's
   connection address; peer IDs, shards, and per-peer counts are in the check JSON.
2. Open the printed `native_cluster` run. Compare nDCG@10 and Recall@10 with the JSON,
   allowing for rounding. Expect 100 successful queries, no timeouts, and no errors.
3. In queries, open `q001` and request text for `rag_overview_definition_and_pipeline`.
   The detail panel shows rank, qrels grade, and Qdrant text.
4. Repeating the run creates a new registry entry from its scenario snapshot.
   Rebuilding the collection can make old chunk text unavailable; saved metrics and IDs remain.

Stop the example and remove its private network while preserving data:

```sh
docker compose -f docker/cluster/compose.yaml down
```

Both peers run on one Docker host. This checks index building, retrieval, and result
inspection with available peers. Replication, peer loss, and load scaling need separate scenarios.
