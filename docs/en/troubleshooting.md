# Troubleshooting

[Documentation](README.md) · [Русский](../ru/troubleshooting.md)

## Server unreachable

For `cannot reach the ragglet server` (exit code 3), run `./ragglet status`, then
start the server in the intended mode. Use `--api URL` for a different address.

Native mode logs: `results/server.log`, `results/env.log`, `results/web.log`.
For Docker:

```sh
docker compose -f docker/docker-compose.yaml logs ragglet
```

On macOS, check **Enable host networking** in Docker Desktop and restart it.
For port conflicts, stop the other stand using that port first.

## API works but the UI does not open

In native mode, check Node.js 22+ and `results/web.log`.
Stop the server and retry `./ragglet start --open`.
For direct server launches, `RAGGLET_UI_DIR` must point to an existing `web/dist`.

## Index incompatible with the scenario

`Index is not compatible with scenario` means the corpus, model, normalization,
or storage layout differs, or the build is incomplete.
Run `run <scenario> --dry-run` first, correct the reported fields,
then rebuild the intended profile with `build <profile>`.
A build recreates collections, so check the selected profile first.

`index.not_green` means Qdrant is still optimizing the collection.
Wait for `green` before measuring; results during optimization
may not be representative.

## Dataset errors or an oversized index

Check the file and line in the diagnostics: IDs must be unique, and qrels must refer
to existing documents and queries. See [datasets](datasets.md) for the format.

If chunk counts are excessive, check `chunk_size` and `chunk_overlap`.
For whole documents, use `method: none` without those fields;
account for the model's input length limit.

## Cache misses or retrieval failures

Redis is required when `cache.embedding` is enabled; check its scenario address.
LRU is cleared before each repeat, so unique query texts produce no hits.
Warm embedding caches require separate runs with a shared namespace.

`allow_partial` applies to failures during search, not preflight:
all sources must be available and compatible before a run starts.
Check `./ragglet log <id>` and [outcome metrics](metrics.md#query-outcomes) for details.

## File edits rejected or results noncomparable

A 409 on save means the file changed after you read it. Reload it
and apply the edit to the latest version.

Different datasets make quality noncomparable; different devices and services
can make latency noncomparable. Check the conditions tab and
[comparison rules](results.md#comparability).
