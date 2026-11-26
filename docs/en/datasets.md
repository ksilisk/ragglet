# Datasets

[Documentation](README.md) · [Русский](../ru/datasets.md)

Ragglet uses BEIR: a document corpus, queries, and relevance judgments.
See [tests/fixtures/datasets/demo](../../tests/fixtures/datasets/demo) for a complete example.

## Format

```text
my-dataset/
  corpus.jsonl
  queries.jsonl
  qrels/test.tsv
```

`corpus.jsonl` contains one document per line:

```json
{"_id": "d1", "title": "Cache", "text": "A cache stores results of previous computations."}
```

`queries.jsonl` contains one query per line:

```json
{"_id": "q1", "text": "What is a cache for?"}
```

`qrels/test.tsv` is a **TAB**-separated table with a header:

```text
query-id	corpus-id	score
q1	d1	1
```

A positive score marks a relevant document. Judgments refer to `corpus._id`,
not a chunk. Retrieved chunks are projected to documents; repeated documents
do not occupy additional positions in quality evaluation.

## Connect a dataset

The `datasets/` directory holds local data and is ignored by Git.
Put your directory in `datasets/my-dataset/`. With the local stand running,
create separate profile and scenario files (choose an unused name; this example uses `my_data`):

```sh
cp configs/indexes/nfcorpus.yaml configs/indexes/my_data.yaml
cp configs/scenarios/nfcorpus_vector.yaml configs/scenarios/my_data.yaml
```

Open the copies in your editor and change these fields:

| File | Fields and values |
|---|---|
| `configs/indexes/my_data.yaml` | `id: my_data`, `dataset.source: local`, `dataset.id: datasets/my-dataset`, `storage.collection: my_data` |
| `configs/scenarios/my_data.yaml` | `name: my_data`, `run.artifacts_group: my_data`, `dataset.source: local`, `dataset.id: datasets/my-dataset`, `storage.backend.collection: my_data` |

Set `dataset.source: local` in both files. A new collection name preserves the NFCorpus index:
changing the profile ID alone does not change its collection. Then run:

```sh
./ragglet build my_data --dry-run
./ragglet build my_data
./ragglet run my_data --dry-run
./ragglet run my_data
```

Validate the scenario after the build: it needs a completed index.
Find the result on the runs page or with `./ragglet runs list`.

A scenario also accepts `split: test` and `limit`, the maximum number of queries
(default: 2000). Queries with positive judgments are first sorted by qid;
`limit` takes the first N before shuffling, rather than a random sample.
Paths resolve on the server from its working directory,
which is the repository root for a standard launch.

For Hugging Face, replace the `dataset` section in both files with:

```yaml
dataset:
  source: hf
  id: BeIR/nfcorpus
```

Files are downloaded to a cache. When qrels live in a separate `<id>-qrels` repository,
as with `BeIR/nfcorpus`, the revision is `<data_sha>+<qrels_sha>`; otherwise it is one commit.
To pin a version, copy `dataset.revision` from the manifest into the profile and scenario.
Local datasets do not accept `revision`; content hashes identify their version.

## Indexing and validation

`chunking.method: recursive` splits text by characters, using the size and overlap
in the profile. `none` indexes whole documents. An encoder may truncate long input
to its own limit, so `none` does not guarantee embedding the entire document.

Before a build, Ragglet checks the corpus, queries, and every qrels split for
duplicate IDs, malformed rows, missing documents/queries, and empty relevant documents.
Before a run, it checks the corpus and selected split. Diagnostics include file and line.

A run requires a complete index built from the same corpus, with the same model,
normalization, and storage layout. Rebuild after changing the corpus.
The query encoder revision comes from the completed collection's metadata.

See [metrics](metrics.md) for queries without positive judgments.
