# Metrics

[Documentation](README.md) · [Русский](../ru/metrics.md)

Quality is evaluated on the final list after enabled retrieval, reranking,
and context selection stages. Relevance comes from qrels; retrieval scores determine
ranking but do not replace judgments.

## Quality

A document is relevant if its qrels grade is positive. Only nDCG uses the grade's
magnitude. Unjudged documents count as nonrelevant.

| Metric | Meaning within the first k positions |
|---|---|
| `hit` | 1 if any relevant document was found, otherwise 0 |
| `recall` | Relevant documents found / all relevant documents |
| `r_cap` | Relevant documents found / min(k, all relevant documents) |
| `precision` | Relevant items / k |
| `mrr` | Reciprocal rank of the first relevant item; 0 if absent |
| `ndcg` | DCG / ideal DCG; position i contributes `rel(i) / log2(i + 1)` |

Example: A and D have grade 2; B and C have grade 1.
Results **X, B, A, Y, C** yield @5: Hit = 1, Recall = R_cap = 0.75,
Precision = 0.6, MRR = 0.5, nDCG ≈ 0.48.

`metrics.quality` sets `k`, `doc`, and `chunk`. The `doc` level collapses chunks
of the same document at their first occurrence. The `chunk` level evaluates unique
chunks using their document's relevance; hit, precision, and mrr are available.
Enable chunk evaluation when studying chunking or context selection.

Each k must not exceed `retrieval.top_k` or, with reranking,
`input_top_k` and `output_top_n`.
If projection produces fewer than k documents, evaluation still uses the specified k;
`doc_short@<k>_rate` reports the fraction of short lists.

Evaluation includes only queries with positive judgments in the selected split.
Queries with only nonpositive judgments produce a `qrels.no_relevant` warning;
queries absent from qrels are not included. A split without positive judgments is rejected.
Timeouts and errors among included queries remain in evaluation with zero quality.

Formulas match `pytrec_eval`, including linear gain for nDCG.
Published BEIR numbers may differ because of excluded queries without relevant documents,
tie ordering, chunking, and approximate search.

For example, a per-query metric is `doc_ndcg@10`; its summary field is
`doc_ndcg@10_mean`, and its aggregate field is `doc_ndcg@10_mean_mean_over_repeats`.

## Query outcomes

| `outcome` | Meaning |
|---|---|
| `ok` | The query completed its enabled stages; an empty result list is valid |
| `timeout` | A query or stage budget expired; `timeout_stage` identifies the stage |
| `error` | An expected source failure or a generation error |

With `strict`, a source timeout produces `timeout`; a connection failure or HTTP
502/503/504 produces `error`. `allow_partial` uses available results. If no usable
response remains, an unavailable source produces `error`; otherwise the result is `timeout`.
Other HTTP errors, data errors, and programming errors stop the run.

`retrieval_status` describes search separately: `complete`, `partial`, `failed`,
`cache_hit`, `not_run`. Values of `source_<i>_status` are `ok`, `timeout`, `unavailable`,
`cancelled`, and `not_started`.

A partial response has `outcome=ok` if later stages finish successfully.
It contributes to QPS and quality evaluation using the returned results.
`partial_count` and `partial_rate` count these responses, a subset of `ok`.
Only complete results enter the retrieval cache.

## Latency and throughput

Each repeat's totals are computed from query rows.

| Field | Rule |
|---|---|
| `lat_total_ms` | Full query duration, including timeouts and errors |
| `lat_<stage>_ms` | Completed stage duration; otherwise empty |
| `t_start_ms` | Query start relative to the repeat start |
| `wall_ms` | Maximum of `t_start_ms + lat_total_ms` |
| `throughput_qps` | `ok_count / (wall_ms / 1000)` |
| `<outcome>_count`, `<outcome>_rate` | Outcome count and fraction of all queries |
| `lat_<stage>_p<P>` | Percentile over nonempty stage measurements |

Stages are `embed`, `retrieve`, `rerank`, `context`, `generation`, and `total`.
`metrics.latency_steps` selects summaries; `metrics.percentiles` selects percentiles.
Percentiles use linear interpolation. A disabled stage does not have zero latency.

`summary.aggregate` records mean/std/min/max across repeats.
Mean repeat p95 is not the pooled sample's p95. With few queries, p99 is unstable;
with many timeouts, a percentile reflects the budget rather than successful response time.

## Sources and fusion

Index i identifies a source in this run's snapshot. `single` uses the first source
or an implicit vector source with index 0.

| Field | Measurement |
|---|---|
| `lat_source_<i>_ms` | Successful source call: network, processing, and BM25 queueing |
| `lat_sources_ms` | Total time waiting for sources |
| `lat_merge_ms` | Preparation, fusion, deduplication, and top-k selection |
| `lat_source_<i>_network_timeout_ms` | Time until a network timeout, a separate sample |

Merge is already included in retrieve; concurrent source durations do not add up.
On a retrieval cache hit, source and merge timings are empty, while retrieve measures
the LRU lookup. Completed measurements survive failures in another stage.

Add `sources` and `merge` to `metrics.latency_steps` for their summaries.
Percentiles include `sources_completed_count`, `source_<i>_completed_count`,
and `merge_completed_count`. `source_<i>_network_timeout_count` is saved regardless
of selected summaries; cancelled siblings do not count as network timeouts.

## Caches

Query fields `emb_cache` and `ret_cache` contain `hit`, `miss`, or an empty value
when the layer was not consulted. A retrieval cache hit skips embedding:
`emb_cache` and `lat_embed_ms` remain empty.

| Summary for layer `emb` / `ret` | Rule |
|---|---|
| `<layer>_hits`, `<layer>_misses` | Lookup counts by outcome |
| `<layer>_hit_rate` | hits / (hits + misses); empty when no lookups occurred |
| `lat_total_<layer>_hit_p<P>` | Full latency for queries with a cache hit |
| `lat_total_<layer>_miss_p<P>` | Full latency for queries with a cache miss |

A lookup flag survives a subsequent timeout.
Disabled layers have no summary fields. Retrieval LRU is cleared before each repeat:
its hit rate is zero on a dataset with unique query texts.
See [configuration](configuration.md#load-and-caches) for cold and warm starts.
