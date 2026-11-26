# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx==0.28.1", "PyYAML==6.0.3"]
# ///
"""Exercise the Ragglet API and independent Qdrants in this Compose project."""
import ast
import csv
import fcntl
import io
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import httpx
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "results/fanout-smoke"
DATA = ROOT / "tests/fixtures/datasets/demo"
SOURCES = ("source-a", "source-b", "source-c")
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def compose(*args):
    return subprocess.check_output(["docker", "compose", "-f", str(HERE / "compose.yaml"), *args],
                                   text=True, timeout=30).strip()


def address(service, port):
    return "http://" + compose("port", service, str(port))


def configuration(count, policy):
    name = f"fanout_{count}"
    targets = [{"id": s, "type": "qdrant", "collection": name, "endpoint": f"http://{s}:6333"}
               for s in SOURCES[:count]]
    storage = {"mode": "sharded", "backend": dict(targets[0]), "backends": targets, "routing": {"key": "doc_id"}}
    dataset = {"id": "datasets/demo"}
    profile = {"id": name, "dataset": dataset, "storage": storage, "chunking": {"method": "none"},
               "embedding": {"model": "all-MiniLM-L6-v2", "revision": REVISION}}
    sources = [{"name": s, "kind": "vector", "params": {"backend_ref": s}} for s in SOURCES[:count]]
    scenario = {"name": name if policy == "strict" else name + "_partial",
                "dataset": dataset, "storage": storage, "run": {"shuffle": False}, "output": {"format": "both"},
                "retrieval": {"strategy": "fanout_merge", "async": True, "top_k": 10, "sources": sources,
                              "failure_policy": policy, "merge": {"method": "rrf", "rrf_k": 60}},
                "timeouts": {"retrieval_ms": 600, "total_ms": 6000},
                "metrics": {"latency_steps": ["embed", "sources", "merge", "retrieve", "total"],
                            "quality": {"k": [1, 3, 5, 10], "doc": ["ndcg", "recall", "hit", "mrr"]}}}
    return profile, scenario


def library(api, kind, name, config):
    text = yaml.safe_dump(config, sort_keys=False)
    current = api.get(f"{kind}/{name}")
    if current.status_code == 404:
        return api.post(kind, json={"yaml": text}).raise_for_status().json()["yaml"]
    saved = current.raise_for_status().json()["yaml"]
    if yaml.safe_load(saved) != config:
        raise ValueError(f"Local example {kind}/{name} has been edited. Use a fresh test directory.")
    return saved


def job(api, kind, body, pause_source=False):
    api.post(kind, json=body | {"dry_run": True}).raise_for_status()
    job_id = api.post(kind, json=body).raise_for_status().json()["id"]
    print(f"{kind}/{job_id}", flush=True)
    deadline = time.monotonic() + 900
    injected = False
    while time.monotonic() < deadline:
        status = api.get(f"{kind}/{job_id}").raise_for_status().json()
        if status["state"] == "completed":
            assert injected == pause_source, "Run finished before the outage could be injected"
            return job_id
        if status["state"] not in ("queued", "running"):
            raise RuntimeError(api.get(f"{kind}/{job_id}/log").raise_for_status().json()["text"])
        progress = status.get("progress") or {}
        if pause_source and not injected and progress.get("stage") == "queries" and progress["done"] > 0:
            # Preflight and the first real search have already succeeded.
            compose("pause", "source-c")
            try:
                time.sleep(3)  # several consecutive searches exceed their 600 ms retrieval budget
            finally:
                compose("unpause", "source-c")
            injected = True
        time.sleep(0.1 if pause_source else 0.5)
    raise TimeoutError(f"{kind}/{job_id}")


def document_owners(client, count, expected):
    owners = {}
    for source in SOURCES[:count]:
        url = address(source, 6333)
        assert client.get(url + "/cluster").raise_for_status().json()["result"]["status"] == "disabled"
        # This fixture has one point per document. Read the actual payloads from each instance.
        page = client.post(f"{url}/collections/fanout_{count}/points/scroll", json={
            "limit": len(expected) + 1, "with_payload": ["doc_id"], "with_vector": False,
        }).raise_for_status().json()["result"]
        assert page["next_page_offset"] is None and page["points"], source
        for point in page["points"]:
            doc = point["payload"]["doc_id"]
            assert doc not in owners, f"Duplicate document {doc}"
            owners[doc] = source
    assert set(owners) == expected
    return owners


def check_rows(api, run, owners, qids, truth, count, policy, outage):
    url = f"runs/{run}"
    data = api.get(f"{url}/artifacts/per_query.repeat0.csv").raise_for_status().text
    rows = list(csv.DictReader(io.StringIO(data)))
    assert [r["qid"] for r in rows] == qids, "Missing, duplicate or reordered queries"
    kinds = Counter()
    samples = {}
    relevant_docs = set()
    for row in rows:
        status = row["retrieval_status"]
        documents = ast.literal_eval(row["final_doc_ids"])
        sources = [row[f"source_{i}_status"] for i in range(count)]
        active = list(SOURCES[:count])
        if status == "complete":
            assert sources == ["ok"] * count, row["qid"]
        else:
            assert outage and sources[-1] == "timeout", (row["qid"], sources)
            assert status == ("partial" if policy == "allow_partial" else "failed")
            if status == "partial":
                assert sources[:-1] == ["ok", "ok"], sources
                active = active[:-1]
        if status == "failed":
            assert row["outcome"] == "timeout" and row["timeout_stage"] == "retrieval" and not documents
        else:
            assert row["outcome"] == "ok" and len(set(documents)) == len(documents) == 10
            # With disjoint documents and equal weights, RRF takes local rank 1 from
            # each source, then rank 2, etc. Ties follow the configured source order.
            assert [owners[d] for d in documents] == [active[i % len(active)] for i in range(10)]
            assert float(row["lat_merge_ms"]) >= 0
            relevant_docs.update(truth[row["qid"]].intersection(documents))
        samples.setdefault(status, row["qid"])
        kinds[status] += 1
    if outage:
        assert len(kinds) == 2 and rows[0]["retrieval_status"] == rows[-1]["retrieval_status"] == "complete"
    hits = Counter(owners[d] for d in relevant_docs)
    assert set(hits) == set(SOURCES[:count]), hits
    summary, = api.get(f"{url}/artifacts/summary.json").raise_for_status().json()
    assert (summary["ok_count"], summary["partial_count"], summary["timeout_count"], summary["error_count"]) == (
        kinds["complete"] + kinds["partial"], kinds["partial"], kinds["failed"], 0)
    return {"run": run, "policy": policy, "outage": outage, "queries": len(rows), "statuses": dict(kinds),
            "sample_qids": samples, "distinct_relevant_docs": dict(sorted(hits.items())),
            "ndcg_at_10": summary["doc_ndcg@10_mean"],
            "recall_at_10": summary["doc_recall@10_mean"], "retrieve_p95_ms": summary["lat_retrieve_p95"]}


def compare_source_rankings(api, checks):
    """Reconstruct one cross-source result from independent Qdrant search responses."""
    query = json.loads((DATA / "queries.jsonl").read_text().splitlines()[0])
    # Use the worker's installed encoder and cached revision so the host only needs the HTTP client.
    encode = """
import json, sys
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2", revision=sys.argv[1], local_files_only=True)
print(json.dumps(model.encode(sys.argv[2], normalize_embeddings=True, show_progress_bar=False).tolist()))
"""
    vector = json.loads(compose("exec", "-T", "ragglet", "python", "-c", encode, REVISION, query["text"]))
    for count, check in checks.items():
        local = {}
        for source in SOURCES[:int(count)]:
            url = f"{address(source, 6333)}/collections/fanout_{count}/points/query"
            points = api.post(url, json={"query": vector, "limit": 10, "with_payload": ["doc_id"]})
            local[source] = [p["payload"]["doc_id"] for p in points.raise_for_status().json()["result"]["points"]]
        expected = [doc for rank in zip(*local.values(), strict=True) for doc in rank][:10]
        run = check["runs"][0]["run"]
        detail = api.get(f"runs/{run}/queries/{query['_id']}").raise_for_status().json()
        assert detail["texts"]["available"] and all(item["text"] for item in detail["results"])
        assert expected == [item["doc_id"] for item in detail["results"]]
        check["ranking_example"] = {"qid": query["_id"], "local_top_10": local, "merged_top_10": expected}


def verify():
    expected = {json.loads(line)["_id"] for line in (DATA / "corpus.jsonl").read_text().splitlines()}
    qids = [json.loads(line)["_id"] for line in (DATA / "queries.jsonl").read_text().splitlines()]
    truth = {qid: set() for qid in qids}
    with (DATA / "qrels/test.tsv").open() as labels:
        for row in csv.DictReader(labels, delimiter="\t"):
            if int(row["score"]) > 0:
                truth[row["query-id"]].add(row["corpus-id"])
    checks = {}
    with httpx.Client(base_url=address("ragglet", 8000) + "/v1/", timeout=90, trust_env=False) as api:
        for count in (2, 3):
            profile, _ = configuration(count, "strict")
            text = library(api, "index-profiles", profile["id"], profile)
            build = job(api, "builds", {"profile": text, "profile_id": profile["id"]})
            owners = document_owners(api, count, expected)
            checks[str(count)] = {"build": build, "documents": dict(Counter(owners.values())), "runs": []}
            cases = [("strict", False)]
            if count == 3:
                cases.extend([("strict", True), ("allow_partial", True)])
            for policy, outage in cases:
                _, scenario = configuration(count, policy)
                text = library(api, "scenarios", scenario["name"], scenario)
                run = job(api, "runs", {"scenario": text, "scenario_id": scenario["name"],
                                        "tags": ["source-c-paused" if outage else "healthy"]}, pause_source=outage)
                checks[str(count)]["runs"].append(check_rows(api, run, owners, qids, truth, count, policy, outage))
        compare_source_rankings(api, checks)
    return checks


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "check.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evidence = verify()
        filename = evidence["3"]["runs"][-1]["run"] + ".json"
        path = OUTPUT / "checks" / filename
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(evidence, indent=2) + "\n")
        print(path)
