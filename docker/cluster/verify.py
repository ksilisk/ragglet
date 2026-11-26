"""Run inside the cluster Compose project after 'up --wait'."""
import csv
import json
import time
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import httpx
import pandas as pd

API = "http://127.0.0.1:8000/v1"
PEERS = ("http://peer-a:6333", "http://peer-b:6333")
DATA = Path("datasets/demo")
COLLECTION = "cluster_demo"


def check_membership(client):
    deadline = time.monotonic() + 60
    while True:
        nodes = [client.get(f"{peer}/cluster").raise_for_status().json()["result"] for peer in PEERS]
        ids = {str(node["peer_id"]) for node in nodes}
        if len(ids) == 2 and all(node["status"] == "enabled" and set(node["peers"]) == ids for node in nodes):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Peers did not form one two-node cluster: {nodes}")
        time.sleep(1)


def run_job(client, kind, body):
    url = f"{API}/{kind}"
    client.post(url, json={**body, "dry_run": True}).raise_for_status()
    job_id = client.post(url, json=body).raise_for_status().json()["id"]
    print(f"{kind}/{job_id}", flush=True)
    deadline = time.monotonic() + 900  # first build can download the embedding model
    while True:
        job = client.get(f"{url}/{job_id}").raise_for_status().json()
        if job["state"] == "completed":
            return job
        if job["state"] not in ("queued", "running") or time.monotonic() >= deadline:
            log = client.get(f"{url}/{job_id}/log").raise_for_status().json()["text"]
            raise RuntimeError(f"{job_id}: {job['state']}\n{log[-3500:]}")
        time.sleep(1)


def shard_placement(client):
    placement = []
    for peer in PEERS:
        url = f"{peer}/collections/{COLLECTION}"
        params = client.get(url).raise_for_status().json()["result"]["config"]["params"]
        assert (params["shard_number"], params["replication_factor"]) == (2, 1), params
        topology = client.get(f"{url}/cluster").raise_for_status().json()["result"]
        local, = topology["local_shards"]
        remote, = topology["remote_shards"]
        assert local["state"] == remote["state"] == "Active" and not topology["shard_transfers"], topology
        assert local["points_count"] > 0, local
        placement.append({"peer": peer, "peer_id": topology["peer_id"], "shard": local["shard_id"],
                          "points": local["points_count"]})
    assert len({node["shard"] for node in placement}) == 2, placement
    return placement


def verify():
    with httpx.Client(timeout=60, trust_env=False) as client:
        check_membership(client)
        profile = client.get(f"{API}/index-profiles/{COLLECTION}").raise_for_status().json()
        build = run_job(client, "builds", {"profile": profile["yaml"], "profile_id": profile["id"]})
        peers = shard_placement(client)
        documents = sum(1 for line in (DATA / "corpus.jsonl").read_text().splitlines() if line)
        assert build["result"]["documents"] == sum(p["points"] for p in peers) == documents
        collections = client.get(f"{API}/indexes").raise_for_status().json()["collections"]
        index, = [item for item in collections if item["name"] == COLLECTION]
        assert index["state"] == "ready" and index["points"] == documents, index

        scenario = client.get(f"{API}/scenarios/native_cluster").raise_for_status().json()
        run = run_job(client, "runs", {"scenario": scenario["yaml"], "scenario_id": scenario["id"]})
        url = f"{API}/runs/{run['id']}"
        data = client.get(f"{url}/artifacts/per_query.repeat0.parquet").raise_for_status().content
        rows = pd.read_parquet(BytesIO(data))
        expected = {json.loads(line)["_id"] for line in (DATA / "queries.jsonl").read_text().splitlines()}
        assert rows.qid.is_unique and set(rows.qid) == expected
        assert rows.outcome.eq("ok").all() and rows.retrieval_status.eq("complete").all()

        truth = defaultdict(set)
        with (DATA / "qrels/test.tsv").open() as f:
            for label in csv.DictReader(f, delimiter="\t"):
                if int(label["score"]) > 0:
                    truth[label["query-id"]].add(label["corpus-id"])
        found = set()
        for row in rows.itertuples():
            found.update(truth[row.qid].intersection(row.final_doc_ids[:10]))
        # Each document is one point and RF=1. A single shard cannot supply all these relevant hits.
        assert len(found) > max(p["points"] for p in peers), (len(found), peers)
        detail = client.get(f"{url}/queries/q001").raise_for_status().json()
        assert detail["texts"]["available"] and detail["grades"]["available"], detail
        assert all(chunk["text"] for chunk in detail["results"])
        assert truth["q001"].intersection(chunk["doc_id"] for chunk in detail["results"])

    return {"build": build["id"], "run": run["id"], "peers": peers, "documents": documents,
            "queries": len(rows), "distinct_relevant_docs_at_10": len(found),
            "ndcg_at_10": rows["doc_ndcg@10"].mean(), "recall_at_10": rows["doc_recall@10"].mean()}


if __name__ == "__main__":
    evidence = verify()
    path = Path("results/checks") / f"{evidence['run']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(evidence, indent=2, ensure_ascii=False)
    path.write_text(output + "\n")
    print(output)
