from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qdrant_client.http import models as qm

from ragglet.indexing import qdrant_indexer as module


@pytest.fixture
def indexer(monkeypatch):
    client = Mock()
    monkeypatch.setattr(module, "QdrantClient", lambda **kwargs: client)
    clock = [0.0]
    monkeypatch.setattr(module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    return module.QdrantIndexer(module.QdrantIndexSpec("http://q:6333", "c", 384, "cosine", 16, 128))


def state(points=10, indexed=0, status=qm.CollectionStatus.GREEN, optimizer=qm.OptimizersStatusOneOf.OK):
    return SimpleNamespace(points_count=points, indexed_vectors_count=indexed, status=status, optimizer_status=optimizer)


def test_waits_through_green_unindexed_and_partial_optimization(indexer):
    indexer.client.get_collection.side_effect = [
        state(), state(indexed=4), state(indexed=10, status=qm.CollectionStatus.YELLOW), state(indexed=10),
    ]
    indexer.wait_hnsw(timeout_s=5)
    assert indexer.client.get_collection.call_count == 4


def test_stalled_or_unknown_counts_time_out(indexer):
    indexer.client.get_collection.return_value = state(indexed=None)
    with pytest.raises(TimeoutError, match="indexed_vectors=None, points=10"):
        indexer.wait_hnsw(timeout_s=2)
    assert indexer.client.get_collection.call_count == 3


def test_optimizer_failure_is_not_reported_as_ready(indexer):
    indexer.client.get_collection.return_value = state(indexed=10, optimizer=qm.OptimizersStatusOneOf1(error="disk full"))
    with pytest.raises(RuntimeError, match="disk full"):
        indexer.wait_hnsw()


def test_empty_shard_needs_no_graph(indexer):
    indexer.client.get_collection.return_value = state(points=0, indexed=0)
    indexer.wait_hnsw(timeout_s=0)


def test_ingestion_defers_graph_build_and_post_upload_enables_both_thresholds(indexer):
    indexer.client.get_collections.return_value = SimpleNamespace(collections=[])
    indexer.recreate_collection()
    assert indexer.client.create_collection.call_args.kwargs["optimizers_config"].indexing_threshold == 0
    indexer.upsert(["id"], [[0.0] * 384], [{}])
    assert indexer.client.upsert.call_args.kwargs["wait"] is True
    indexer.enable_hnsw()
    update = indexer.client.update_collection.call_args.kwargs
    assert update["optimizers_config"].indexing_threshold == 1
    assert update["hnsw_config"].full_scan_threshold == 10
