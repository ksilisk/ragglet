from __future__ import annotations

from dataclasses import dataclass
from time import monotonic, sleep
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

DISTANCE_MAP = {
    "cosine": qm.Distance.COSINE,
    "dot": qm.Distance.DOT,
    "euclid": qm.Distance.EUCLID,
}

# Qdrant interprets indexing_threshold=0 as DISABLED, not "index everything".
INDEXING_THRESHOLD_KB = 1
FULL_SCAN_THRESHOLD_KB = 10  # Minimum accepted by Qdrant 1.17.
HNSW_TIMEOUT_S = 1800


@dataclass(frozen=True)
class QdrantIndexSpec:
    endpoint: str
    collection: str
    vector_size: int
    distance: str
    hnsw_m: int
    hnsw_ef_construct: int


class QdrantIndexer:
    def __init__(self, spec: QdrantIndexSpec):
        self.client = QdrantClient(url=spec.endpoint)
        self.spec = spec

    def recreate_collection(self) -> None:
        # drop if exists
        collections = {c.name for c in self.client.get_collections().collections}
        if self.spec.collection in collections:
            self.client.delete_collection(self.spec.collection)

        self.client.create_collection(
            collection_name=self.spec.collection,
            vectors_config=qm.VectorParams(
                size=self.spec.vector_size,
                distance=DISTANCE_MAP[self.spec.distance],
            ),
            hnsw_config=qm.HnswConfigDiff(
                m=self.spec.hnsw_m,
                ef_construct=self.spec.hnsw_ef_construct,
            ),
            optimizers_config=qm.OptimizersConfigDiff(indexing_threshold=0),
        )

    def enable_hnsw(self) -> None:
        """Build the graph after ingestion, including for small benchmark corpora."""
        self.client.update_collection(
            collection_name=self.spec.collection,
            optimizers_config=qm.OptimizersConfigDiff(indexing_threshold=INDEXING_THRESHOLD_KB),
            hnsw_config=qm.HnswConfigDiff(full_scan_threshold=FULL_SCAN_THRESHOLD_KB),
        )

    def wait_hnsw(self, *, timeout_s: float = HNSW_TIMEOUT_S) -> None:
        """Wait for a settled, fully indexed collection; never publish partial readiness."""
        deadline = monotonic() + timeout_s
        while True:
            info = self.client.get_collection(self.spec.collection)
            if info.optimizer_status != qm.OptimizersStatusOneOf.OK or info.status == qm.CollectionStatus.RED:
                raise RuntimeError(f"HNSW optimization failed for {self.spec.collection!r}: {info.optimizer_status}")
            points, indexed = info.points_count, info.indexed_vectors_count
            if info.status == qm.CollectionStatus.GREEN and points is not None and indexed is not None:
                if indexed >= points:
                    return  # Empty targets in a sharded layout need no graph.
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"HNSW not ready for {self.spec.collection!r} after {timeout_s:g}s: "
                    f"status={info.status.value}, indexed_vectors={indexed}, points={points}. "
                    "Check Qdrant optimizer logs; segments smaller than 1 KiB cannot be indexed."
                )
            sleep(min(1.0, remaining))

    def write_metadata(self, metadata: dict[str, Any]) -> None:
        self.client.update_collection(collection_name=self.spec.collection, metadata=metadata)

    def upsert(self, ids: list[str], vectors: list[list[float]], payloads: list[dict[str, Any]]) -> None:
        points = [
            qm.PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i])
            for i in range(len(ids))
        ]
        self.client.upsert(collection_name=self.spec.collection, points=points, wait=True)
