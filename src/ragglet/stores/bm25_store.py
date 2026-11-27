from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ragglet.core.lanes import Lane
from ragglet.keyword.bm25 import BM25Index, BM25Params, tokenize


@dataclass(frozen=True)
class Candidate:
    id: str
    score_raw: float
    payload: dict[str, Any] | None


class KeywordBm25Store:
    """In-memory BM25 over indexed chunks."""

    def __init__(self, docs: list[dict[str, Any]], k1: float = 1.2, b: float = 0.75):
        """docs contains chunk_id and text plus optional payload fields such as doc_id."""
        self.docs = docs
        docs_tokens = [tokenize(d.get("text", "")) for d in docs]
        self.index = BM25Index(docs_tokens, BM25Params(k1=k1, b=b))
        self._lane = Lane()

    async def search(self, query: str, top_k: int) -> list[Candidate]:
        # Move the Python corpus scan off the event loop to avoid blocking other requests.
        return await self._lane.run(self._search, query, top_k)

    def _search(self, query: str, top_k: int) -> list[Candidate]:
        pairs = self.index.top_k(query, top_k)
        out: list[Candidate] = []
        for doc_idx, sc in pairs:
            d = self.docs[doc_idx]
            cid = str(d.get("chunk_id"))
            payload = dict(d)
            # Keep chunk_id for deduplication; d already carries doc_id.
            payload["chunk_id"] = cid
            out.append(Candidate(id=cid, score_raw=float(sc), payload=payload))
        return out
