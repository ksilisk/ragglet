from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Ranking:
    grades: list[int]  # Relevance grades after deduplication; 0 means irrelevant.
    ideal: list[int] | None  # All positive qrels grades in descending order; None means unknown.


def _hits(ranking: Ranking, k: int) -> int:
    return sum(1 for grade in ranking.grades[:k] if grade > 0)


def recall_at_k(ranking: Ranking, k: int) -> float:
    if not ranking.ideal:
        return 0.0
    return _hits(ranking, k) / len(ranking.ideal)


def hit_at_k(ranking: Ranking, k: int) -> float:
    return 1.0 if _hits(ranking, k) else 0.0


def mrr_at_k(ranking: Ranking, k: int) -> float:
    for rank, grade in enumerate(ranking.grades[:k], start=1):
        if grade > 0:
            return 1.0 / rank
    return 0.0


def precision_at_k(ranking: Ranking, k: int) -> float:
    return _hits(ranking, k) / k


def r_cap_at_k(ranking: Ranking, k: int) -> float:
    if not ranking.ideal:
        return 0.0
    return _hits(ranking, k) / min(k, len(ranking.ideal))


def _dcg(grades: list[int], k: int) -> float:
    # Linear gain equals grade, matching trec_eval ndcg_cut (BEIR, MTEB).
    return sum(grade / math.log2(rank + 1) for rank, grade in enumerate(grades[:k], start=1) if grade > 0)


def ndcg_at_k(ranking: Ranking, k: int) -> float:
    ideal = _dcg(ranking.ideal or [], k)
    if not ideal:
        return 0.0
    return _dcg(ranking.grades, k) / ideal


@dataclass(frozen=True)
class MetricSpec:
    fn: Callable[[Ranking, int], float]
    # Requires all relevant items (Ranking.ideal), known only at document level.
    needs_ideal: bool = False


METRICS: dict[str, MetricSpec] = {
    "recall": MetricSpec(recall_at_k, needs_ideal=True),
    "hit": MetricSpec(hit_at_k),
    "mrr": MetricSpec(mrr_at_k),
    "precision": MetricSpec(precision_at_k),
    "r_cap": MetricSpec(r_cap_at_k, needs_ideal=True),
    "ndcg": MetricSpec(ndcg_at_k, needs_ideal=True),
}


def metrics_for_level(level: str) -> list[str]:
    """Exclude chunk metrics that require the complete set of relevant items."""
    if level == "chunk":
        return [name for name, spec in METRICS.items() if not spec.needs_ideal]
    return list(METRICS)
