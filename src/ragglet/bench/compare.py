from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Kind = Literal["data", "config", "env"]

# Classify by section; the longest matching prefix wins.
SECTIONS: dict[str, Kind] = {
    "scenario": "config",
    "dataset": "data",
    "index": "config",
    "index.build_env": "env",
    "rerank": "config",
    "env": "env",
}

# Run labels and output locations do not affect the experiment.
IGNORED = {"scenario.name", "scenario.description", "scenario.tags", "scenario.run.artifacts_dir",
           "scenario.run.artifacts_group"}


@dataclass(frozen=True)
class Difference:
    kind: Kind
    path: str  # "env.compute.device", "scenario.rerank.enabled"
    a: Any
    b: Any


def load_run(run_dir: Path) -> dict[str, Any]:
    """Combine a run's scenario snapshot and manifest into one comparison tree."""
    snapshot = json.loads((run_dir / "scenario.snapshot.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    return {"scenario": snapshot, **manifest}


def section_kind(path: str) -> Kind:
    prefixes = [p for p in SECTIONS if path == p or path.startswith(p + ".")]
    if not prefixes:
        raise ValueError(f"{path!r} is not in any comparison section; add it to SECTIONS")
    return SECTIONS[max(prefixes, key=len)]


def _spread(values: list[Any], path: str) -> Iterator[tuple[str, tuple[Any, ...]]]:
    """Descend only when every run has a mapping at this key; otherwise report one difference."""
    if all(isinstance(v, dict) for v in values):
        for key in sorted(set().union(*values)):
            yield from _spread([v.get(key) for v in values], f"{path}.{key}" if path else key)
    elif any(v != values[0] for v in values[1:]):
        yield path, tuple(values)


@dataclass(frozen=True)
class Spread:
    """Values for one difference, in run order; None means the key is absent."""

    kind: Kind
    path: str
    values: tuple[Any, ...]


def compare_trees(trees: Sequence[dict[str, Any]]) -> list[Spread]:
    """Compare N run trees using the same classification as compare_runs."""
    return [
        Spread(section_kind(path), path, values)
        for path, values in _spread(list(trees), "")
        if path not in IGNORED
    ]


def compare_runs(a: Path, b: Path) -> list[Difference]:
    """
    Classify differences: data affects quality comparability, env may explain performance, and
    config is the experimental variable.
    """
    return [Difference(s.kind, s.path, *s.values) for s in compare_trees([load_run(a), load_run(b)])]


# Environment factors that affect latency: machine, device, service versions and state.
LATENCY_ENV = ("env.system", "env.compute", "env.services")


@dataclass(frozen=True)
class Verdict:
    quality_comparable: bool  # No data differences.
    latency_comparable: bool  # No differences in env.system, env.compute or env.services.
    confounders: list[str]  # Other environment differences: commit, Python and index build.


def verdict(spreads: Sequence[Spread]) -> Verdict:
    """Assess comparability using data/config/env differences; see docs/en/results.md."""
    env = [s.path for s in spreads if s.kind == "env"]
    # A missing env section also counts as a system/compute/services difference.
    latency = [p for p in env if any(p == x or p.startswith(x + ".") or x.startswith(p + ".") for x in LATENCY_ENV)]
    return Verdict(
        quality_comparable=not any(s.kind == "data" for s in spreads),
        latency_comparable=not latency,
        confounders=[p for p in env if p not in latency],
    )
