from __future__ import annotations

import threading
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import anyio

if TYPE_CHECKING:
    from ragglet.bench.run_scenario import RunResult
    from ragglet.config.index_profile import IndexProfileConfig
    from ragglet.config.scenario import ScenarioConfig
    from ragglet.indexing.build_index import BuildResult

# Serialize checks so concurrent requests do not download the same HF dataset twice.
_checks = threading.Lock()


def _serial[T](fn: Callable[[], T]) -> T:
    with _checks:
        return fn()


async def check_run(cfg: ScenarioConfig) -> RunResult:
    """Run dry-run preflight in a worker thread with its own event loop.
    Dataset reads, hashing and HF downloads must not block the server loop.
    """
    from ragglet.bench.run_scenario import run_scenario  # Import torch only on the first check.

    return await anyio.to_thread.run_sync(_serial, partial(anyio.run, partial(run_scenario, cfg, dry_run=True)))


async def check_build(cfg: IndexProfileConfig) -> BuildResult:
    """Run blocking build_index(dry_run=True) in a worker thread."""
    from ragglet.indexing.build_index import build_index

    return await anyio.to_thread.run_sync(_serial, partial(build_index, cfg, dry_run=True))
