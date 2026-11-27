from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import anyio
import anyio.lowlevel

T = TypeVar("T")


class Lane:
    """
    Serialize local CPU calls in a worker thread while the event loop handles network I/O. In-flight
    calls finish before cancellation is delivered, leaving no background computation.
    """

    def __init__(self) -> None:
        self._limiter = anyio.CapacityLimiter(1)

    async def run(self, fn: Callable[..., T], *args: object) -> T:
        result = await anyio.to_thread.run_sync(fn, *args, limiter=self._limiter)
        # The shielded call cannot deliver an expired deadline; the checkpoint does.
        await anyio.lowlevel.checkpoint()
        return result
