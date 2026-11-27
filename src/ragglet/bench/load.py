from __future__ import annotations

from typing import Any, ClassVar, Protocol

import anyio
from pydantic import BaseModel, ConfigDict, Field

from ragglet.config.errors import FieldError


class Launch(Protocol):
    async def __call__(self, i: int, planned_at: float | None = None) -> None:
        """
        Launch query i. Latency and timeout start at planned_at (anyio.current_time), or at the
        actual start if None.
        """


class LoadModel(Protocol):
    """
    Schedule launch calls only; the core handles rows, errors and cancellation. Use seed for
    randomness and propagate cancellation.
    """

    Params: ClassVar[type[BaseModel]]

    def __init__(self, params: Any, seed: int) -> None: ...

    async def drive(self, n: int, launch: Launch) -> None: ...


class ClosedLoad:
    """Simulate N users, each waiting for a response before sending the next query."""

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")

        concurrency: int = Field(1, ge=1)

    def __init__(self, params: Params, seed: int):
        self.params = params

    async def drive(self, n: int, launch: Launch) -> None:
        order = iter(range(n))

        async def worker() -> None:
            for i in order:  # Synchronous next() makes the shared iterator safe between tasks.
                await launch(i)

        async with anyio.create_task_group() as tg:
            for _ in range(min(self.params.concurrency, n)):
                tg.start_soon(worker)


LOAD_MODELS: dict[str, type[LoadModel]] = {"closed": ClosedLoad}


def load_params(load_type: str, raw: dict[str, Any]) -> BaseModel:
    if load_type not in LOAD_MODELS:
        raise FieldError("type", f"unknown load model {load_type!r}; available: {sorted(LOAD_MODELS)}")
    return LOAD_MODELS[load_type].Params.model_validate(raw)


def build_load_model(load_type: str, raw: dict[str, Any], seed: int) -> LoadModel:
    return LOAD_MODELS[load_type](load_params(load_type, raw), seed)
