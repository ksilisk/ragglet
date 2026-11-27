from __future__ import annotations

from typing import Protocol


class Progress(Protocol):
    """Core operation progress: done of total at stage."""

    def __call__(self, stage: str, done: int, total: int) -> None: ...


def no_progress(stage: str, done: int, total: int) -> None:
    pass
