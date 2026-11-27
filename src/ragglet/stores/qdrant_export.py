from __future__ import annotations

from typing import Any


async def export_all_payloads(store, batch_size: int = 256) -> list[dict[str, Any]]:
    """Return all collection payloads, including chunk_id, doc_id and text."""
    out: list[dict[str, Any]] = []
    offset = None

    while True:
        page, offset = await store.scroll_payloads(limit=batch_size, offset=offset)
        out.extend(page)
        if offset is None:
            break

    return out