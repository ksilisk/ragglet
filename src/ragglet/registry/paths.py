from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def run_root(root: Path, scenario: dict[str, Any]) -> Path:
    """An optional group stays inside the server-owned artifacts directory."""
    group = scenario.get("run", {}).get("artifacts_group")
    if group is None:
        return root
    if not isinstance(group, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", group) is None:
        raise ValueError("invalid artifacts_group")
    path = root / group
    if path.is_symlink():
        raise ValueError("artifacts_group must not be a symbolic link")
    return path
