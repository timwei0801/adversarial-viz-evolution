"""v18.1 SPIRAL RAE baseline persistence — cross-epoch JSON store.

Each epoch spawns a new subprocess for Red / Blue LoRA finetune.  RAE
needs the baseline ``b_{G,p}`` to survive across these subprocess boundaries.

Single shared file ``{output_dir}/rae_baselines.json`` keyed by role:

    {
        "red":  0.123,
        "blue": 0.456,
        "schema_version": "v18.1",
        "n_updates_red":  17,
        "n_updates_blue": 17,
        "last_update_iso": "2026-05-17T14:32:11"
    }

The file is read at worker init and written at the end of each
``_generate_and_score_completions`` call.  Concurrent writes are NOT a
concern in our sequential dual-GRPO (Red trains → Blue trains, never
overlap), but we still load+merge+write atomically (read-modify-write) so
that the unaffected role's baseline is preserved.

Cold start: missing file → baselines initialized to 0.0.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

SCHEMA_VERSION: str = "v18.1"
SUPPORTED_ROLES = frozenset({"red", "blue"})


def load_baseline(path: str | os.PathLike, role: str) -> float:
    """Read the role's baseline from disk.  Missing file → 0.0 (cold start).

    Args:
        path: absolute path to the shared baselines JSON file.
        role: "red" | "blue".

    Returns:
        Baseline value as float.

    Raises:
        ValueError: if ``role`` is not in SUPPORTED_ROLES.
    """
    if role not in SUPPORTED_ROLES:
        raise ValueError(f"role must be in {SUPPORTED_ROLES}; got {role!r}")
    p = Path(path)
    if not p.exists():
        return 0.0
    try:
        with open(p) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        # Corrupt file — fall back to cold start rather than crash training.
        # (A warning would be useful but the worker subprocess has no logger
        # wired here; the caller can log around the call.)
        return 0.0
    if not isinstance(data, dict):
        # Valid JSON but wrong shape (e.g. a list / scalar) — treat as cold.
        return 0.0
    raw = data.get(role, 0.0)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def save_baseline(
    path: str | os.PathLike,
    role: str,
    value: float,
    *,
    n_updates: Optional[int] = None,
) -> None:
    """Write the role's baseline to disk, preserving the other role's value.

    Uses read-modify-write — safe because dual-GRPO is sequential per epoch.

    Args:
        path: absolute path to the shared baselines JSON file.
        role: "red" | "blue".
        value: new baseline value.
        n_updates: optional count of EMA updates performed for this role
            in the current worker run (cumulative across all epochs).
    """
    if role not in SUPPORTED_ROLES:
        raise ValueError(f"role must be in {SUPPORTED_ROLES}; got {role!r}")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    # Read existing (preserve the other role).
    data: dict = {}
    if p.exists():
        try:
            with open(p) as f:
                data = json.load(f)
            if not isinstance(data, dict):
                data = {}
        except (OSError, json.JSONDecodeError):
            data = {}

    data[role] = float(value)
    data["schema_version"] = SCHEMA_VERSION
    data["last_update_iso"] = datetime.utcnow().isoformat(timespec="seconds")
    if n_updates is not None:
        data[f"n_updates_{role}"] = int(n_updates)

    # Atomic write via tmp + rename.
    tmp_path = p.with_suffix(p.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    os.replace(tmp_path, p)


def read_all(path: str | os.PathLike) -> dict:
    """Read the entire baselines JSON.  Missing file → empty dict.

    Useful for trainer-side aggregation / logging.
    """
    p = Path(path)
    if not p.exists():
        return {}
    try:
        with open(p) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}
