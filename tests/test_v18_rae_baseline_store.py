"""Unit tests for v18.1 RAE baseline JSON persistence.

Covers ``src/training/rae_baseline_store.py``:
    - Cold start (missing file → 0.0)
    - Save + load round-trip
    - Read-modify-write preserves other role's value
    - Corrupt JSON falls back to cold start (no crash)
    - Invalid role raises
    - Atomic write (tmp + rename) leaves no partial file
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.training.rae_baseline_store import (
    SCHEMA_VERSION,
    SUPPORTED_ROLES,
    load_baseline,
    read_all,
    save_baseline,
)


def test_supported_roles_is_red_and_blue():
    assert SUPPORTED_ROLES == frozenset({"red", "blue"})


def test_load_baseline_missing_file_returns_zero(tmp_path: Path):
    path = tmp_path / "doesnotexist.json"
    assert load_baseline(path, "red") == 0.0
    assert load_baseline(path, "blue") == 0.0


def test_load_baseline_rejects_invalid_role(tmp_path: Path):
    path = tmp_path / "baselines.json"
    with pytest.raises(ValueError, match="role must be in"):
        load_baseline(path, "purple")


def test_save_and_load_roundtrip(tmp_path: Path):
    path = tmp_path / "baselines.json"
    save_baseline(path, "red", 0.42)
    assert load_baseline(path, "red") == 0.42
    assert load_baseline(path, "blue") == 0.0  # untouched → cold start default


def test_save_preserves_other_role(tmp_path: Path):
    path = tmp_path / "baselines.json"
    save_baseline(path, "red", 0.1)
    save_baseline(path, "blue", 0.9)
    assert load_baseline(path, "red") == 0.1
    assert load_baseline(path, "blue") == 0.9


def test_save_overwrites_same_role(tmp_path: Path):
    path = tmp_path / "baselines.json"
    save_baseline(path, "red", 0.1)
    save_baseline(path, "red", 0.5)
    assert load_baseline(path, "red") == 0.5


def test_save_writes_schema_version(tmp_path: Path):
    path = tmp_path / "baselines.json"
    save_baseline(path, "red", 0.3)
    with open(path) as f:
        data = json.load(f)
    assert data["schema_version"] == SCHEMA_VERSION


def test_save_writes_n_updates_when_provided(tmp_path: Path):
    path = tmp_path / "baselines.json"
    save_baseline(path, "red", 0.3, n_updates=17)
    with open(path) as f:
        data = json.load(f)
    assert data["n_updates_red"] == 17
    assert "n_updates_blue" not in data


def test_save_creates_parent_directory(tmp_path: Path):
    path = tmp_path / "nested" / "deep" / "baselines.json"
    save_baseline(path, "red", 0.5)
    assert path.exists()
    assert load_baseline(path, "red") == 0.5


def test_corrupt_json_falls_back_to_cold_start(tmp_path: Path):
    path = tmp_path / "baselines.json"
    path.write_text("not valid json {{{")
    # Load returns 0.0 instead of crashing.
    assert load_baseline(path, "red") == 0.0
    # And save overwrites the corrupt file.
    save_baseline(path, "red", 0.7)
    assert load_baseline(path, "red") == 0.7


def test_non_dict_json_treated_as_empty(tmp_path: Path):
    path = tmp_path / "baselines.json"
    path.write_text("[1, 2, 3]")
    assert load_baseline(path, "red") == 0.0


def test_read_all_returns_full_dict(tmp_path: Path):
    path = tmp_path / "baselines.json"
    save_baseline(path, "red", 0.1, n_updates=3)
    save_baseline(path, "blue", 0.5, n_updates=7)
    data = read_all(path)
    assert data["red"] == 0.1
    assert data["blue"] == 0.5
    assert data["n_updates_red"] == 3
    assert data["n_updates_blue"] == 7


def test_read_all_missing_file_returns_empty_dict(tmp_path: Path):
    assert read_all(tmp_path / "missing.json") == {}


def test_save_rejects_invalid_role(tmp_path: Path):
    path = tmp_path / "baselines.json"
    with pytest.raises(ValueError):
        save_baseline(path, "yellow", 0.1)


def test_atomic_write_no_tmp_file_left(tmp_path: Path):
    path = tmp_path / "baselines.json"
    save_baseline(path, "red", 0.5)
    # No .tmp file should remain after successful save.
    leftover = list(tmp_path.glob("*.tmp"))
    assert leftover == []


def test_non_numeric_value_in_existing_file_falls_back(tmp_path: Path):
    path = tmp_path / "baselines.json"
    path.write_text('{"red": "not a number"}')
    assert load_baseline(path, "red") == 0.0
