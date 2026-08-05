"""Tests for the EpisodeResult schema patch (exp8 RAGEN-2 input identifiers).

Scope:
- EpisodeResult has the 4 new input_* fields.
- Fields default to sensible empty values.
- to_dict() serialises all 4 new fields correctly.
- to_dict() remains backwards-compatible (all existing fields still present).
"""

from __future__ import annotations

import pytest

from src.training.trainer import EpisodeResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_minimal() -> EpisodeResult:
    """Minimal EpisodeResult with only required positional args."""
    return EpisodeResult(
        episode_id=0,
        misleader_type="y_axis_manipulation",
        severity=0.5,
        detected=False,
        confidence=0.3,
        red_reward=0.7,
        blue_reward=0.3,
    )


def make_full() -> EpisodeResult:
    """EpisodeResult with all fields including the 4 new input_* ones."""
    return EpisodeResult(
        episode_id=42,
        misleader_type="color_deception",
        severity=0.6,
        detected=True,
        confidence=0.8,
        red_reward=0.2,
        blue_reward=0.8,
        critic_score=0.75,
        issues_found=["color_contrast"],
        detection_mode="visual_only",
        strategy_combo=["color_deception", "cherry_picking"],
        is_combo=True,
        input_chart_type="bar",
        input_dataset_id="ds_sales_q1",
        input_chart_config_summary="圖表類型: bar\n標題: Sales Q1",
        input_baseline_seed=42,
    )


# ---------------------------------------------------------------------------
# Field existence
# ---------------------------------------------------------------------------


class TestEpisodeResultFields:
    def test_has_input_chart_type_field(self):
        ep = make_minimal()
        assert hasattr(ep, "input_chart_type")

    def test_has_input_dataset_id_field(self):
        ep = make_minimal()
        assert hasattr(ep, "input_dataset_id")

    def test_has_input_chart_config_summary_field(self):
        ep = make_minimal()
        assert hasattr(ep, "input_chart_config_summary")

    def test_has_input_baseline_seed_field(self):
        ep = make_minimal()
        assert hasattr(ep, "input_baseline_seed")


# ---------------------------------------------------------------------------
# Default values
# ---------------------------------------------------------------------------


class TestEpisodeResultDefaults:
    def test_input_chart_type_defaults_to_empty_string(self):
        ep = make_minimal()
        assert ep.input_chart_type == ""

    def test_input_dataset_id_defaults_to_empty_string(self):
        ep = make_minimal()
        assert ep.input_dataset_id == ""

    def test_input_chart_config_summary_defaults_to_empty_string(self):
        ep = make_minimal()
        assert ep.input_chart_config_summary == ""

    def test_input_baseline_seed_defaults_to_minus_one(self):
        ep = make_minimal()
        assert ep.input_baseline_seed == -1


# ---------------------------------------------------------------------------
# to_dict() serialisation — new fields
# ---------------------------------------------------------------------------


class TestEpisodeResultToDict:
    def test_to_dict_contains_input_chart_type(self):
        ep = make_full()
        d = ep.to_dict()
        assert "input_chart_type" in d
        assert d["input_chart_type"] == "bar"

    def test_to_dict_contains_input_dataset_id(self):
        ep = make_full()
        d = ep.to_dict()
        assert "input_dataset_id" in d
        assert d["input_dataset_id"] == "ds_sales_q1"

    def test_to_dict_contains_input_chart_config_summary(self):
        ep = make_full()
        d = ep.to_dict()
        assert "input_chart_config_summary" in d
        assert "bar" in d["input_chart_config_summary"]

    def test_to_dict_contains_input_baseline_seed(self):
        ep = make_full()
        d = ep.to_dict()
        assert "input_baseline_seed" in d
        assert d["input_baseline_seed"] == 42

    def test_to_dict_defaults_serialise_correctly(self):
        ep = make_minimal()
        d = ep.to_dict()
        assert d["input_chart_type"] == ""
        assert d["input_dataset_id"] == ""
        assert d["input_chart_config_summary"] == ""
        assert d["input_baseline_seed"] == -1


# ---------------------------------------------------------------------------
# Backwards compatibility — existing fields still in to_dict()
# ---------------------------------------------------------------------------


class TestEpisodeResultBackwardsCompat:
    LEGACY_KEYS = {
        "episode_id",
        "misleader_type",
        "severity",
        "detected",
        "confidence",
        "red_reward",
        "blue_reward",
        "critic_score",
        "issues_found",
        "detection_mode",
        "strategy_combo",
        "is_combo",
    }

    def test_all_legacy_keys_present(self):
        ep = make_full()
        d = ep.to_dict()
        for key in self.LEGACY_KEYS:
            assert key in d, f"Legacy key '{key}' missing from to_dict()"

    def test_total_key_count_matches_expectation(self):
        # 12 legacy keys + 4 new input_* keys + 1 v11 config_modifications = 17
        ep = make_full()
        d = ep.to_dict()
        assert len(d) == 17, f"Expected 17 keys, got {len(d)}: {sorted(d.keys())}"
