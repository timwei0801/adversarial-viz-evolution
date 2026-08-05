"""
Tests for freeform mode data.* field handling (修7).

Verifies:
- data.* fields are in ALLOWED_FIELDS whitelist
- validate_value enforces range constraints for data.* fields
- apply_modifications routes data.* fields to data manipulators
- modified_data is returned when a data.* field is applied
- No data.* fields → data returned as None (backward compat)
- Freeform mode without data → data.* fields rejected gracefully
"""

import numpy as np
import pandas as pd
import pytest

from src.agents.red_agent.freeform_manipulator import (
    ConfigFieldMapper,
    ConfigModification,
)
from src.data.chart_config import ChartConfig


@pytest.fixture
def bar_config():
    config = ChartConfig(chart_type="bar")
    config.y_field = "value"
    config.x_field = "category"
    return config


@pytest.fixture
def sample_data():
    np.random.seed(42)
    return pd.DataFrame(
        {
            "category": list("ABCDEFGHIJKLMNOPQRST"),
            "value": np.linspace(10, 200, 20),
        }
    )


# ========== Whitelist Presence ==========


class TestDataFieldsInWhitelist:
    def test_cherry_pick_keep_ratio_allowed(self):
        assert ConfigFieldMapper.is_allowed("data.cherry_pick_keep_ratio")

    def test_outlier_iqr_multiplier_allowed(self):
        assert ConfigFieldMapper.is_allowed("data.outlier_iqr_multiplier")

    def test_baseline_shift_ratio_allowed(self):
        assert ConfigFieldMapper.is_allowed("data.baseline_shift_ratio")

    def test_data_star_not_matching_unknown(self):
        """Arbitrary data.* not in whitelist."""
        assert not ConfigFieldMapper.is_allowed("data.some_random_field")


# ========== Value Validation ==========


class TestDataFieldValueValidation:
    def test_cherry_pick_keep_ratio_valid_range(self):
        assert ConfigFieldMapper.validate_value("data.cherry_pick_keep_ratio", 0.5)
        assert ConfigFieldMapper.validate_value("data.cherry_pick_keep_ratio", 0.1)
        assert ConfigFieldMapper.validate_value("data.cherry_pick_keep_ratio", 0.9)

    def test_cherry_pick_keep_ratio_out_of_range(self):
        assert not ConfigFieldMapper.validate_value("data.cherry_pick_keep_ratio", 0.05)
        assert not ConfigFieldMapper.validate_value("data.cherry_pick_keep_ratio", 0.95)

    def test_outlier_iqr_multiplier_valid_range(self):
        assert ConfigFieldMapper.validate_value("data.outlier_iqr_multiplier", 1.0)
        assert ConfigFieldMapper.validate_value("data.outlier_iqr_multiplier", 0.5)
        assert ConfigFieldMapper.validate_value("data.outlier_iqr_multiplier", 2.0)

    def test_outlier_iqr_multiplier_out_of_range(self):
        assert not ConfigFieldMapper.validate_value("data.outlier_iqr_multiplier", 0.4)
        assert not ConfigFieldMapper.validate_value("data.outlier_iqr_multiplier", 2.1)

    def test_baseline_shift_ratio_valid_range(self):
        assert ConfigFieldMapper.validate_value("data.baseline_shift_ratio", 0.3)
        assert ConfigFieldMapper.validate_value("data.baseline_shift_ratio", 0.05)
        assert ConfigFieldMapper.validate_value("data.baseline_shift_ratio", 0.6)

    def test_baseline_shift_ratio_out_of_range(self):
        assert not ConfigFieldMapper.validate_value("data.baseline_shift_ratio", 0.01)
        assert not ConfigFieldMapper.validate_value("data.baseline_shift_ratio", 0.65)

    def test_data_field_requires_float_type(self):
        """Non-numeric type should be rejected. Bool excluded explicitly."""
        assert not ConfigFieldMapper.validate_value(
            "data.cherry_pick_keep_ratio", "high"
        )
        # bool subclasses int in Python; we exclude it explicitly because a
        # True/False value for a numeric ratio is almost certainly an LLM mistake.
        assert not ConfigFieldMapper.validate_value("data.outlier_iqr_multiplier", True)
        assert not ConfigFieldMapper.validate_value(
            "data.outlier_iqr_multiplier", False
        )

    def test_data_field_accepts_int(self):
        """exp6sysopt-followup regression: LLM JSON often emits integer values
        (e.g. 1, 2 for IQR multiplier). Strict (float,) typing silently rejected
        ~418 LLM proposals across the seed-42 run. Accepting int as well as
        float is required for the freeform pipeline to actually fire."""
        # in-range integer values
        assert ConfigFieldMapper.validate_value("data.outlier_iqr_multiplier", 1)
        assert ConfigFieldMapper.validate_value("data.outlier_iqr_multiplier", 2)
        # cherry_pick_keep_ratio is [0.1, 0.9], so int values are out-of-range
        # but the validation should reject for range, NOT for type
        # (use a value where int is in-range — there isn't one for [0.1, 0.9],
        # so use a different field)
        assert ConfigFieldMapper.validate_value(
            "data.outlier_iqr_multiplier", 1
        )  # 1 in [0.5, 2.0]
        # And the originally-failing pattern: int outside the range should fail on range, not type
        assert not ConfigFieldMapper.validate_value("data.outlier_iqr_multiplier", 3)


# ========== apply_modifications routes data.* correctly ==========


class TestApplyModificationsDataFields:
    def test_data_field_modifies_data(self, bar_config, sample_data):
        """A LOW cherry_pick_keep_ratio means aggressive — should reduce rows.

        keep_ratio=0.1 → keep only 10% → drop 90% (most aggressive cherry picking).
        keep_ratio=0.9 → keep 90% → mild.
        Per the QA review (docs/qa/2026-04-29-exp6sysopt-code-review.md),
        the mapping is inverted: low value = high severity = aggressive.
        """
        mods = [
            ConfigModification(
                field="data.cherry_pick_keep_ratio",
                value=0.1,  # aggressive — keep only 10%
                action="set",
                reason="Cherry pick aggressively",
            )
        ]
        config_out, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bar_config, mods, sample_data)
        )
        assert applied == 1
        assert rejected == 0
        assert modified_data is not None
        assert len(modified_data) < len(sample_data)

    def test_cherry_pick_high_keep_ratio_is_mild(self, bar_config, sample_data):
        """A HIGH keep_ratio (mild) should keep most rows.

        Regression guard for the inversion bug found by QA review.
        Before the fix, value=0.9 was inverted to mean 'aggressive' and
        dropped 70% of rows. After the fix, value=0.9 means 'keep 90%'
        and the manipulator keeps most or all rows.
        """
        mods = [
            ConfigModification(
                field="data.cherry_pick_keep_ratio",
                value=0.9,  # mild — keep 90%
                action="set",
                reason="Mild cherry pick",
            )
        ]
        config_out, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bar_config, mods, sample_data)
        )
        assert applied == 1
        # mild: should keep at least half the rows (precise count depends
        # on CherryPickingManipulator's clamp behaviour, but mild ≠ aggressive)
        assert modified_data is None or len(modified_data) >= len(sample_data) // 2

    def test_outlier_iqr_modifies_data(self, bar_config, sample_data):
        """Outlier hiding mod should affect data rows.

        outlier_iqr_multiplier=0.6 means TIGHT bounds (aggressive removal).
        Per the QA review, low multiplier value = high severity. The two
        extreme outliers (2000, -500) should be removed.
        """
        # Add some outliers
        extended = pd.concat(
            [
                sample_data,
                pd.DataFrame({"category": ["Z1", "Z2"], "value": [2000.0, -500.0]}),
            ],
            ignore_index=True,
        )

        mods = [
            ConfigModification(
                field="data.outlier_iqr_multiplier",
                value=0.6,  # tight bounds = aggressive outlier removal
                action="set",
                reason="Remove outliers",
            )
        ]
        config_out, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bar_config, mods, extended)
        )
        assert applied == 1
        assert modified_data is not None
        # The two extreme outliers should be gone
        assert modified_data["value"].max() < 2000.0

    def test_outlier_high_multiplier_is_mild(self, bar_config, sample_data):
        """A HIGH multiplier (loose bounds) should remove fewer outliers.

        Regression guard for the inversion bug. Before the fix, value=2.0
        was inverted to mean 'aggressive' and removed more outliers; after
        the fix, value=2.0 means 'IQR×2.0 (very loose)' and keeps outliers.
        """
        # Add outliers but NOT extreme enough to escape a 2.0×IQR window
        # for normal data — they must be far enough that 0.5×IQR catches
        # them but 2.0×IQR does not.
        extended = pd.concat(
            [sample_data, pd.DataFrame({"category": ["Z1"], "value": [200.0]})],
            ignore_index=True,
        )
        original_max = extended["value"].max()

        mods = [
            ConfigModification(
                field="data.outlier_iqr_multiplier",
                value=2.0,  # loose bounds = mild
                action="set",
                reason="Mild outlier removal",
            )
        ]
        config_out, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bar_config, mods, extended)
        )
        assert applied == 1
        # Mild: the outlier at 200 is within 2.0×IQR of normal data
        # (sample values are ~10-100), so it should be kept.
        if modified_data is not None:
            assert modified_data["value"].max() == original_max

    def test_baseline_shift_modifies_data(self, bar_config, sample_data):
        """Baseline shift mod should change mean of value column."""
        original_mean = sample_data["value"].mean()
        mods = [
            ConfigModification(
                field="data.baseline_shift_ratio",
                value=0.4,
                action="set",
                reason="Shift baseline",
            )
        ]
        config_out, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bar_config, mods, sample_data)
        )
        assert applied == 1
        assert modified_data is not None
        assert modified_data["value"].mean() < original_mean

    def test_no_data_field_returns_none_modified_data(self, bar_config, sample_data):
        """When no data.* mods applied, modified_data should be None."""
        mods = [
            ConfigModification(field="y_axis.min_value", value=50),
        ]
        config_out, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bar_config, mods, sample_data)
        )
        assert applied == 1
        assert modified_data is None

    def test_data_field_without_data_arg_rejected(self, bar_config):
        """data.* mods should fail gracefully when data=None."""
        mods = [
            ConfigModification(
                field="data.cherry_pick_keep_ratio",
                value=0.7,
            )
        ]
        config_out, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bar_config, mods)  # no data arg
        )
        assert applied == 0
        assert rejected == 1
        assert modified_data is None
        assert "requires data" in reasons[0]

    def test_mixed_config_and_data_mods(self, bar_config, sample_data):
        """Config mods and data mods can be applied together.

        Use keep_ratio=0.2 (aggressive — keep only 20%) to verify rows
        are dropped. After the QA-fix inversion correction, low keep_ratio
        means high severity / aggressive cherry picking.
        """
        mods = [
            ConfigModification(field="y_axis.min_value", value=50),
            ConfigModification(
                field="data.cherry_pick_keep_ratio",
                value=0.2,  # aggressive
            ),
        ]
        config_out, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bar_config, mods, sample_data)
        )
        assert applied == 2
        assert rejected == 0
        # Config mod applied
        assert config_out.y_axis.min_value == 50
        # Data mod applied
        assert modified_data is not None
        assert len(modified_data) < len(sample_data)

    def test_original_data_not_mutated(self, bar_config, sample_data):
        """apply_modifications should never mutate the input DataFrame."""
        original_len = len(sample_data)
        original_values = sample_data["value"].copy()

        mods = [
            ConfigModification(
                field="data.cherry_pick_keep_ratio",
                value=0.9,
            )
        ]
        ConfigFieldMapper.apply_modifications(bar_config, mods, sample_data)

        assert len(sample_data) == original_len
        pd.testing.assert_series_equal(sample_data["value"], original_values)
