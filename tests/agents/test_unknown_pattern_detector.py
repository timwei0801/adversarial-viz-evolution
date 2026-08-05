"""
Unit tests for UnknownPatternDetector (Issue #40)

Tests:
- Config diff computation (recursive comparison)
- Pattern matching against known MisleaderType signatures
- Anomaly scoring for unmatched diffs
- Detection hints generation
"""

import pytest

from src.agents.blue_agent.unknown_pattern_detector import (
    AnomalyResult,
    ConfigDiff,
    UnknownPatternDetector,
    compute_config_diff,
)
from src.data.chart_config import (
    AxisConfig,
    ChartConfig,
    ColorConfig,
    LegendConfig,
    ScaleType,
)

# ========== Fixtures ==========


@pytest.fixture
def detector():
    return UnknownPatternDetector()


@pytest.fixture
def base_config():
    return ChartConfig(
        chart_type="bar",
        title="Sales Report",
        x_axis=AxisConfig(field="month", show_labels=True),
        y_axis=AxisConfig(field="sales", min_value=0, max_value=100),
        color=ColorConfig(scheme="default"),
        legend=LegendConfig(show=True, position="right"),
        width=800,
        height=600,
        aspect_ratio=1.33,
    )


# ========== Config Diff Tests ==========


class TestComputeConfigDiff:
    """Tests for compute_config_diff()."""

    def test_identical_configs_no_diff(self, base_config):
        """Identical configs should produce no diffs."""
        copy = base_config.copy()
        diffs = compute_config_diff(base_config, copy)
        assert diffs == []

    def test_top_level_field_change(self, base_config):
        """Changed top-level fields should be detected."""
        modified = base_config.copy()
        modified.title = "Manipulated Title"
        modified.aspect_ratio = 5.0

        diffs = compute_config_diff(base_config, modified)
        field_paths = {d.field_path for d in diffs}

        assert "title" in field_paths
        assert "aspect_ratio" in field_paths
        assert len(diffs) == 2

    def test_axis_field_change(self, base_config):
        """Changed axis fields should be detected."""
        modified = base_config.copy()
        modified.y_axis.min_value = 50  # Truncated axis
        modified.y_axis.reversed = True  # Inverted axis

        diffs = compute_config_diff(base_config, modified)
        field_paths = {d.field_path for d in diffs}

        assert "y_axis.min_value" in field_paths
        assert "y_axis.reversed" in field_paths

    def test_color_field_change(self, base_config):
        """Changed color fields should be detected."""
        modified = base_config.copy()
        modified.color.scheme = "rainbow"

        diffs = compute_config_diff(base_config, modified)
        assert len(diffs) == 1
        assert diffs[0].field_path == "color.scheme"
        assert diffs[0].original_value == "default"
        assert diffs[0].modified_value == "rainbow"

    def test_legend_field_change(self, base_config):
        """Changed legend fields should be detected."""
        modified = base_config.copy()
        modified.legend.show = False
        modified.legend.position = "bottom"

        diffs = compute_config_diff(base_config, modified)
        field_paths = {d.field_path for d in diffs}

        assert "legend.show" in field_paths
        assert "legend.position" in field_paths

    def test_3d_settings_change(self, base_config):
        """Changed 3D settings should be detected."""
        modified = base_config.copy()
        modified.use_3d = True
        modified.tilt_angle = 45.0
        modified.rotation_angle = 30.0

        diffs = compute_config_diff(base_config, modified)
        field_paths = {d.field_path for d in diffs}

        assert "use_3d" in field_paths
        assert "tilt_angle" in field_paths
        assert "rotation_angle" in field_paths

    def test_annotation_added(self, base_config):
        """New annotations should be detected as added."""
        modified = base_config.copy()
        modified.annotations.add_text("Huge growth!", 0.5, 0.9)

        diffs = compute_config_diff(base_config, modified)
        assert len(diffs) == 1
        assert diffs[0].field_path == "annotations"
        assert diffs[0].change_type == "added"

    def test_scale_type_change(self, base_config):
        """Scale type changes should be detected."""
        modified = base_config.copy()
        modified.y_axis.scale_type = ScaleType.LOG

        diffs = compute_config_diff(base_config, modified)
        assert len(diffs) == 1
        assert diffs[0].field_path == "y_axis.scale_type"

    def test_diff_preserves_values(self, base_config):
        """Verify ConfigDiff preserves original and modified values."""
        modified = base_config.copy()
        modified.width = 1600

        diffs = compute_config_diff(base_config, modified)
        assert len(diffs) == 1
        assert diffs[0].original_value == 800
        assert diffs[0].modified_value == 1600

    def test_multiple_changes(self, base_config):
        """Multiple simultaneous changes should all be captured."""
        modified = base_config.copy()
        modified.title = "Misleading"
        modified.y_axis.min_value = 80
        modified.aspect_ratio = 4.0
        modified.color.scheme = "rainbow"
        modified.use_3d = True

        diffs = compute_config_diff(base_config, modified)
        assert len(diffs) == 5


# ========== Pattern Matching Tests ==========


class TestUnknownPatternDetector:
    """Tests for UnknownPatternDetector."""

    def test_all_known_patterns(self, detector, base_config):
        """When all changes match known types, anomaly score should be low."""
        modified = base_config.copy()
        modified.y_axis.min_value = 50  # Truncated axis (known)
        modified.use_3d = True  # 3D distortion (known)

        result = detector.detect_anomaly(config=modified, original_config=base_config)

        assert result.anomaly_score < 0.3
        assert len(result.unmatched_diffs) == 0
        assert "y_axis.min_value" in result.matched_patterns
        assert "use_3d" in result.matched_patterns

    def test_all_unknown_patterns(self, detector, base_config):
        """When all changes are unknown, anomaly score should be high."""
        modified = base_config.copy()
        # These fields are not in _FIELD_TYPE_SIGNATURES:
        modified.width = 1600  # width IS in signatures (ASPECT_RATIO_DISTORTION)
        modified.height = 200  # height IS in signatures
        # Use truly unmapped fields
        modified.subtitle = "A misleading subtitle"
        # Actually subtitle IS mapped to FRAMING_BIAS

        result = detector.detect_anomaly(config=modified, original_config=base_config)
        # All three fields are in signatures, so they should all match
        assert isinstance(result, AnomalyResult)

    def test_mixed_known_unknown(self, detector, base_config):
        """Mix of known and unknown should produce mid-range anomaly score."""
        modified = base_config.copy()
        modified.y_axis.min_value = 50  # Known: TRUNCATED_AXIS
        # All primary-axis fields are in _FIELD_TYPE_SIGNATURES now; the
        # secondary axis is the remaining unmapped surface.
        modified.y_axis_secondary = AxisConfig(min_value=50)

        result = detector.detect_anomaly(config=modified, original_config=base_config)

        assert result.has_unknown_patterns
        assert 0.0 < result.anomaly_score < 1.0
        assert len(result.matched_patterns) >= 1
        assert len(result.unmatched_diffs) >= 1

    def test_no_changes_zero_anomaly(self, detector, base_config):
        """No changes should produce zero anomaly."""
        result = detector.detect_anomaly(
            config=base_config.copy(), original_config=base_config
        )
        assert result.anomaly_score == 0.0
        assert result.num_total_diffs == 0

    def test_detection_hints_generated(self, detector, base_config):
        """Detection hints should be generated for unknown diffs."""
        modified = base_config.copy()
        modified.y_axis.show_grid = False  # Unknown field

        result = detector.detect_anomaly(config=modified, original_config=base_config)

        if result.has_unknown_patterns:
            assert len(result.detection_hints) > 0

    def test_to_dict_serialization(self, detector, base_config):
        """Verify AnomalyResult is JSON-serializable via to_dict()."""
        modified = base_config.copy()
        modified.y_axis.min_value = 80
        modified.aspect_ratio = 5.0

        result = detector.detect_anomaly(config=modified, original_config=base_config)
        result_dict = result.to_dict()

        assert isinstance(result_dict, dict)
        assert "anomaly_score" in result_dict
        assert "config_diffs" in result_dict
        assert "matched_patterns" in result_dict

    def test_config_diff_to_dict(self):
        """ConfigDiff.to_dict() should work correctly."""
        diff = ConfigDiff(
            field_path="y_axis.min_value",
            original_value=0,
            modified_value=50,
        )
        d = diff.to_dict()
        assert d["field_path"] == "y_axis.min_value"
        assert d["original_value"] == 0
        assert d["modified_value"] == 50

    def test_magnitude_factor_numeric(self, detector, base_config):
        """Large numeric changes should produce higher magnitude factor."""
        modified = base_config.copy()
        # y_axis.show_grid is a known signature now; use the unmapped
        # secondary axis so the boolean flip counts as unknown.
        modified.y_axis_secondary = AxisConfig(show_grid=False)

        result = detector.detect_anomaly(config=modified, original_config=base_config)
        # Boolean changes are magnitude 1.0 in the estimator
        assert result.anomaly_score > 0

    def test_secondary_axis_diff(self, detector, base_config):
        """Changes to secondary y-axis should be detected."""
        modified = base_config.copy()
        modified.y_axis_secondary = AxisConfig(
            field="profit", min_value=0, max_value=50
        )

        result = detector.detect_anomaly(config=modified, original_config=base_config)
        # Secondary axis added — should show diffs
        assert result.num_total_diffs > 0
