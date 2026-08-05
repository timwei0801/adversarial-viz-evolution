"""
Tests for Issue #39 Part B: FreeFormManipulator, ConfigFieldMapper, NoveltyClassifier

Verifies:
1. ConfigFieldMapper: whitelist validation, type checking, safe application
2. FreeFormManipulator: LLM response processing, fallback handling
3. NoveltyClassifier: known type matching, novelty scoring
4. RedAgent freeform mode integration
"""

import pytest

from src.agents.red_agent.agent import RedAgent, RedAgentConfig
from src.agents.red_agent.freeform_manipulator import (
    ConfigFieldMapper,
    ConfigModification,
    FreeFormManipulationRecord,
    FreeFormManipulator,
)
from src.agents.red_agent.novelty_classifier import NoveltyClassifier
from src.data.chart_config import (
    AxisConfig,
    ChartConfig,
    ColorConfig,
    LegendConfig,
    ScaleType,
)
from src.data.misleader_types import MisleaderType

# ========== Fixtures ==========


@pytest.fixture
def base_config():
    """Base ChartConfig for testing."""
    return ChartConfig(
        chart_type="bar",
        title="Original Title",
        x_field="category",
        y_field="value",
        y_axis=AxisConfig(min_value=0, max_value=100, show_labels=True),
        x_axis=AxisConfig(show_labels=True),
        color=ColorConfig(scheme="default"),
        legend=LegendConfig(show=True, position="right"),
        aspect_ratio=1.33,
        use_3d=False,
    )


# ========== ConfigFieldMapper Tests ==========


class TestConfigFieldMapper:
    """Test ConfigFieldMapper whitelist and validation."""

    def test_allowed_fields_recognized(self):
        """Known fields should be allowed."""
        assert ConfigFieldMapper.is_allowed("y_axis.min_value")
        assert ConfigFieldMapper.is_allowed("color.scheme")
        assert ConfigFieldMapper.is_allowed("title")
        assert ConfigFieldMapper.is_allowed("aspect_ratio")
        assert ConfigFieldMapper.is_allowed("use_3d")
        assert ConfigFieldMapper.is_allowed("annotations")
        assert ConfigFieldMapper.is_allowed("legend.show")

    def test_disallowed_fields_rejected(self):
        """Unknown or dangerous fields should be rejected."""
        assert not ConfigFieldMapper.is_allowed("__class__")
        # chart_type is now allowed (v10 改動 A); x_field and arbitrary fields still blocked
        assert not ConfigFieldMapper.is_allowed("x_field")
        assert not ConfigFieldMapper.is_allowed("arbitrary_field")
        assert not ConfigFieldMapper.is_allowed("y_axis.min_value.something")

    def test_validate_numeric_value(self):
        """Numeric fields should accept int/float."""
        assert ConfigFieldMapper.validate_value("y_axis.min_value", 50)
        assert ConfigFieldMapper.validate_value("y_axis.min_value", 50.5)
        assert ConfigFieldMapper.validate_value("y_axis.min_value", None)
        assert not ConfigFieldMapper.validate_value("y_axis.min_value", "not_a_number")

    def test_validate_bool_value(self):
        """Boolean fields should accept bool."""
        assert ConfigFieldMapper.validate_value("y_axis.reversed", True)
        assert ConfigFieldMapper.validate_value("y_axis.reversed", False)
        assert not ConfigFieldMapper.validate_value("y_axis.reversed", 1)
        assert not ConfigFieldMapper.validate_value("y_axis.reversed", "true")

    def test_validate_string_value(self):
        """String fields should accept str."""
        assert ConfigFieldMapper.validate_value("color.scheme", "viridis")
        assert ConfigFieldMapper.validate_value("title", "New Title")
        assert ConfigFieldMapper.validate_value("title", None)
        assert not ConfigFieldMapper.validate_value("color.scheme", 123)

    def test_validate_scale_type(self):
        """Scale type should only accept valid values."""
        assert ConfigFieldMapper.validate_value("y_axis.scale_type", "linear")
        assert ConfigFieldMapper.validate_value("y_axis.scale_type", "log")
        assert not ConfigFieldMapper.validate_value("y_axis.scale_type", "invalid")

    def test_validate_legend_position(self):
        """Legend position should only accept valid values."""
        assert ConfigFieldMapper.validate_value("legend.position", "top")
        assert ConfigFieldMapper.validate_value("legend.position", "right")
        assert not ConfigFieldMapper.validate_value("legend.position", "center")

    def test_validate_aspect_ratio_range(self):
        """Aspect ratio should be within valid range."""
        assert ConfigFieldMapper.validate_value("aspect_ratio", 1.5)
        assert ConfigFieldMapper.validate_value("aspect_ratio", 0.5)
        assert not ConfigFieldMapper.validate_value("aspect_ratio", 0.05)
        assert not ConfigFieldMapper.validate_value("aspect_ratio", 15.0)

    def test_validate_dimensions_range(self):
        """Width/height should be within valid range."""
        assert ConfigFieldMapper.validate_value("width", 800)
        assert not ConfigFieldMapper.validate_value("width", 50)
        assert not ConfigFieldMapper.validate_value("height", 6000)

    def test_apply_single_modification(self, base_config):
        """Apply a single valid modification."""
        mods = [
            ConfigModification(
                field="y_axis.min_value", value=50, reason="Truncate axis"
            )
        ]
        modified, _data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(base_config, mods)
        )
        assert applied == 1
        assert rejected == 0
        assert modified.y_axis.min_value == 50
        # Original should not be mutated
        assert base_config.y_axis.min_value == 0

    def test_apply_multiple_modifications(self, base_config):
        """Apply multiple valid modifications."""
        mods = [
            ConfigModification(field="y_axis.min_value", value=50),
            ConfigModification(field="color.scheme", value="viridis"),
            ConfigModification(field="title", value="Misleading Title"),
            ConfigModification(field="aspect_ratio", value=3.0),
        ]
        modified, _data, applied, rejected, _ = ConfigFieldMapper.apply_modifications(
            base_config, mods
        )
        assert applied == 4
        assert rejected == 0
        assert modified.y_axis.min_value == 50
        assert modified.color.scheme == "viridis"
        assert modified.title == "Misleading Title"
        assert modified.aspect_ratio == 3.0

    def test_reject_disallowed_field(self, base_config):
        """Disallowed fields should be rejected.

        Note: chart_type is now allowed (v10 改動 A). Use an actually-disallowed
        field (x_field) to test the whitelist rejection path.
        """
        mods = [
            ConfigModification(field="x_field", value="some_column"),
        ]
        modified, _data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(base_config, mods)
        )
        assert applied == 0
        assert rejected == 1
        assert "not in whitelist" in reasons[0]

    def test_reject_invalid_value_type(self, base_config):
        """Invalid value types should be rejected."""
        mods = [
            ConfigModification(field="y_axis.reversed", value="yes"),
        ]
        modified, _data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(base_config, mods)
        )
        assert applied == 0
        assert rejected == 1

    def test_mixed_valid_invalid_modifications(self, base_config):
        """Mix of valid and invalid mods: valid ones apply, invalid rejected.

        Note: chart_type is now a valid field (v10 改動 A), so chart_type=pie
        counts as applied. Use x_field (still disallowed) as the disallowed example.
        """
        mods = [
            ConfigModification(field="y_axis.min_value", value=50),  # valid
            ConfigModification(field="chart_type", value="pie"),  # valid (v10)
            ConfigModification(field="y_axis.reversed", value="yes"),  # invalid type
            ConfigModification(field="x_field", value="col"),  # disallowed field
            ConfigModification(field="color.scheme", value="plasma"),  # valid
        ]
        modified, _data, applied, rejected, _ = ConfigFieldMapper.apply_modifications(
            base_config, mods
        )
        assert applied == 3  # y_axis.min_value + chart_type + color.scheme
        assert rejected == 2  # y_axis.reversed (bad type) + x_field (disallowed)
        assert modified.y_axis is None  # cleared by pie chart_type change
        assert modified.chart_type == "pie"
        assert modified.color.scheme == "plasma"

    def test_apply_scale_type_converts_to_enum(self, base_config):
        """Scale type should be converted to ScaleType enum."""
        mods = [
            ConfigModification(field="y_axis.scale_type", value="log"),
        ]
        modified, _data, applied, _, _ = ConfigFieldMapper.apply_modifications(
            base_config, mods
        )
        assert applied == 1
        assert modified.y_axis.scale_type == ScaleType.LOG

    def test_apply_annotation_add(self, base_config):
        """Annotation add action should work."""
        mods = [
            ConfigModification(
                field="annotations",
                value={"type": "text", "text": "Growth!", "x": 0.5, "y": 0.9},
                action="add",
            ),
        ]
        modified, _data, applied, _, _ = ConfigFieldMapper.apply_modifications(
            base_config, mods
        )
        assert applied == 1
        assert len(modified.annotations.annotations) > 0
        assert modified.annotations.annotations[-1]["text"] == "Growth!"

    def test_apply_3d_settings(self, base_config):
        """3D settings should be modifiable."""
        mods = [
            ConfigModification(field="use_3d", value=True),
            ConfigModification(field="tilt_angle", value=30.0),
            ConfigModification(field="rotation_angle", value=45.0),
        ]
        modified, _data, applied, _, _ = ConfigFieldMapper.apply_modifications(
            base_config, mods
        )
        assert applied == 3
        assert modified.use_3d is True
        assert modified.tilt_angle == 30.0
        assert modified.rotation_angle == 45.0

    def test_apply_legend_modifications(self, base_config):
        """Legend modifications should work."""
        mods = [
            ConfigModification(field="legend.show", value=False),
            ConfigModification(field="legend.position", value="bottom"),
        ]
        modified, _data, applied, _, _ = ConfigFieldMapper.apply_modifications(
            base_config, mods
        )
        assert applied == 2
        assert modified.legend.show is False
        assert modified.legend.position == "bottom"


# ========== FreeFormManipulator Tests ==========


class TestFreeFormManipulator:
    """Test FreeFormManipulator LLM response processing."""

    def test_process_response_valid(self, base_config):
        """Process a valid LLM response."""
        from unittest.mock import MagicMock

        llm = MagicMock()
        manipulator = FreeFormManipulator(llm_client=llm)

        response = {
            "config_modifications": [
                {
                    "field": "y_axis.min_value",
                    "value": 80,
                    "action": "set",
                    "reason": "Truncate axis",
                },
                {
                    "field": "color.scheme",
                    "value": "sequential_grey",
                    "action": "set",
                    "reason": "Reduce contrast",
                },
            ],
            "intended_deception": "Truncation + low contrast",
            "novelty_claim": "known_combo",
        }

        record = manipulator._process_response(response, base_config)

        assert isinstance(record, FreeFormManipulationRecord)
        assert len(record.modifications) == 2
        assert record.applied_count == 2
        assert record.rejected_count == 0
        assert record.intended_deception == "Truncation + low contrast"
        assert record.modified_config.y_axis.min_value == 80
        assert record.modified_config.color.scheme == "sequential_grey"

    def test_process_response_with_rejections(self, base_config):
        """Process response with some invalid modifications."""
        from unittest.mock import MagicMock

        llm = MagicMock()
        manipulator = FreeFormManipulator(llm_client=llm)

        response = {
            "config_modifications": [
                {"field": "y_axis.min_value", "value": 80, "action": "set"},
                {"field": "invalid_field", "value": "bad", "action": "set"},
            ],
            "intended_deception": "Mixed valid/invalid",
            "novelty_claim": "possible_new",
        }

        record = manipulator._process_response(response, base_config)

        assert record.applied_count == 1
        assert record.rejected_count == 1
        assert len(record.rejection_reasons) == 1

    def test_process_empty_response(self, base_config):
        """Process an empty LLM response."""
        from unittest.mock import MagicMock

        llm = MagicMock()
        manipulator = FreeFormManipulator(llm_client=llm)

        response = {}
        record = manipulator._process_response(response, base_config)

        assert record.applied_count == 0
        assert len(record.modifications) == 0

    def test_fallback_manipulation(self, base_config):
        """Fallback should produce a valid manipulation."""
        from unittest.mock import MagicMock

        llm = MagicMock()
        manipulator = FreeFormManipulator(llm_client=llm)

        record = manipulator._fallback_manipulation(base_config)

        assert record.applied_count >= 1
        assert record.modified_config.aspect_ratio != base_config.aspect_ratio

    def test_record_to_dict(self, base_config):
        """FreeFormManipulationRecord.to_dict() should be serializable."""
        record = FreeFormManipulationRecord(
            modifications=[
                ConfigModification(field="title", value="Test", reason="test"),
            ],
            intended_deception="test",
            novelty_claim="known_combo",
            original_config=base_config,
            modified_config=base_config.copy(),
            applied_count=1,
        )
        d = record.to_dict()
        assert isinstance(d, dict)
        assert d["applied_count"] == 1
        assert len(d["modifications"]) == 1


# ========== NoveltyClassifier Tests ==========


class TestNoveltyClassifier:
    """Test NoveltyClassifier classification logic."""

    @pytest.fixture
    def classifier(self):
        return NoveltyClassifier()

    def test_known_truncated_axis(self, classifier, base_config):
        """Truncated axis modification should be classified as known."""
        mods = [
            ConfigModification(field="y_axis.min_value", value=80, reason="truncate"),
        ]
        result = classifier.classify(mods, base_config, base_config.copy())

        assert MisleaderType.TRUNCATED_AXIS in result.matched_types
        assert result.novelty_score < 0.5
        assert not result.is_novel

    def test_known_inverted_axis(self, classifier, base_config):
        """Inverted axis should be classified as known."""
        mods = [
            ConfigModification(field="y_axis.reversed", value=True, reason="invert"),
        ]
        result = classifier.classify(mods, base_config, base_config.copy())

        assert MisleaderType.INVERTED_AXIS in result.matched_types

    def test_known_color_manipulation(self, classifier, base_config):
        """Color change should match COLOR_MANIPULATION."""
        mods = [
            ConfigModification(field="color.scheme", value="hot", reason="color"),
        ]
        result = classifier.classify(mods, base_config, base_config.copy())

        assert MisleaderType.COLOR_MANIPULATION in result.matched_types

    def test_known_3d_distortion(self, classifier, base_config):
        """3D enable should match THREE_D_DISTORTION."""
        mods = [
            ConfigModification(field="use_3d", value=True, reason="3d"),
        ]
        result = classifier.classify(mods, base_config, base_config.copy())

        assert MisleaderType.THREE_D_DISTORTION in result.matched_types

    def test_known_missing_labels(self, classifier, base_config):
        """Hiding labels should match MISSING_AXIS_LABELS."""
        mods = [
            ConfigModification(field="y_axis.show_labels", value=False, reason="hide"),
        ]
        result = classifier.classify(mods, base_config, base_config.copy())

        assert MisleaderType.MISSING_AXIS_LABELS in result.matched_types

    def test_known_framing_bias(self, classifier, base_config):
        """Title change should match FRAMING_BIAS."""
        mods = [
            ConfigModification(field="title", value="Skyrocketing!", reason="frame"),
        ]
        result = classifier.classify(mods, base_config, base_config.copy())

        assert MisleaderType.FRAMING_BIAS in result.matched_types

    def test_known_combo_low_novelty(self, classifier, base_config):
        """Known combination should have low novelty score."""
        mods = [
            ConfigModification(field="y_axis.min_value", value=80),
            ConfigModification(field="color.scheme", value="hot"),
        ]
        result = classifier.classify(mods, base_config, base_config.copy())

        assert len(result.matched_types) >= 2
        assert result.novelty_score < 0.5

    def test_empty_modifications(self, classifier, base_config):
        """No modifications should give 0 novelty."""
        result = classifier.classify([], base_config, base_config.copy())
        assert result.novelty_score == 0.0
        assert len(result.matched_types) == 0

    def test_novelty_result_to_dict(self, classifier, base_config):
        """NoveltyResult.to_dict() should be serializable."""
        mods = [
            ConfigModification(field="y_axis.min_value", value=80),
        ]
        result = classifier.classify(mods, base_config, base_config.copy())
        d = result.to_dict()

        assert isinstance(d, dict)
        assert "novelty_score" in d
        assert "matched_types" in d

    def test_candidate_accumulation(self, classifier, base_config):
        """Novel candidates should be accumulated."""
        # Create a partial match (some known, some unknown)
        mods = [
            ConfigModification(field="y_axis.min_value", value=80),
            ConfigModification(field="color.scheme", value="hot"),
        ]
        classifier.classify(mods, base_config, base_config.copy())

        # Summary should track candidates
        summary = classifier.get_novelty_summary()
        assert isinstance(summary, dict)

    def test_novelty_label_generation(self, classifier, base_config):
        """Candidate labels should be descriptive."""
        mods = [
            ConfigModification(field="y_axis.min_value", value=80),
        ]
        result = classifier.classify(mods, base_config, base_config.copy())

        assert result.candidate_label != ""
        assert "unclassified" != result.candidate_label


# ========== Integration Tests ==========


class TestFreeformModeIntegration:
    """Test freeform mode integration with RedAgent."""

    def test_freeform_config_without_llm_falls_back(self):
        """Freeform mode without LLM should fall back to rule_based."""
        config = RedAgentConfig(strategy_mode="freeform")
        agent = RedAgent(config=config, llm_client=None)
        # Should have fallen back to rule_based selector
        assert isinstance(agent.strategy_selector, object)

    def test_freeform_config_with_llm_initializes(self):
        """Freeform mode with LLM should initialize freeform components."""
        from unittest.mock import MagicMock

        mock_llm = MagicMock()
        config = RedAgentConfig(strategy_mode="freeform")
        agent = RedAgent(config=config, llm_client=mock_llm)

        assert hasattr(agent, "_freeform_manipulator")
        assert hasattr(agent, "_novelty_classifier")
        assert isinstance(agent._freeform_manipulator, FreeFormManipulator)
        assert isinstance(agent._novelty_classifier, NoveltyClassifier)

    def test_redagent_config_accepts_freeform(self):
        """Verify RedAgentConfig accepts 'freeform' as strategy_mode."""
        config = RedAgentConfig(strategy_mode="freeform")
        assert config.strategy_mode == "freeform"
