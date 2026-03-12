"""
Unit tests for PatternLibrary (Issue #40)

Tests:
- Known pattern initialization
- Recording new patterns
- Similarity matching (Jaccard)
- Detection hints
- Sensitivity boost
- Save/load state
- Integration with UnknownPatternDetector
"""

import tempfile
from pathlib import Path

import pytest

from src.agents.blue_agent.pattern_library import (
    LearnedPattern,
    PatternLibrary,
    PatternSignature,
    _jaccard_similarity,
)
from src.agents.blue_agent.unknown_pattern_detector import (
    AnomalyResult,
    ConfigDiff,
    UnknownPatternDetector,
    compute_config_diff,
)
from src.data.chart_config import AxisConfig, ChartConfig, ColorConfig

# ========== Fixtures ==========


@pytest.fixture
def library():
    return PatternLibrary()


@pytest.fixture
def sample_diffs():
    """Sample config diffs for testing."""
    return [
        ConfigDiff("y_axis.min_value", 0, 50),
        ConfigDiff("y_axis.show_grid", True, False),
        ConfigDiff("aspect_ratio", 1.33, 5.0),
    ]


@pytest.fixture
def novel_diffs():
    """Diffs that don't match any known pattern fields."""
    return [
        ConfigDiff("y_axis.show_grid", True, False),
        ConfigDiff("y_axis.tick_format", None, "%.0f"),
    ]


# ========== Jaccard Similarity Tests ==========


class TestJaccardSimilarity:
    def test_identical_sets(self):
        assert _jaccard_similarity({"a", "b"}, {"a", "b"}) == 1.0

    def test_disjoint_sets(self):
        assert _jaccard_similarity({"a", "b"}, {"c", "d"}) == 0.0

    def test_partial_overlap(self):
        sim = _jaccard_similarity({"a", "b", "c"}, {"b", "c", "d"})
        assert sim == pytest.approx(2 / 4)  # intersection=2, union=4

    def test_empty_sets(self):
        assert _jaccard_similarity(set(), set()) == 1.0

    def test_one_empty_set(self):
        assert _jaccard_similarity({"a"}, set()) == 0.0


# ========== PatternSignature Tests ==========


class TestPatternSignature:
    def test_to_dict(self):
        sig = PatternSignature(fields={"a", "b"}, description="test")
        d = sig.to_dict()
        assert set(d["fields"]) == {"a", "b"}
        assert d["description"] == "test"

    def test_from_dict(self):
        sig = PatternSignature.from_dict(
            {
                "fields": ["x", "y"],
                "description": "restored",
            }
        )
        assert sig.fields == {"x", "y"}
        assert sig.description == "restored"


# ========== LearnedPattern Tests ==========


class TestLearnedPattern:
    def test_detection_rate_no_data(self):
        p = LearnedPattern(pattern_id="test", signature=PatternSignature(fields=set()))
        assert p.detection_rate == 0.0

    def test_detection_rate_computed(self):
        p = LearnedPattern(
            pattern_id="test",
            signature=PatternSignature(fields=set()),
            detection_success_count=3,
            detection_failure_count=1,
        )
        assert p.detection_rate == pytest.approx(0.75)

    def test_is_well_known(self):
        p = LearnedPattern(
            pattern_id="test",
            signature=PatternSignature(fields=set()),
            occurrence_count=3,
        )
        assert p.is_well_known

    def test_not_well_known(self):
        p = LearnedPattern(
            pattern_id="test",
            signature=PatternSignature(fields=set()),
            occurrence_count=2,
        )
        assert not p.is_well_known

    def test_serialization_roundtrip(self):
        p = LearnedPattern(
            pattern_id="test_001",
            signature=PatternSignature(fields={"a", "b"}, description="test"),
            occurrence_count=5,
            detection_success_count=3,
            detection_failure_count=2,
            first_seen_epoch=1,
            last_seen_epoch=10,
            avg_anomaly_score=0.6,
            source_label="novel(a,b)",
        )
        d = p.to_dict()
        restored = LearnedPattern.from_dict(d)
        assert restored.pattern_id == p.pattern_id
        assert restored.signature.fields == p.signature.fields
        assert restored.occurrence_count == 5
        assert restored.detection_rate == pytest.approx(0.6)


# ========== PatternLibrary Tests ==========


class TestPatternLibrary:
    def test_known_patterns_initialized(self, library):
        """Library should be initialized with known patterns from MisleaderType."""
        assert len(library.known_patterns) > 0
        # Check some expected types
        assert "truncated_axis" in library.known_patterns
        assert "inverted_axis" in library.known_patterns

    def test_record_new_pattern(self, library, novel_diffs):
        """Recording a new pattern should create a LearnedPattern."""
        pattern = library.record_new_pattern(
            config_diffs=novel_diffs,
            detection_success=False,
            anomaly_score=0.8,
            epoch=5,
            source_label="novel(show_grid,tick_format)",
        )

        assert pattern is not None
        assert pattern.occurrence_count == 1
        assert pattern.detection_failure_count == 1
        assert pattern.detection_success_count == 0
        assert pattern.first_seen_epoch == 5
        assert len(library.learned_patterns) == 1

    def test_record_same_pattern_twice(self, library, novel_diffs):
        """Recording the same pattern twice should update, not duplicate."""
        library.record_new_pattern(
            config_diffs=novel_diffs,
            detection_success=False,
            anomaly_score=0.8,
            epoch=5,
        )
        library.record_new_pattern(
            config_diffs=novel_diffs,
            detection_success=True,
            anomaly_score=0.7,
            epoch=6,
        )

        assert len(library.learned_patterns) == 1
        assert library.learned_patterns[0].occurrence_count == 2
        assert library.learned_patterns[0].detection_success_count == 1
        assert library.learned_patterns[0].detection_failure_count == 1

    def test_record_different_patterns(self, library, novel_diffs, sample_diffs):
        """Recording different patterns should create separate entries."""
        library.record_new_pattern(
            config_diffs=novel_diffs,
            detection_success=False,
            anomaly_score=0.8,
            epoch=5,
        )
        library.record_new_pattern(
            config_diffs=sample_diffs,
            detection_success=True,
            anomaly_score=0.5,
            epoch=5,
        )

        assert len(library.learned_patterns) == 2

    def test_record_empty_diffs(self, library):
        """Recording empty diffs should return None."""
        result = library.record_new_pattern(
            config_diffs=[],
            detection_success=True,
            anomaly_score=0.0,
        )
        assert result is None

    def test_find_similar_pattern(self, library, novel_diffs):
        """Should find similar patterns by Jaccard similarity."""
        library.record_new_pattern(
            config_diffs=novel_diffs,
            detection_success=False,
            anomaly_score=0.8,
        )

        # Search with identical diffs
        found = library.find_similar_pattern(novel_diffs)
        assert found is not None
        assert found.pattern_id == library.learned_patterns[0].pattern_id

    def test_find_similar_pattern_no_match(self, library, novel_diffs):
        """Should return None when no similar pattern exists."""
        library.record_new_pattern(
            config_diffs=novel_diffs,
            detection_success=False,
            anomaly_score=0.8,
        )

        # Search with completely different diffs
        different_diffs = [ConfigDiff("color.scheme", "default", "rainbow")]
        found = library.find_similar_pattern(different_diffs)
        assert found is None

    def test_find_similar_known_pattern(self, library):
        """Should find similar known patterns."""
        diffs = [
            ConfigDiff("y_axis.min_value", 0, 50),
            ConfigDiff("y_axis.max_value", 100, 90),
        ]
        found = library.find_similar_known_pattern(diffs)
        assert found is not None
        assert found == "truncated_axis"

    def test_detection_hints_for_hard_patterns(self, library, novel_diffs):
        """Should generate hints for patterns with low detection rate."""
        # Record a pattern seen multiple times with low detection rate
        for i in range(5):
            library.record_new_pattern(
                config_diffs=novel_diffs,
                detection_success=False,  # Always fails
                anomaly_score=0.8,
                epoch=i,
            )

        hints = library.get_detection_hints(novel_diffs)
        assert len(hints) > 0
        assert any("Warning" in h for h in hints)

    def test_sensitivity_boost_for_hard_patterns(self, library, novel_diffs):
        """Should return positive boost for frequently-missed patterns."""
        for i in range(5):
            library.record_new_pattern(
                config_diffs=novel_diffs,
                detection_success=False,
                anomaly_score=0.8,
                epoch=i,
            )

        boost = library.get_sensitivity_boost(novel_diffs)
        assert boost > 0.0

    def test_sensitivity_boost_no_patterns(self, library, novel_diffs):
        """No learned patterns → no boost."""
        boost = library.get_sensitivity_boost(novel_diffs)
        assert boost == 0.0

    def test_get_summary(self, library, novel_diffs):
        """Summary should reflect current library state."""
        summary = library.get_summary()
        assert summary["learned_patterns"] == 0
        assert summary["known_patterns"] > 0

        library.record_new_pattern(
            config_diffs=novel_diffs,
            detection_success=True,
            anomaly_score=0.5,
            epoch=1,
        )

        summary = library.get_summary()
        assert summary["learned_patterns"] == 1
        assert summary["novel_discoveries"] == 1

    # ========== Save / Load Tests ==========

    def test_save_load_state(self, library, novel_diffs):
        """State should be correctly saved and restored."""
        library.record_new_pattern(
            config_diffs=novel_diffs,
            detection_success=False,
            anomaly_score=0.8,
            epoch=5,
            source_label="test_label",
        )

        state = library.get_state()
        assert len(state["learned_patterns"]) == 1

        # Create new library and restore
        new_library = PatternLibrary()
        new_library.load_state(state)

        assert len(new_library.learned_patterns) == 1
        assert new_library.learned_patterns[0].source_label == "test_label"
        assert new_library._total_recordings == 1

    def test_save_load_file(self, library, novel_diffs):
        """File-based save/load should work."""
        library.record_new_pattern(
            config_diffs=novel_diffs,
            detection_success=True,
            anomaly_score=0.6,
            epoch=3,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "patterns.json"
            library.save_to_file(path)

            assert path.exists()

            new_library = PatternLibrary()
            new_library.load_from_file(path)
            assert len(new_library.learned_patterns) == 1

    def test_load_nonexistent_file(self, library):
        """Loading from nonexistent file should not crash."""
        library.load_from_file(Path("/nonexistent/path.json"))
        assert len(library.learned_patterns) == 0


# ========== Integration Tests ==========


class TestIntegration:
    """Integration tests: UnknownPatternDetector + PatternLibrary."""

    def test_detector_feeds_library(self):
        """Anomaly results from detector should feed into pattern library."""
        original = ChartConfig(
            chart_type="bar",
            y_axis=AxisConfig(min_value=0, max_value=100, show_grid=True),
        )
        modified = original.copy()
        modified.y_axis.min_value = 50  # Known: TRUNCATED_AXIS
        modified.y_axis.show_grid = False  # Unknown

        detector = UnknownPatternDetector()
        library = PatternLibrary()

        result = detector.detect_anomaly(config=modified, original_config=original)

        if result.has_unknown_patterns:
            pattern = library.record_new_pattern(
                config_diffs=result.unmatched_diffs,
                detection_success=False,
                anomaly_score=result.anomaly_score,
                epoch=1,
            )
            assert pattern is not None
            assert pattern.occurrence_count == 1

    def test_co_evolution_flow(self):
        """Simulate the co-evolution loop: Red attacks → Blue learns → sensitivity increases."""
        detector = UnknownPatternDetector()
        library = PatternLibrary()

        original = ChartConfig(
            chart_type="line",
            y_axis=AxisConfig(min_value=0, max_value=100, show_grid=True),
            color=ColorConfig(scheme="default"),
        )

        # Red Agent creates a novel attack (unknown field combo)
        modified = original.copy()
        modified.y_axis.show_grid = False
        modified.y_axis.tick_count = 3  # tick_count IS known (INCONSISTENT_INTERVALS)

        # Epoch 1-3: Blue fails to detect
        for epoch in range(3):
            result = detector.detect_anomaly(config=modified, original_config=original)
            library.record_new_pattern(
                config_diffs=(
                    result.unmatched_diffs
                    if result.unmatched_diffs
                    else compute_config_diff(original, modified)
                ),
                detection_success=False,
                anomaly_score=result.anomaly_score,
                epoch=epoch,
            )

        # Library should have recorded the pattern
        assert len(library.learned_patterns) == 1
        pattern = library.learned_patterns[0]
        assert pattern.occurrence_count == 3
        assert pattern.detection_rate == 0.0

        # Sensitivity boost should now be positive
        diffs = compute_config_diff(original, modified)
        boost = library.get_sensitivity_boost(diffs)
        assert boost > 0.0

    def test_blue_agent_with_anomaly_detection(self):
        """Test BlueAgent.detect_with_anomaly() integration."""
        from src.agents.blue_agent.agent import (
            BlueAgent,
            BlueAgentConfig,
            DetectionResult,
        )

        config = BlueAgentConfig(
            enable_vision_analysis=False,
            enable_llm_reasoning=False,
            enable_fusion=False,
            enable_rule_checker=True,
            enable_unknown_pattern_detection=True,
        )
        agent = BlueAgent(config=config)

        assert agent._unknown_pattern_detector is not None
        assert agent._pattern_library is not None

        original = ChartConfig(
            chart_type="bar",
            y_axis=AxisConfig(min_value=0, max_value=100),
        )
        modified = original.copy()
        modified.y_axis.min_value = 80  # Known: TRUNCATED_AXIS

        # Create a dummy image
        from PIL import Image

        dummy_image = Image.new("RGB", (800, 600), "white")

        result = agent.detect_with_anomaly(
            chart_image=dummy_image,
            chart_config=modified,
            original_config=original,
        )

        assert isinstance(result, DetectionResult)
        # Anomaly result should be stored
        assert agent.last_anomaly_result is not None

    def test_adjust_for_unknown_pattern(self):
        """Test _adjust_for_unknown_pattern() threshold adjustment."""
        from src.agents.blue_agent.agent import BlueAgent, BlueAgentConfig

        config = BlueAgentConfig(
            enable_vision_analysis=False,
            enable_llm_reasoning=False,
            enable_fusion=False,
            enable_unknown_pattern_detection=True,
            anomaly_sensitivity_boost=0.05,
        )
        agent = BlueAgent(config=config)

        # Save initial thresholds
        initial_thresholds = dict(agent.thresholds)

        # Simulate high anomaly + detection failure
        anomaly_result = AnomalyResult(
            config_diffs=[ConfigDiff("y_axis.show_grid", True, False)],
            matched_patterns={},
            unmatched_diffs=[ConfigDiff("y_axis.show_grid", True, False)],
            anomaly_score=0.8,
        )

        agent._adjust_for_unknown_pattern(
            anomaly_result=anomaly_result,
            detection_success=False,
            epoch=1,
        )

        # Thresholds should have been lowered
        for key in initial_thresholds:
            assert agent.thresholds[key] < initial_thresholds[key]

        # Pattern should be recorded in library
        assert len(agent._pattern_library.learned_patterns) == 1

    def test_checkpoint_includes_patterns(self):
        """Checkpoint state should include pattern library."""
        from src.agents.blue_agent.agent import BlueAgent, BlueAgentConfig

        config = BlueAgentConfig(
            enable_vision_analysis=False,
            enable_llm_reasoning=False,
            enable_fusion=False,
            enable_unknown_pattern_detection=True,
        )
        agent = BlueAgent(config=config)

        # Record a pattern
        agent._pattern_library.record_new_pattern(
            config_diffs=[ConfigDiff("y_axis.show_grid", True, False)],
            detection_success=True,
            anomaly_score=0.5,
            epoch=1,
        )

        # Get state
        state = agent._get_model_state()
        assert "pattern_library" in state
        assert len(state["pattern_library"]["learned_patterns"]) == 1

        # Restore state in new agent
        new_agent = BlueAgent(config=config)
        new_agent._load_model_state(state)
        assert len(new_agent._pattern_library.learned_patterns) == 1
