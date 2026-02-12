"""
Tests for Blue Agent EMA Adaptive Learning (Issue #29)

Tests the EMA-based adaptive mechanisms:
- Threshold adjustment direction (miss → lower, false positive → raise)
- Threshold EMA convergence behavior
- Fusion weight adjustment and normalization
- Minimum weight enforcement
- Threshold filtering in _aggregate_results
- Checkpoint save/load for learned parameters
"""

import pytest

from src.agents.blue_agent.agent import BlueAgent, BlueAgentConfig, DetectionIssue
from src.data.misleader_types import MisleaderType

# ===== Fixtures =====


@pytest.fixture
def agent():
    """Create a BlueAgent with default config (no LLM)."""
    config = BlueAgentConfig(
        enable_vision_analysis=False,
        enable_llm_reasoning=False,
        enable_fusion=False,
    )
    return BlueAgent(config=config)


@pytest.fixture
def agent_with_fusion():
    """Create a BlueAgent with fusion enabled."""
    config = BlueAgentConfig(
        enable_vision_analysis=False,
        enable_llm_reasoning=False,
        enable_fusion=True,
    )
    return BlueAgent(config=config)


# ===== Threshold Adjustment Tests =====


class TestThresholdAdjustment:
    """Test EMA threshold adjustment logic."""

    def test_missed_detection_lowers_threshold(self, agent):
        """Missing a misleader type should lower its threshold (more sensitive)."""
        old_threshold = agent.thresholds.get("truncated_axis", 0.5)

        agent._adjust_thresholds(missed_type="truncated_axis")

        new_threshold = agent.thresholds["truncated_axis"]
        assert new_threshold < old_threshold

    def test_false_positive_raises_threshold(self, agent):
        """False positive should raise threshold (less sensitive)."""
        old_threshold = agent.thresholds.get("truncated_axis", 0.5)

        agent._adjust_thresholds(false_positive_type="truncated_axis")

        new_threshold = agent.thresholds["truncated_axis"]
        assert new_threshold > old_threshold

    def test_ema_toward_target_on_miss(self, agent):
        """Missed detection should EMA toward 0.3."""
        lr = agent.config.threshold_lr  # 0.1
        old = 0.5
        agent.thresholds["truncated_axis"] = old

        agent._adjust_thresholds(missed_type="truncated_axis")

        expected = old * (1 - lr) + 0.3 * lr
        assert abs(agent.thresholds["truncated_axis"] - expected) < 1e-10

    def test_ema_toward_target_on_false_positive(self, agent):
        """False positive should EMA toward 0.7."""
        lr = agent.config.threshold_lr  # 0.1
        old = 0.5
        agent.thresholds["truncated_axis"] = old

        agent._adjust_thresholds(false_positive_type="truncated_axis")

        expected = old * (1 - lr) + 0.7 * lr
        assert abs(agent.thresholds["truncated_axis"] - expected) < 1e-10

    def test_new_type_gets_default_threshold(self, agent):
        """Adjusting a new type should start from default 0.5."""
        agent._adjust_thresholds(missed_type="cherry_picking")

        # Should exist now, and be lower than 0.5
        assert "cherry_picking" in agent.thresholds
        assert agent.thresholds["cherry_picking"] < 0.5

    def test_repeated_misses_converge_to_low(self, agent):
        """Repeated misses should drive threshold toward 0.3."""
        agent.thresholds["truncated_axis"] = 0.5

        for _ in range(50):
            agent._adjust_thresholds(missed_type="truncated_axis")

        # Should converge close to 0.3
        assert abs(agent.thresholds["truncated_axis"] - 0.3) < 0.01

    def test_repeated_false_positives_converge_to_high(self, agent):
        """Repeated false positives should drive threshold toward 0.7."""
        agent.thresholds["truncated_axis"] = 0.5

        for _ in range(50):
            agent._adjust_thresholds(false_positive_type="truncated_axis")

        # Should converge close to 0.7
        assert abs(agent.thresholds["truncated_axis"] - 0.7) < 0.01

    def test_none_args_do_nothing(self, agent):
        """Passing None for both args should not change any thresholds."""
        old_thresholds = dict(agent.thresholds)
        agent._adjust_thresholds(missed_type=None, false_positive_type=None)
        assert agent.thresholds == old_thresholds


# ===== Fusion Weight Adjustment Tests =====


class TestFusionWeightAdjustment:
    """Test EMA fusion weight adjustment logic."""

    def test_correct_source_weight_increases(self, agent):
        """Weight of correct source should increase."""
        old_visual = agent.config.fusion_visual_weight

        agent._adjust_fusion_weights("visual")

        assert agent.config.fusion_visual_weight > old_visual

    def test_other_sources_decrease(self, agent):
        """Weights of non-correct sources should decrease."""
        old_config = agent.config.fusion_config_weight
        old_data = agent.config.fusion_data_weight

        agent._adjust_fusion_weights("visual")

        # At least one should decrease
        assert (
            agent.config.fusion_config_weight < old_config
            or agent.config.fusion_data_weight < old_data
        )

    def test_weights_sum_to_one(self, agent):
        """Weights should always sum to 1.0 after adjustment."""
        for source in ["visual", "config", "data"]:
            agent._adjust_fusion_weights(source)

            total = (
                agent.config.fusion_visual_weight
                + agent.config.fusion_config_weight
                + agent.config.fusion_data_weight
            )
            assert abs(total - 1.0) < 1e-10

    def test_minimum_weight_enforced(self, agent):
        """No weight should go below min_fusion_weight."""
        min_w = agent.config.min_fusion_weight  # 0.1

        # Repeatedly boost visual to push others down
        for _ in range(100):
            agent._adjust_fusion_weights("visual")

        assert agent.config.fusion_config_weight >= min_w - 1e-10
        assert agent.config.fusion_data_weight >= min_w - 1e-10

    def test_invalid_source_does_nothing(self, agent):
        """Unknown source should not modify weights."""
        old_v = agent.config.fusion_visual_weight
        old_c = agent.config.fusion_config_weight
        old_d = agent.config.fusion_data_weight

        agent._adjust_fusion_weights("unknown_source")

        assert agent.config.fusion_visual_weight == old_v
        assert agent.config.fusion_config_weight == old_c
        assert agent.config.fusion_data_weight == old_d

    def test_fusion_engine_synced(self, agent_with_fusion):
        """Fusion engine weights should be updated when fusion weights change."""
        agent_with_fusion._adjust_fusion_weights("config")

        if agent_with_fusion._fusion_engine:
            assert (
                agent_with_fusion._fusion_engine.config_weight
                == agent_with_fusion.config.fusion_config_weight
            )


# ===== Threshold Filtering Tests =====


class TestThresholdFiltering:
    """Test _apply_thresholds filtering logic."""

    def test_issue_above_threshold_kept(self, agent):
        """Issues with confidence above threshold should be kept."""
        agent.thresholds["truncated_axis"] = 0.5
        issues = [
            DetectionIssue(
                issue_type=MisleaderType.TRUNCATED_AXIS,
                severity=0.7,
                confidence=0.8,
                description="test",
            ),
        ]
        filtered = agent._apply_thresholds(issues)
        assert len(filtered) == 1

    def test_issue_below_threshold_removed(self, agent):
        """Issues with confidence below threshold should be filtered out."""
        agent.thresholds["truncated_axis"] = 0.9
        issues = [
            DetectionIssue(
                issue_type=MisleaderType.TRUNCATED_AXIS,
                severity=0.7,
                confidence=0.5,
                description="test",
            ),
        ]
        filtered = agent._apply_thresholds(issues)
        assert len(filtered) == 0

    def test_default_threshold_for_unknown_type(self, agent):
        """Types not in thresholds dict should use confidence_threshold."""
        issues = [
            DetectionIssue(
                issue_type=MisleaderType.CHERRY_PICKING,
                severity=0.6,
                confidence=0.6,  # Above default 0.5
                description="test",
            ),
        ]
        filtered = agent._apply_thresholds(issues)
        assert len(filtered) == 1

    def test_mixed_filtering(self, agent):
        """Mixed issues should be filtered individually."""
        agent.thresholds["truncated_axis"] = 0.9  # high threshold
        agent.thresholds["inverted_axis"] = 0.3  # low threshold

        issues = [
            DetectionIssue(
                issue_type=MisleaderType.TRUNCATED_AXIS,
                severity=0.7,
                confidence=0.5,
                description="will be filtered",
            ),
            DetectionIssue(
                issue_type=MisleaderType.INVERTED_AXIS,
                severity=0.6,
                confidence=0.5,
                description="will pass",
            ),
        ]
        filtered = agent._apply_thresholds(issues)
        assert len(filtered) == 1
        assert filtered[0].issue_type == MisleaderType.INVERTED_AXIS


# ===== Update Integration Tests =====


class TestUpdateIntegration:
    """Test update() correctly dispatches to threshold and fusion adjustments."""

    def test_enriched_feedback_missed_type(self, agent):
        """Enriched feedback with missed_misleader_type should adjust thresholds."""
        old = agent.thresholds.get("truncated_axis", 0.5)

        agent.update(
            reward=-0.5,
            feedback={
                "misleading_chart": None,
                "missed_misleader_type": "truncated_axis",
            },
        )

        assert agent.thresholds["truncated_axis"] < old

    def test_enriched_feedback_false_positive(self, agent):
        """Enriched feedback with false_positive_type should raise threshold."""
        old = agent.thresholds.get("truncated_axis", 0.5)

        agent.update(
            reward=-0.5,
            feedback={
                "misleading_chart": None,
                "false_positive_type": "truncated_axis",
            },
        )

        assert agent.thresholds["truncated_axis"] > old

    def test_enriched_feedback_correct_source(self, agent):
        """Enriched feedback with correct_source should adjust fusion weights."""
        old_visual = agent.config.fusion_visual_weight

        agent.update(
            reward=1.0,
            feedback={
                "misleading_chart": None,
                "correct_source": "visual",
            },
        )

        assert agent.config.fusion_visual_weight > old_visual

    def test_legacy_feedback_still_works(self, agent):
        """Legacy feedback format should not crash."""
        # Legacy format: just {"misleading_chart": ...}
        agent.update(reward=1.0, feedback={"misleading_chart": None})
        # Should not raise

    def test_non_dict_feedback_still_works(self, agent):
        """Non-dict feedback should not crash (backward compatibility)."""
        agent.update(reward=1.0, feedback=None)
        # Should not raise


# ===== Checkpoint Tests =====


class TestBlueAgentCheckpoint:
    """Test checkpoint save/load for learned parameters."""

    def test_get_model_state(self, agent):
        """_get_model_state should include thresholds and fusion weights."""
        state = agent._get_model_state()
        assert "thresholds" in state
        assert "fusion_visual_weight" in state
        assert "fusion_config_weight" in state
        assert "fusion_data_weight" in state

    def test_load_model_state(self, agent):
        """_load_model_state should restore thresholds and weights."""
        state = {
            "thresholds": {"truncated_axis": 0.3, "new_type": 0.8},
            "fusion_visual_weight": 0.5,
            "fusion_config_weight": 0.3,
            "fusion_data_weight": 0.2,
        }

        agent._load_model_state(state)

        assert agent.thresholds["truncated_axis"] == 0.3
        assert agent.thresholds["new_type"] == 0.8
        assert agent.config.fusion_visual_weight == 0.5
        assert agent.config.fusion_config_weight == 0.3
        assert agent.config.fusion_data_weight == 0.2

    def test_roundtrip_state(self, agent):
        """Save and load should reproduce exact state."""
        # Modify state
        agent._adjust_thresholds(missed_type="truncated_axis")
        agent._adjust_fusion_weights("config")

        # Save
        state = agent._get_model_state()

        # Create fresh agent and load
        new_agent = BlueAgent(
            config=BlueAgentConfig(
                enable_vision_analysis=False,
                enable_llm_reasoning=False,
                enable_fusion=False,
            )
        )
        new_agent._load_model_state(state)

        # Verify
        assert (
            new_agent.thresholds["truncated_axis"] == agent.thresholds["truncated_axis"]
        )
        assert (
            new_agent.config.fusion_visual_weight == agent.config.fusion_visual_weight
        )
        assert (
            new_agent.config.fusion_config_weight == agent.config.fusion_config_weight
        )

    def test_summary_methods(self, agent):
        """Summary methods should return expected format."""
        thresholds = agent.get_threshold_summary()
        assert isinstance(thresholds, dict)
        assert "truncated_axis" in thresholds

        fusion = agent.get_fusion_weight_summary()
        assert "visual" in fusion
        assert "config" in fusion
        assert "data" in fusion
        assert abs(sum(fusion.values()) - 1.0) < 1e-10


# ===== EMA Learning Rate Tests =====


class TestEMALearningRate:
    """Test behavior with different EMA learning rates."""

    def test_high_lr_changes_more(self):
        """Higher learning rate should cause larger threshold changes."""
        agent_fast = BlueAgent(
            BlueAgentConfig(
                threshold_lr=0.3,
                enable_vision_analysis=False,
                enable_llm_reasoning=False,
                enable_fusion=False,
            )
        )
        agent_slow = BlueAgent(
            BlueAgentConfig(
                threshold_lr=0.05,
                enable_vision_analysis=False,
                enable_llm_reasoning=False,
                enable_fusion=False,
            )
        )

        for a in [agent_fast, agent_slow]:
            a.thresholds["truncated_axis"] = 0.5
            a._adjust_thresholds(missed_type="truncated_axis")

        # Fast agent should have moved more
        fast_change = abs(0.5 - agent_fast.thresholds["truncated_axis"])
        slow_change = abs(0.5 - agent_slow.thresholds["truncated_axis"])
        assert fast_change > slow_change
