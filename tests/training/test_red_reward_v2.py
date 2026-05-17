"""
Red Agent Reward v2 Tests (Exp5 optimization).

Verifies the 4-dimensional Red reward system introduced after exp5 seed
42/123 analysis showed Red mode-collapsing to low-severity manipulations.

Changes tested:
1. _get_red_reward_weights: 4-dim schedule (validity/learnability/severity/diversity)
   - Warmup 10% (was 30%)
   - Weights at each phase sum to 1.0
   - Validity never exceeds 0.4
2. _calculate_red_freeform_reward: severity dimension added
   - r_severity equals severity iff render_success
   - r_diversity is now binary 0/1 (was 0.3/0.0)
   - Total reward is correct linear combination
"""

from types import SimpleNamespace

import pytest

from src.training.trainer import AdversarialTrainer


# ========== _get_red_reward_weights ==========


class TestGetRedRewardWeights:
    """Verify the dynamic weight schedule."""

    def test_weights_sum_to_one_at_phase_a(self):
        w = AdversarialTrainer._get_red_reward_weights(epoch=5, total_epochs=100)
        assert abs(sum(w.values()) - 1.0) < 1e-9

    def test_weights_sum_to_one_at_phase_b(self):
        w = AdversarialTrainer._get_red_reward_weights(epoch=30, total_epochs=100)
        assert abs(sum(w.values()) - 1.0) < 1e-9

    def test_weights_sum_to_one_at_phase_c(self):
        w = AdversarialTrainer._get_red_reward_weights(epoch=80, total_epochs=100)
        assert abs(sum(w.values()) - 1.0) < 1e-9

    def test_has_four_dimensions(self):
        w = AdversarialTrainer._get_red_reward_weights(epoch=0, total_epochs=100)
        assert set(w.keys()) == {"validity", "learnability", "severity", "diversity"}

    def test_warmup_boundary_at_10_percent(self):
        """Phase A ends at progress=0.1 (was 0.3 in v1)."""
        # At epoch 9 (progress 0.09) → Phase A
        w_warm = AdversarialTrainer._get_red_reward_weights(epoch=9, total_epochs=100)
        assert w_warm["validity"] == 0.4

        # At epoch 10 (progress 0.10) → Phase B (learnability dominates)
        w_attack = AdversarialTrainer._get_red_reward_weights(
            epoch=10, total_epochs=100
        )
        assert w_attack["validity"] == 0.1
        assert w_attack["learnability"] == 0.5

    def test_phase_c_boundary_at_60_percent(self):
        """Phase B → C at progress=0.6."""
        w_b = AdversarialTrainer._get_red_reward_weights(epoch=59, total_epochs=100)
        assert w_b["diversity"] == 0.15

        w_c = AdversarialTrainer._get_red_reward_weights(epoch=60, total_epochs=100)
        assert w_c["diversity"] == 0.35

    def test_validity_never_dominates(self):
        """Validity weight must never exceed 0.4 (prevent 'safe play' collapse)."""
        for epoch in range(0, 100, 5):
            w = AdversarialTrainer._get_red_reward_weights(
                epoch=epoch, total_epochs=100
            )
            assert w["validity"] <= 0.4, (
                f"validity {w['validity']} too high at epoch {epoch}"
            )

    def test_learnability_is_primary_in_attack_phase(self):
        """In Phase B (10-60%), learnability should be the largest weight."""
        for epoch in [10, 30, 50, 59]:
            w = AdversarialTrainer._get_red_reward_weights(
                epoch=epoch, total_epochs=100
            )
            assert w["learnability"] == max(w.values()), (
                f"learnability not dominant at epoch {epoch}: {w}"
            )

    def test_severity_nonzero_everywhere(self):
        """severity weight should always be > 0 to discourage subtle-only play."""
        for epoch in [0, 5, 10, 30, 59, 60, 99]:
            w = AdversarialTrainer._get_red_reward_weights(
                epoch=epoch, total_epochs=100
            )
            assert w["severity"] > 0, (
                f"severity weight is 0 at epoch {epoch}: {w}"
            )

    def test_zero_total_epochs_does_not_divide_by_zero(self):
        """Guard against total_epochs=0."""
        # Should not raise
        w = AdversarialTrainer._get_red_reward_weights(epoch=0, total_epochs=0)
        assert abs(sum(w.values()) - 1.0) < 1e-9


# ========== _calculate_red_freeform_reward ==========


def _make_trainer_shim(phase1_epochs: int = 100) -> AdversarialTrainer:
    """
    Build a minimal AdversarialTrainer shim for testing the reward method.

    We bypass __init__ because full trainer construction requires agents
    and datasets. The reward method only needs self.config.phase1_epochs.
    """
    trainer = AdversarialTrainer.__new__(AdversarialTrainer)
    trainer.config = SimpleNamespace(phase1_epochs=phase1_epochs)
    return trainer


class TestCalculateRedFreeformReward:
    """Verify the 4-dimensional reward calculation."""

    def test_all_four_components_returned(self):
        trainer = _make_trainer_shim()
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
        )
        assert set(r.keys()) == {
            "total",
            "validity",
            "learnability",
            "severity",
            "diversity",
            "weights",
        }

    def test_severity_equals_input_when_render_success(self):
        trainer = _make_trainer_shim()
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=False,
            severity=0.9,
            epoch=30,
        )
        assert r["severity"] == 0.9

    def test_severity_zero_when_render_fail(self):
        trainer = _make_trainer_shim()
        r = trainer._calculate_red_freeform_reward(
            render_success=False,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.9,
            epoch=30,
        )
        assert r["severity"] == 0.0
        assert r["validity"] == 0.0
        assert r["learnability"] == 0.0

    def test_learnability_peaks_at_half_confidence(self):
        trainer = _make_trainer_shim()
        r_boundary = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=False,
            severity=0.3,
            epoch=30,
        )
        r_confident = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.95,
            strategy_is_novel=False,
            severity=0.3,
            epoch=30,
        )
        assert r_boundary["learnability"] == 1.0
        assert r_confident["learnability"] < 0.15  # 1 - |0.95 - 0.5| * 2 = 0.1

    def test_diversity_is_binary(self):
        """v2: diversity is 1.0 or 0.0 (not 0.3 as in v1)."""
        trainer = _make_trainer_shim()
        r_novel = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.3,
            epoch=30,
        )
        r_known = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=False,
            severity=0.3,
            epoch=30,
        )
        assert r_novel["diversity"] == 1.0
        assert r_known["diversity"] == 0.0

    def test_total_is_weighted_sum(self):
        """Total should equal Σ weight_i × component_i."""
        trainer = _make_trainer_shim()
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
        )
        expected = (
            r["weights"]["validity"] * r["validity"]
            + r["weights"]["learnability"] * r["learnability"]
            + r["weights"]["severity"] * r["severity"]
            + r["weights"]["diversity"] * r["diversity"]
        )
        assert abs(r["total"] - round(expected, 4)) < 1e-4

    def test_render_fail_zeros_attack_dimensions(self):
        """When render fails, validity/learnability/severity must be 0.

        Diversity is retained because novelty is about the strategy itself,
        not its rendering success — a novel strategy that failed to render
        still informs exploration signal. This matches v1 behaviour.
        """
        trainer = _make_trainer_shim()
        r = trainer._calculate_red_freeform_reward(
            render_success=False,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.9,
            epoch=30,
        )
        assert r["validity"] == 0.0
        assert r["learnability"] == 0.0
        assert r["severity"] == 0.0
        # Diversity is preserved; total = weight["diversity"] × 1.0
        expected_total = r["weights"]["diversity"] * 1.0
        assert abs(r["total"] - round(expected_total, 4)) < 1e-4

    def test_render_fail_without_novelty_gives_zero(self):
        """Render fail + not novel → everything is 0."""
        trainer = _make_trainer_shim()
        r = trainer._calculate_red_freeform_reward(
            render_success=False,
            blue_confidence=0.5,
            strategy_is_novel=False,
            severity=0.9,
            epoch=30,
        )
        assert r["total"] == 0.0

    def test_severe_novel_boundary_attack_maximizes_reward(self):
        """A render-successful, novel, high-severity, boundary-confidence
        attack should score near the maximum possible reward."""
        trainer = _make_trainer_shim()
        r_best = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,  # boundary → learnability=1.0
            strategy_is_novel=True,  # diversity=1.0
            severity=0.9,  # severity=0.9
            epoch=30,
        )
        # In Phase B (epoch 30, progress 0.3):
        # weights = {validity: 0.1, learnability: 0.5, severity: 0.25, diversity: 0.15}
        # total = 0.1*1.0 + 0.5*1.0 + 0.25*0.9 + 0.15*1.0 = 0.975
        assert r_best["total"] > 0.9

    def test_safe_known_subtle_attack_minimizes_reward(self):
        """A render-successful but safe/known/subtle attack that Blue easily
        detects should score much lower than the best case."""
        trainer = _make_trainer_shim()
        r_poor = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.95,  # Blue is confident → learnability≈0.1
            strategy_is_novel=False,  # diversity=0
            severity=0.3,  # severity=0.3 (subtle)
            epoch=30,
        )
        # weights in Phase B: {0.1, 0.5, 0.25, 0.15}
        # total = 0.1*1 + 0.5*0.1 + 0.25*0.3 + 0.15*0 = 0.225
        assert r_poor["total"] < 0.3

    def test_severity_incentive_increases_reward(self):
        """Higher severity should produce higher reward (holding other inputs)."""
        trainer = _make_trainer_shim()
        r_subtle = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.7,
            strategy_is_novel=False,
            severity=0.3,
            epoch=30,
        )
        r_obvious = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.7,
            strategy_is_novel=False,
            severity=0.9,
            epoch=30,
        )
        assert r_obvious["total"] > r_subtle["total"]


# ========== Regression guard: v1 → v2 behavioural shifts ==========


class TestV1ToV2Regression:
    """Document what changed between v1 and v2 so accidental reverts fail loudly."""

    def test_warmup_shortened_from_30_to_10_percent(self):
        """v1 had Phase A until 30%; v2 ends it at 10%."""
        w_at_20 = AdversarialTrainer._get_red_reward_weights(
            epoch=20, total_epochs=100
        )
        # In v1 this would be validity=0.6. In v2 it's 0.1 (Phase B).
        assert w_at_20["validity"] == 0.1, (
            "Regression: warmup reverted to v1 30% duration"
        )

    def test_severity_dimension_exists(self):
        """v1 had no severity weight; v2 does."""
        w = AdversarialTrainer._get_red_reward_weights(epoch=0, total_epochs=100)
        assert "severity" in w, "Regression: severity dimension missing"
