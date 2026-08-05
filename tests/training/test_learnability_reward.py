"""Tests for the v2 learnability reward formula (修5, exp6sysopt).

The v1 formula peaks at blue_confidence=0.5 — meaning Red is most rewarded
when Blue is exactly on the fence. Combined with Blue's threshold also at
0.5, this created the threshold/learnability deadlock observed across
exp5/5b/5c/5d/5d2/5e (Blue stuck 75-85%, Red stuck 5-15%).

The v2 formula (config.red_learnability_v2 = True) instead rewards true
deception success monotonically:
  - Undetected (blue_conf < detection_threshold): r = 1.0
  - Detected (blue_conf >= detection_threshold): r decays linearly to 0
    at blue_conf = 1.0

These tests guard against regression of the v2 semantics.
"""

from types import SimpleNamespace

import pytest

from src.training.trainer import AdversarialTrainer


def _make_trainer_shim(
    *,
    use_v2: bool = True,
    detection_threshold: float = 0.4,
    phase1_epochs: int = 100,
) -> AdversarialTrainer:
    """Minimal trainer that only exposes the config fields used by reward calc."""
    trainer = AdversarialTrainer.__new__(AdversarialTrainer)
    trainer.config = SimpleNamespace(
        phase1_epochs=phase1_epochs,
        red_learnability_v2=use_v2,
        red_learnability_detection_threshold=detection_threshold,
        red_combo_penalty_weight=0.0,
    )
    return trainer


class TestLearnabilityV2Default:
    """v1 (default) is unchanged — backward compatibility."""

    def test_v2_off_by_default_in_real_config(self):
        from src.training.trainer import TrainerConfig

        cfg = TrainerConfig()
        assert cfg.red_learnability_v2 is False

    def test_v1_peaks_at_half_when_v2_disabled(self):
        trainer = _make_trainer_shim(use_v2=False)
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
        )
        # v1 formula: max(0, 1 - |0.5 - 0.5| * 2) = 1.0
        assert r["learnability"] == pytest.approx(1.0)

    def test_v1_falls_off_at_high_confidence(self):
        trainer = _make_trainer_shim(use_v2=False)
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.85,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
        )
        # v1: max(0, 1 - |0.85 - 0.5| * 2) = max(0, 1 - 0.7) = 0.3
        assert r["learnability"] == pytest.approx(0.3, abs=1e-3)


class TestLearnabilityV2Undetected:
    """Below detection_threshold → full learnability reward."""

    def test_undetected_zero_confidence_gets_max(self):
        trainer = _make_trainer_shim(use_v2=True, detection_threshold=0.4)
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.0,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
        )
        assert r["learnability"] == pytest.approx(1.0)

    def test_undetected_just_below_threshold_gets_max(self):
        trainer = _make_trainer_shim(use_v2=True, detection_threshold=0.4)
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.39,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
        )
        assert r["learnability"] == pytest.approx(1.0)


class TestLearnabilityV2Detected:
    """At or above detection_threshold → linear decay."""

    def test_at_threshold_still_max(self):
        # Boundary attack — most learnable
        trainer = _make_trainer_shim(use_v2=True, detection_threshold=0.4)
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.4,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
        )
        assert r["learnability"] == pytest.approx(1.0)

    def test_full_detection_zero_reward(self):
        trainer = _make_trainer_shim(use_v2=True, detection_threshold=0.4)
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=1.0,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
        )
        assert r["learnability"] == pytest.approx(0.0, abs=1e-6)

    def test_midway_detection_linear_decay(self):
        trainer = _make_trainer_shim(use_v2=True, detection_threshold=0.4)
        # Midway between threshold (0.4) and full detection (1.0) is 0.7
        # span = 1 - 0.4 = 0.6; (0.7 - 0.4) / 0.6 = 0.5; r = 1 - 0.5 = 0.5
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.7,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
        )
        assert r["learnability"] == pytest.approx(0.5, abs=1e-3)


class TestLearnabilityV2DeadlockBroken:
    """The v2 formula must reward high-confidence undetected attacks more
    than v1 did — this is the whole point of the redesign."""

    def test_v2_high_undetected_beats_v1_high_undetected(self):
        v2 = _make_trainer_shim(use_v2=True, detection_threshold=0.4)
        v1 = _make_trainer_shim(use_v2=False)
        # Red emits a strong attack that Blue underestimates — confidence 0.35
        r_v2 = v2._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.35,
            strategy_is_novel=True,
            severity=0.8,
            epoch=30,
        )
        r_v1 = v1._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.35,
            strategy_is_novel=True,
            severity=0.8,
            epoch=30,
        )
        # v2: undetected (0.35 < 0.4) → 1.0
        # v1: max(0, 1 - |0.35 - 0.5| * 2) = max(0, 1 - 0.3) = 0.7
        assert r_v2["learnability"] > r_v1["learnability"]
        assert r_v2["learnability"] == pytest.approx(1.0)
        assert r_v1["learnability"] == pytest.approx(0.7, abs=1e-3)


class TestLearnabilityV2EdgeCases:
    """Boundary values that v1 and v2 both handle."""

    def test_render_failure_zero_in_both_modes(self):
        for v2 in (True, False):
            trainer = _make_trainer_shim(use_v2=v2)
            r = trainer._calculate_red_freeform_reward(
                render_success=False,
                blue_confidence=0.5,
                strategy_is_novel=True,
                severity=0.6,
                epoch=30,
            )
            assert r["learnability"] == 0.0

    def test_threshold_one_does_not_divide_by_zero(self):
        # Edge case: detection_threshold=1.0 means span ≈ 1e-6.
        # All blue_conf < 1.0 are undetected → r=1.0.
        trainer = _make_trainer_shim(use_v2=True, detection_threshold=1.0)
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.99,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
        )
        assert r["learnability"] == pytest.approx(1.0)
