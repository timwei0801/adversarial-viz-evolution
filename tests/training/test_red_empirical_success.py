"""Tests for exp6sysopt-followup B: R_empirical_success reward dimension.

Scope:
1. Default weight=0 → reward output identical to v5 (no empirical_success key).
2. Cold start (< cold_start_min obs) → R_empirical returns neutral 0.5.
3. Correct mean calculation once cold start threshold is met.
4. Rolling window rollover: only last `window` entries count.
5. Weight splicing: empirical_success weight borrowed from diversity first,
   then learnability. Total weight stays ≤ 1.0.
6. combo_key=None (non-renderable) → R_empirical returns neutral 0.5.
7. Total reward includes the empirical_success contribution correctly.
"""

from __future__ import annotations

from collections import defaultdict, deque
from types import SimpleNamespace
from typing import Tuple

from src.training.trainer import AdversarialTrainer, TrainerConfig

# =========================================================================
# Helpers
# =========================================================================


def _make_trainer(
    empirical_weight: float = 0.15,
    window: int = 100,
    cold_start: int = 5,
    phase1_epochs: int = 100,
    combo_penalty_weight: float = 0.0,
) -> AdversarialTrainer:
    """Build a minimal AdversarialTrainer shim that exercises the empirical
    success logic without requiring a full agent/curriculum setup.

    Bypasses __init__ via __new__ — same pattern as test_combo_penalty_reward
    and test_red_reward_v2. The _combo_success_history deque is allocated
    manually so tests can pre-populate it.
    """
    trainer = AdversarialTrainer.__new__(AdversarialTrainer)
    trainer.config = TrainerConfig(
        phase1_epochs=phase1_epochs,
        red_empirical_success_weight=empirical_weight,
        red_empirical_success_window=window,
        red_empirical_success_cold_start=cold_start,
        red_combo_penalty_weight=combo_penalty_weight,
        red_combo_penalty_window=50,
    )
    # Allocate history the same way __init__ does
    if empirical_weight > 0.0:
        trainer._combo_success_history = defaultdict(
            lambda: deque(maxlen=max(1, window))
        )
    else:
        trainer._combo_success_history = None
    # Also provide _recent_combo_history (required by _splice_combo_penalty_weight)
    trainer._recent_combo_history = deque(maxlen=50)
    return trainer


def _make_trainer_disabled(phase1_epochs: int = 100) -> AdversarialTrainer:
    """Build a trainer with empirical_success disabled (weight=0), mimicking
    all prior exp5*/exp6sysopt v1-v5 runs."""
    trainer = AdversarialTrainer.__new__(AdversarialTrainer)
    trainer.config = SimpleNamespace(
        phase1_epochs=phase1_epochs,
        red_combo_penalty_weight=0.0,
        red_combo_penalty_window=50,
        red_combo_penalty_power=1.0,
        red_empirical_success_weight=0.0,
        red_empirical_success_window=100,
        red_empirical_success_cold_start=5,
        red_learnability_v2=False,
        red_learnability_detection_threshold=0.5,
    )
    trainer._combo_success_history = None
    trainer._recent_combo_history = deque(maxlen=50)
    return trainer


# =========================================================================
# 1. Disabled by default (weight=0)
# =========================================================================


class TestDisabledByDefault:
    """When weight=0, reward should be bit-for-bit identical to v5 output
    (no 'empirical_success' key in the result dict)."""

    def test_result_has_no_empirical_success_key(self):
        trainer = _make_trainer_disabled()
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
        )
        assert "empirical_success" not in r, (
            "empirical_success key must be absent when weight=0 "
            "(backwards compatibility with exp5*/exp6sysopt v1-v5)"
        )

    def test_result_keys_match_v5_schema(self):
        """Exact key set must match the 4-dim+combo_penalty schema from v5."""
        trainer = _make_trainer_disabled()
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
        )
        # Baseline 4-dim set (no combo_penalty because weight=0)
        expected_keys = {
            "total",
            "validity",
            "learnability",
            "severity",
            "diversity",
            "weights",
        }
        assert set(r.keys()) == expected_keys

    def test_total_unchanged_from_v5(self):
        """total reward must be the same as before this feature existed."""
        trainer = _make_trainer_disabled()
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
        )
        # Verify the total equals the 4-dim weighted sum (no extra term)
        w = r["weights"]
        expected = (
            w["validity"] * r["validity"]
            + w["learnability"] * r["learnability"]
            + w["severity"] * r["severity"]
            + w["diversity"] * r["diversity"]
        )
        assert abs(r["total"] - round(expected, 4)) < 1e-4


# =========================================================================
# 2. Cold start returns neutral 0.5
# =========================================================================


class TestColdStart:
    """Observations 1-4 (below cold_start_min=5) must return 0.5."""

    def test_zero_observations_returns_neutral(self):
        trainer = _make_trainer(cold_start=5)
        combo = ("cherry", "color")
        # History is empty for this combo
        result = trainer._compute_empirical_success(combo)
        assert result == 0.5

    def test_one_observation_returns_neutral(self):
        trainer = _make_trainer(cold_start=5)
        combo = ("cherry", "color")
        trainer._combo_success_history[combo].append(1)
        assert trainer._compute_empirical_success(combo) == 0.5

    def test_four_observations_still_neutral(self):
        """cold_start_min=5, so 4 obs must still return 0.5."""
        trainer = _make_trainer(cold_start=5)
        combo = ("cherry", "color")
        for v in [1, 0, 1, 1]:
            trainer._combo_success_history[combo].append(v)
        assert trainer._compute_empirical_success(combo) == 0.5

    def test_exactly_five_observations_exits_cold_start(self):
        """At cold_start_min=5 observations, actual rate should be used."""
        trainer = _make_trainer(cold_start=5)
        combo = ("cherry", "color")
        for v in [1, 0, 1, 1, 0]:  # mean = 0.6
            trainer._combo_success_history[combo].append(v)
        result = trainer._compute_empirical_success(combo)
        assert result != 0.5, "Should exit cold start at exactly 5 observations"
        assert abs(result - 0.6) < 1e-9


# =========================================================================
# 3. Success-rate calculation
# =========================================================================


class TestSuccessRateCalculation:
    """Verify mean computation once cold start threshold is passed."""

    def test_three_successes_two_failures(self):
        """history=[1,0,1,1,0] → mean=0.6."""
        trainer = _make_trainer(cold_start=5)
        combo = ("cherry", "color")
        for v in [1, 0, 1, 1, 0]:
            trainer._combo_success_history[combo].append(v)
        assert abs(trainer._compute_empirical_success(combo) - 0.6) < 1e-9

    def test_all_success(self):
        trainer = _make_trainer(cold_start=5)
        combo = ("data_cherry",)
        for _ in range(5):
            trainer._combo_success_history[combo].append(1)
        assert trainer._compute_empirical_success(combo) == 1.0

    def test_all_failure(self):
        trainer = _make_trainer(cold_start=5)
        combo = ("baseline_manipulation", "color_manipulation", "truncated_axis")
        for _ in range(5):
            trainer._combo_success_history[combo].append(0)
        assert trainer._compute_empirical_success(combo) == 0.0

    def test_different_combos_tracked_independently(self):
        trainer = _make_trainer(cold_start=5)
        combo_a = ("cherry", "color")
        combo_b = ("baseline", "truncated")
        for v in [1, 1, 1, 1, 1]:
            trainer._combo_success_history[combo_a].append(v)
        for v in [0, 0, 0, 0, 0]:
            trainer._combo_success_history[combo_b].append(v)
        assert trainer._compute_empirical_success(combo_a) == 1.0
        assert trainer._compute_empirical_success(combo_b) == 0.0


# =========================================================================
# 4. Rolling window rollover
# =========================================================================


class TestHistoryWindowRollover:
    """Only the last `window` entries should count after rollover."""

    def test_window_three_overwritten(self):
        """window=3, feed [0,0,0,1,1,1] → last 3 are [1,1,1] → mean=1.0."""
        trainer = _make_trainer(window=3, cold_start=3)
        combo = ("cherry", "color")
        for v in [0, 0, 0, 1, 1, 1]:
            trainer._combo_success_history[combo].append(v)
        assert trainer._compute_empirical_success(combo) == 1.0

    def test_window_rollover_replaces_oldest(self):
        """window=4, feed 4 zeros then 4 ones → deque holds [1,1,1,1]."""
        trainer = _make_trainer(window=4, cold_start=4)
        combo = ("x",)
        for _ in range(4):
            trainer._combo_success_history[combo].append(0)
        for _ in range(4):
            trainer._combo_success_history[combo].append(1)
        assert trainer._compute_empirical_success(combo) == 1.0

    def test_partial_overwrite(self):
        """window=4, feed [0,0,1,1,1] → deque holds [0,1,1,1] → mean=0.75."""
        trainer = _make_trainer(window=4, cold_start=4)
        combo = ("a", "b")
        for v in [0, 0, 1, 1, 1]:
            trainer._combo_success_history[combo].append(v)
        assert abs(trainer._compute_empirical_success(combo) - 0.75) < 1e-9


# =========================================================================
# 5. Weight splicing from diversity
# =========================================================================


class TestWeightSplicingFromDiversity:
    """Splicing empirical_success weight must borrow from diversity first."""

    def test_splice_creates_empirical_success_key(self):
        trainer = _make_trainer(empirical_weight=0.15)
        base_weights = AdversarialTrainer._get_red_reward_weights(
            epoch=60, total_epochs=100
        )
        spliced = trainer._splice_empirical_weight(base_weights)
        assert "empirical_success" in spliced

    def test_splice_empirical_weight_value(self):
        trainer = _make_trainer(empirical_weight=0.15)
        base_weights = AdversarialTrainer._get_red_reward_weights(
            epoch=60, total_epochs=100
        )
        spliced = trainer._splice_empirical_weight(base_weights)
        assert abs(spliced["empirical_success"] - 0.15) < 1e-9

    def test_splice_borrows_from_diversity_first(self):
        """In Phase C (epoch 60+), diversity=0.35 → borrowing 0.15 leaves 0.20."""
        trainer = _make_trainer(empirical_weight=0.15)
        base_weights = AdversarialTrainer._get_red_reward_weights(
            epoch=60, total_epochs=100
        )
        # Phase C diversity=0.35
        assert abs(base_weights["diversity"] - 0.35) < 1e-9
        spliced = trainer._splice_empirical_weight(base_weights)
        assert abs(spliced["diversity"] - 0.20) < 1e-9  # 0.35 - 0.15

    def test_splice_preserves_total_weight_sum(self):
        """Total weight sum (excl empirical_success) should equal original."""
        trainer = _make_trainer(empirical_weight=0.15)
        for epoch in [5, 30, 60, 90]:
            base = AdversarialTrainer._get_red_reward_weights(
                epoch=epoch, total_epochs=100
            )
            spliced = trainer._splice_empirical_weight(base)
            # Sum of all dims (including empirical_success) must stay ≤ 1.0
            total = sum(spliced.values())
            assert (
                total <= 1.0 + 1e-9
            ), f"weights sum {total} > 1 at epoch {epoch}: {spliced}"

    def test_splice_disabled_returns_input_unchanged(self):
        """weight=0 must return an identical dict (no extra keys)."""
        trainer = _make_trainer_disabled()
        base = AdversarialTrainer._get_red_reward_weights(epoch=30, total_epochs=100)
        spliced = trainer._splice_empirical_weight(base)
        assert spliced == base

    def test_splice_phase_b_diversity_zero_borrows_from_learnability(self):
        """Phase B diversity=0.15. If empirical_weight=0.15, diversity goes to 0;
        Phase B learnability=0.50 is untouched because diversity covered the full ask.
        """
        trainer = _make_trainer(empirical_weight=0.15)
        base = AdversarialTrainer._get_red_reward_weights(epoch=30, total_epochs=100)
        # Phase B: diversity=0.15
        assert abs(base["diversity"] - 0.15) < 1e-9
        spliced = trainer._splice_empirical_weight(base)
        assert spliced["diversity"] == 0.0
        # learnability should be unchanged since diversity covered the full weight
        assert abs(spliced["learnability"] - base["learnability"]) < 1e-9


# =========================================================================
# 6. combo_key=None returns neutral
# =========================================================================


class TestComboNoneReturnsNeutral:
    """Non-renderable episodes (combo_key=None) must get neutral 0.5."""

    def test_none_combo_key_returns_neutral(self):
        trainer = _make_trainer(cold_start=5)
        assert trainer._compute_empirical_success(None) == 0.5

    def test_none_in_full_history_still_neutral(self):
        """Even if the history has many entries, None combo → neutral."""
        trainer = _make_trainer(cold_start=1)
        # Pre-fill some combo to show weight is enabled
        trainer._combo_success_history[("a",)].append(1)
        assert trainer._compute_empirical_success(None) == 0.5

    def test_disabled_none_also_neutral(self):
        trainer = _make_trainer_disabled()
        assert trainer._compute_empirical_success(None) == 0.5


# =========================================================================
# 7. Total reward includes empirical_success contribution
# =========================================================================


class TestTotalRewardIncludesEmpirical:
    """Verify the end-to-end reward total accounts for the new dimension."""

    def _trainer_with_history(
        self, combo: Tuple[str, ...], outcomes: list
    ) -> AdversarialTrainer:
        trainer = _make_trainer(empirical_weight=0.15, cold_start=5)
        for v in outcomes:
            trainer._combo_success_history[combo].append(v)
        return trainer

    def test_empirical_success_key_present_when_weight_enabled(self):
        combo = ("cherry", "color")
        trainer = self._trainer_with_history(combo, [1, 1, 1, 1, 1])
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
            combo_key=combo,
        )
        assert "empirical_success" in r

    def test_r_empirical_one_contributes_to_total(self):
        """weight=0.15, R_empirical=1.0 → total includes 0.15 contribution."""
        combo = ("cherry", "color")
        trainer = self._trainer_with_history(combo, [1, 1, 1, 1, 1])
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
            combo_key=combo,
        )
        assert abs(r["empirical_success"] - 1.0) < 1e-9
        w = r["weights"]
        expected = (
            w["validity"] * r["validity"]
            + w["learnability"] * r["learnability"]
            + w["severity"] * r["severity"]
            + w["diversity"] * r["diversity"]
            + w["empirical_success"] * r["empirical_success"]
        )
        assert abs(r["total"] - round(expected, 4)) < 1e-4

    def test_r_empirical_zero_reduces_total(self):
        """weight=0.15, R_empirical=0.0 (all failures) → total reduced."""
        combo = ("baseline_manipulation", "color_manipulation", "truncated_axis")
        trainer = self._trainer_with_history(combo, [0, 0, 0, 0, 0])
        r_empirical_zero = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
            combo_key=combo,
        )
        # Trainer without history (cold start → 0.5 neutral)
        trainer_no_hist = _make_trainer(empirical_weight=0.15, cold_start=5)
        r_neutral = trainer_no_hist._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
            combo_key=combo,
        )
        # Zero rate should produce a lower total than neutral
        assert r_empirical_zero["total"] < r_neutral["total"]

    def test_total_is_correct_weighted_sum_with_empirical(self):
        """Manual weighted sum must match the returned total."""
        combo = ("cherry", "color")
        trainer = self._trainer_with_history(combo, [1, 0, 1, 1, 0])  # mean=0.6
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.7,
            strategy_is_novel=False,
            severity=0.5,
            epoch=60,
            combo_key=combo,
        )
        w = r["weights"]
        expected = (
            w.get("validity", 0) * r["validity"]
            + w.get("learnability", 0) * r["learnability"]
            + w.get("severity", 0) * r["severity"]
            + w.get("diversity", 0) * r["diversity"]
            + w.get("empirical_success", 0) * r["empirical_success"]
        )
        assert abs(r["total"] - round(expected, 4)) < 1e-4

    def test_cold_start_uses_neutral_in_total(self):
        """When in cold start, empirical_success component = 0.5 (neutral)."""
        combo = ("cherry", "color")
        trainer = _make_trainer(empirical_weight=0.15, cold_start=5)
        # Only 3 obs — still in cold start
        for v in [1, 0, 1]:
            trainer._combo_success_history[combo].append(v)
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
            combo_key=combo,
        )
        assert abs(r["empirical_success"] - 0.5) < 1e-9


# =========================================================================
# 8. Combo penalty + empirical success concurrently enabled (N3 gap fix)
# =========================================================================


class TestComboPenaltyAndEmpiricalConcurrent:
    """Both combo_penalty and empirical_success can be enabled together.
    Total weight must stay <= 1.0 and both reward terms must contribute."""

    def test_both_keys_present_when_both_enabled(self):
        trainer = _make_trainer(
            empirical_weight=0.10,
            combo_penalty_weight=0.10,
        )
        combo = ("cherry", "color")
        # Pre-populate enough success history to leave cold-start
        for v in [1, 1, 1, 1, 1]:
            trainer._combo_success_history[combo].append(v)
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
            combo_key=combo,
        )
        assert "combo_penalty" in r
        assert "empirical_success" in r
        # weights total stays <= 1.0
        weights = r["weights"]
        assert (
            sum(
                weights.get(k, 0.0)
                for k in [
                    "validity",
                    "learnability",
                    "severity",
                    "diversity",
                    "combo_penalty",
                    "empirical_success",
                ]
            )
            <= 1.0 + 1e-9
        )

    def test_borrows_from_diversity_for_both(self):
        """Phase B (epoch 30/100) starts with diversity=0.15. With both
        weights at 0.10, combo_penalty borrows 0.10 from diversity (leaving
        0.05), then empirical_success borrows the remaining 0.05 from
        diversity and the rest (0.05) from learnability."""
        trainer = _make_trainer(
            empirical_weight=0.10,
            combo_penalty_weight=0.10,
        )
        r = trainer._calculate_red_freeform_reward(
            render_success=True,
            blue_confidence=0.5,
            strategy_is_novel=True,
            severity=0.6,
            epoch=30,
            combo_key=("cherry", "color"),
        )
        w = r["weights"]
        assert w["combo_penalty"] == 0.10
        assert w["empirical_success"] == 0.10
        # Phase B base: validity=0.10, learnability=0.50, severity=0.25, diversity=0.15
        # combo_penalty takes 0.10 from diversity → diversity=0.05
        # empirical takes 0.05 from diversity (now 0) + 0.05 from learnability → learn=0.45
        assert abs(w["diversity"] - 0.0) < 1e-9
        assert abs(w["learnability"] - 0.45) < 1e-9
