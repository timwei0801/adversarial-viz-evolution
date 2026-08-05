"""Tests for exp8 Pilot B: Count-based curiosity intrinsic reward helper.

Scope:
- coef=0.0 always returns 0.0 (disabled, backwards compatible).
- New combo (count=0) gets maximum bonus = coef/sqrt(1) = coef.
- Repeated combos get decaying bonus.
- Bonus is strictly positive for coef>0.
- Bonus decreases monotonically as count increases.
- Different combos are tracked independently.
"""

from __future__ import annotations

from math import sqrt
from typing import Dict, Tuple

import pytest

from src.training.reward import count_based_curiosity_bonus

COMBO_A = ("baseline", "color", "truncated")
COMBO_B = ("cherry", "color")
COMBO_C = ("axis_manipulation",)


# ---------------------------------------------------------------------------
# Disabled (coef=0.0)
# ---------------------------------------------------------------------------


class TestCuriosityDisabled:
    def test_disabled_new_combo(self):
        counts: Dict[Tuple[str, ...], int] = {}
        result = count_based_curiosity_bonus(COMBO_A, counts, coef=0.0)
        assert result == 0.0

    def test_disabled_existing_combo(self):
        counts = {COMBO_A: 100}
        result = count_based_curiosity_bonus(COMBO_A, counts, coef=0.0)
        assert result == 0.0

    def test_disabled_empty_counts(self):
        result = count_based_curiosity_bonus(COMBO_B, {}, coef=0.0)
        assert result == 0.0


# ---------------------------------------------------------------------------
# New combo (count=0) gets maximum bonus
# ---------------------------------------------------------------------------


class TestCuriosityNewCombo:
    def test_new_combo_gets_max_bonus(self):
        # count=0 → bonus = coef / sqrt(0 + 1) = coef
        counts: Dict[Tuple[str, ...], int] = {}
        result = count_based_curiosity_bonus(COMBO_A, counts, coef=0.3)
        assert abs(result - 0.3) < 1e-9

    def test_new_combo_with_other_combos_tracked(self):
        # COMBO_A is new even though COMBO_B has been seen many times
        counts = {COMBO_B: 999}
        result = count_based_curiosity_bonus(COMBO_A, counts, coef=0.3)
        assert abs(result - 0.3) < 1e-9

    def test_different_coef_scales_bonus(self):
        counts: Dict[Tuple[str, ...], int] = {}
        r1 = count_based_curiosity_bonus(COMBO_A, counts, coef=0.3)
        r2 = count_based_curiosity_bonus(COMBO_A, counts, coef=0.6)
        assert abs(r2 - 2 * r1) < 1e-9


# ---------------------------------------------------------------------------
# Bonus decays monotonically with count
# ---------------------------------------------------------------------------


class TestCuriosityDecay:
    def test_bonus_at_count_3(self):
        # count=3 → bonus = 0.3 / sqrt(4) = 0.15
        counts = {COMBO_A: 3}
        result = count_based_curiosity_bonus(COMBO_A, counts, coef=0.3)
        assert abs(result - 0.15) < 1e-9

    def test_bonus_at_count_8(self):
        # count=8 → bonus = 0.3 / sqrt(9) = 0.1
        counts = {COMBO_A: 8}
        result = count_based_curiosity_bonus(COMBO_A, counts, coef=0.3)
        assert abs(result - 0.1) < 1e-9

    def test_monotonic_decrease(self):
        """Verify bonus decreases strictly as count rises: 0 < 1 < 5 < 20 < 99."""
        coef = 0.3
        prev = float("inf")
        for count in [0, 1, 5, 20, 99]:
            result = count_based_curiosity_bonus(COMBO_A, {COMBO_A: count}, coef=coef)
            assert result < prev, f"Expected decrease at count={count}"
            prev = result

    def test_bonus_always_positive_for_nonzero_coef(self):
        for count in [0, 1, 100, 10_000]:
            result = count_based_curiosity_bonus(COMBO_A, {COMBO_A: count}, coef=0.3)
            assert result > 0.0, f"Expected positive bonus at count={count}"

    def test_high_count_approaches_zero(self):
        # At count=10^6 bonus ≈ 0.0003, very small but positive
        result = count_based_curiosity_bonus(COMBO_A, {COMBO_A: 10**6}, coef=0.3)
        assert 0.0 < result < 0.001

    def test_independent_tracking_of_combos(self):
        # COMBO_A seen 100 times, COMBO_B never seen — B should get max bonus
        counts = {COMBO_A: 100}
        r_a = count_based_curiosity_bonus(COMBO_A, counts, coef=0.3)
        r_b = count_based_curiosity_bonus(COMBO_B, counts, coef=0.3)
        assert r_b > r_a
        assert abs(r_b - 0.3) < 1e-9
