"""Tests for exp8 Pilot A: GAPO frequency penalty helper.

Scope:
- weight=0.0 always returns 0.0 (disabled, backwards compatible).
- Empty history always returns 0.0 (no data → no penalty).
- freq <= threshold returns 0.0 (under threshold → no penalty).
- freq > threshold returns negative penalty proportional to excess.
- Exact threshold boundary: freq == threshold → 0.0.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Tuple

import pytest

from src.training.reward import combo_frequency_penalty

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _history(*items: Tuple[str, ...], maxlen: int = 100) -> Deque[Tuple[str, ...]]:
    """Build a deque from positional args (each arg is a combo_key tuple)."""
    d: Deque[Tuple[str, ...]] = deque(maxlen=maxlen)
    for item in items:
        d.append(item)
    return d


COMBO_A = ("baseline", "color", "truncated")
COMBO_B = ("cherry", "color")
COMBO_C = ("axis_manipulation",)


# ---------------------------------------------------------------------------
# Disabled (weight=0.0)
# ---------------------------------------------------------------------------


class TestGapoDisabled:
    """When weight=0.0 the function must be a no-op regardless of history."""

    def test_disabled_empty_history(self):
        history: Deque[Tuple[str, ...]] = deque()
        result = combo_frequency_penalty(
            COMBO_A, history, weight=0.0, window_size=100, threshold=0.4
        )
        assert result == 0.0

    def test_disabled_high_frequency(self):
        # Even if the combo dominates history, weight=0 → no penalty
        history = _history(*[COMBO_A] * 80, *[COMBO_B] * 20)
        result = combo_frequency_penalty(
            COMBO_A, history, weight=0.0, window_size=100, threshold=0.4
        )
        assert result == 0.0

    def test_disabled_novel_combo(self):
        history = _history(*[COMBO_B] * 100)
        result = combo_frequency_penalty(
            COMBO_A, history, weight=0.0, window_size=100, threshold=0.4
        )
        assert result == 0.0


# ---------------------------------------------------------------------------
# Empty history
# ---------------------------------------------------------------------------


class TestGapoEmptyHistory:
    def test_empty_history_returns_zero(self):
        history: Deque[Tuple[str, ...]] = deque(maxlen=100)
        result = combo_frequency_penalty(
            COMBO_A, history, weight=0.5, window_size=100, threshold=0.4
        )
        assert result == 0.0


# ---------------------------------------------------------------------------
# Below / at threshold → no penalty
# ---------------------------------------------------------------------------


class TestGapoBelowThreshold:
    def test_low_frequency_no_penalty(self):
        # freq=0.20 < threshold=0.4 → no penalty
        history = _history(*[COMBO_A] * 20, *[COMBO_B] * 80)
        result = combo_frequency_penalty(
            COMBO_A, history, weight=0.5, window_size=100, threshold=0.4
        )
        assert result == 0.0

    def test_exact_threshold_no_penalty(self):
        # freq == threshold exactly → max(0, 0) = 0
        history = _history(*[COMBO_A] * 40, *[COMBO_B] * 60)
        result = combo_frequency_penalty(
            COMBO_A, history, weight=0.5, window_size=100, threshold=0.4
        )
        assert result == 0.0

    def test_novel_combo_no_penalty(self):
        # COMBO_C never appeared in history
        history = _history(*[COMBO_A] * 50, *[COMBO_B] * 50)
        result = combo_frequency_penalty(
            COMBO_C, history, weight=0.5, window_size=100, threshold=0.4
        )
        assert result == 0.0


# ---------------------------------------------------------------------------
# Above threshold → negative penalty
# ---------------------------------------------------------------------------


class TestGapoAboveThreshold:
    def test_over_threshold_produces_negative(self):
        # freq=0.60 > threshold=0.4 → excess=0.20 → penalty=-0.5*0.20=-0.10
        history = _history(*[COMBO_A] * 60, *[COMBO_B] * 40)
        result = combo_frequency_penalty(
            COMBO_A, history, weight=0.5, window_size=100, threshold=0.4
        )
        assert result < 0.0
        assert abs(result - (-0.10)) < 1e-6

    def test_full_attractor_maximum_penalty(self):
        # All 100 slots are COMBO_A: freq=1.0 → excess=0.6 → penalty=-0.5*0.6=-0.30
        history = _history(*[COMBO_A] * 100)
        result = combo_frequency_penalty(
            COMBO_A, history, weight=0.5, window_size=100, threshold=0.4
        )
        assert result < 0.0
        assert abs(result - (-0.30)) < 1e-6

    def test_penalty_proportional_to_excess(self):
        # freq=0.80 → excess=0.40 → penalty=-0.5*0.40=-0.20
        history = _history(*[COMBO_A] * 80, *[COMBO_B] * 20)
        result = combo_frequency_penalty(
            COMBO_A, history, weight=0.5, window_size=100, threshold=0.4
        )
        assert abs(result - (-0.20)) < 1e-6

    def test_different_weight_scales_penalty(self):
        # Same history; weight=1.0 → penalty doubled vs weight=0.5
        history_a = _history(*[COMBO_A] * 60, *[COMBO_B] * 40)
        history_b = _history(*[COMBO_A] * 60, *[COMBO_B] * 40)
        r_half = combo_frequency_penalty(
            COMBO_A, history_a, weight=0.5, window_size=100, threshold=0.4
        )
        r_full = combo_frequency_penalty(
            COMBO_A, history_b, weight=1.0, window_size=100, threshold=0.4
        )
        assert abs(r_full - 2 * r_half) < 1e-6

    def test_partial_history_smaller_window(self):
        # Only 10 items, all COMBO_A.  freq=1.0 → excess=0.60 → penalty=-0.5*0.60
        history: Deque[Tuple[str, ...]] = deque(maxlen=50)
        for _ in range(10):
            history.append(COMBO_A)
        result = combo_frequency_penalty(
            COMBO_A, history, weight=0.5, window_size=50, threshold=0.4
        )
        # freq = 10/10 = 1.0 (proportion of actual history, not maxlen)
        assert result < 0.0
        assert abs(result - (-0.30)) < 1e-6
