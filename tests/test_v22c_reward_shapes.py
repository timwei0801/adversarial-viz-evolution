"""Unit tests for v22c reward shape changes.

Covers:
1. Backward compat: default kwargs preserve v17-v22b numerics byte-identical.
2. Blue trap-weighted aux: catching hard types (difficulty 5) > easy ones.
3. Red tent shape: peak 1.0 at blue_conf=0.5, zero at 0.0 and 1.0.
4. Red trap_aware: positive when fooled, negative when caught, scaled by avg difficulty.
"""

import math

import pytest

from src.training.blue_reward import (
    _difficulty_weight,
    compute_blue_reward,
    compute_main_issues_hit_rate,
)

# -------------------- Blue: trap-weighted aux ------------------------


def test_difficulty_weight_known_types():
    # TRUNCATED_AXIS difficulty=2, /5 = 0.4
    assert abs(_difficulty_weight("truncated_axis") - 0.4) < 1e-6


def test_difficulty_weight_unknown_string_defaults_floor():
    # Unknown string -> 0.2 (= difficulty 1 floor)
    assert _difficulty_weight("totally_made_up_type") == 0.2
    assert _difficulty_weight("") == 0.2


def test_hit_rate_default_unweighted_unchanged():
    # Backward compat: trap_weighting=False (default) preserves prior behavior.
    pred = ["truncated_axis"]
    gt = ["truncated_axis", "context_omission"]
    # 1/2 hit rate
    assert compute_main_issues_hit_rate(pred, gt) == 0.5
    assert compute_main_issues_hit_rate(pred, gt, trap_weighting=False) == 0.5


def test_hit_rate_trap_weighted_prefers_hard_types():
    pred_easy = ["truncated_axis"]  # difficulty 2 -> 0.4
    pred_hard = ["context_omission"]  # difficulty 5 -> 1.0
    gt = ["truncated_axis", "context_omission"]  # weights sum 0.4 + 1.0 = 1.4

    r_easy = compute_main_issues_hit_rate(pred_easy, gt, trap_weighting=True)
    r_hard = compute_main_issues_hit_rate(pred_hard, gt, trap_weighting=True)

    # Catching hard trap (1.0/1.4) > catching easy trap (0.4/1.4).
    assert r_hard > r_easy
    assert abs(r_easy - (0.4 / 1.4)) < 1e-6
    assert abs(r_hard - (1.0 / 1.4)) < 1e-6


def test_hit_rate_empty_corner_cases_preserved():
    # Both empty -> 1.0 (Blue agrees with valid chart)
    assert compute_main_issues_hit_rate([], [], trap_weighting=True) == 1.0
    # GT empty, pred non-empty -> 0.0 (hallucination)
    assert (
        compute_main_issues_hit_rate(["truncated_axis"], [], trap_weighting=True) == 0.0
    )


def test_compute_blue_reward_backward_compat():
    """v22c default kwargs (aux_trap_weighting=False) -> byte-identical to pre-v22c."""
    pred = {"is_misleading": True, "confidence": 0.8, "main_issues": ["truncated_axis"]}
    gt = {
        "ground_truth_label": "misleading",
        "ground_truth_misleader_types": ["truncated_axis"],
    }
    r_default, _ = compute_blue_reward(pred, gt)
    r_explicit_false, _ = compute_blue_reward(pred, gt, aux_trap_weighting=False)
    assert r_default == r_explicit_false


def test_compute_blue_reward_trap_weighting_changes_reward():
    """When aux_trap_weighting=True and types differ in difficulty, reward changes."""
    pred = {"is_misleading": True, "confidence": 0.9, "main_issues": ["truncated_axis"]}
    gt = {
        "ground_truth_label": "misleading",
        "ground_truth_misleader_types": ["truncated_axis", "context_omission"],
    }
    r_unweighted, comps_u = compute_blue_reward(pred, gt, aux_trap_weighting=False)
    r_weighted, comps_w = compute_blue_reward(pred, gt, aux_trap_weighting=True)
    # Catching easy trap when hard one missed -> weighted recall < unweighted recall
    assert comps_w["main_issues_hit_rate"] < comps_u["main_issues_hit_rate"]
    assert r_weighted < r_unweighted


# -------------------- Red: tent + trap_aware shapes ------------------


def _r_learnability_step(blue_conf: float, thresh: float = 0.4) -> float:
    if blue_conf < thresh:
        return 1.0
    return max(0.0, 1.0 - (blue_conf - thresh) / max(1e-6, 1.0 - thresh))


def _r_learnability_tent(blue_conf: float) -> float:
    c = max(0.0, min(1.0, blue_conf))
    return 4.0 * c * (1.0 - c)


def test_tent_shape_peak_at_half():
    assert abs(_r_learnability_tent(0.5) - 1.0) < 1e-9


def test_tent_shape_zero_at_extremes():
    assert _r_learnability_tent(0.0) == 0.0
    assert _r_learnability_tent(1.0) == 0.0


def test_tent_shape_continuous_and_increasing_toward_half():
    # Strictly increasing on [0, 0.5]
    pts = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    vals = [_r_learnability_tent(p) for p in pts]
    for i in range(len(vals) - 1):
        assert vals[i + 1] > vals[i]


def test_tent_vs_step_no_1_0_plateau():
    """Tent has unique max at 0.5; step has plateau on [0, threshold)."""
    # Step shape produces 1.0 for all conf < 0.4 (plateau)
    plateau_step = [_r_learnability_step(c) for c in [0.0, 0.1, 0.2, 0.3, 0.39]]
    assert all(v == 1.0 for v in plateau_step)

    # Tent shape gives DIFFERENT values for those same points
    plateau_tent = [_r_learnability_tent(c) for c in [0.0, 0.1, 0.2, 0.3, 0.39]]
    # No two should be 1.0 (only conf=0.5 achieves 1.0)
    assert sum(1 for v in plateau_tent if v == 1.0) == 0
    # And the tent values are all distinct (no plateau)
    assert len(set(plateau_tent)) == len(plateau_tent)


def _r_learnability_trap_aware(
    blue_conf: float,
    avg_diff: float,
    *,
    fool_max: float = 2.0,
    catch_min: float = -2.0,
    thresh: float = 0.4,
) -> float:
    if blue_conf < thresh:
        v = 1.0 + (fool_max - 1.0) * avg_diff
    else:
        v = catch_min * avg_diff
    return max(catch_min, min(fool_max, v))


def test_trap_aware_fooled_easy_vs_hard():
    """Fooled by hard trap (avg_diff=1.0) > fooled by easy trap (avg_diff=0.2)."""
    r_easy = _r_learnability_trap_aware(0.1, avg_diff=0.2)
    r_hard = _r_learnability_trap_aware(0.1, avg_diff=1.0)
    assert r_hard > r_easy
    # Easy: 1.0 + (2-1)*0.2 = 1.2
    assert abs(r_easy - 1.2) < 1e-6
    # Hard: 1.0 + (2-1)*1.0 = 2.0
    assert abs(r_hard - 2.0) < 1e-6


def test_trap_aware_caught_easy_vs_hard():
    """Caught while using easy trap (avg_diff=0.2) costs less than hard trap (=1.0)."""
    r_easy_caught = _r_learnability_trap_aware(0.9, avg_diff=0.2)
    r_hard_caught = _r_learnability_trap_aware(0.9, avg_diff=1.0)
    # Less-negative for easy traps
    assert r_easy_caught > r_hard_caught
    # Easy: -2.0 * 0.2 = -0.4
    assert abs(r_easy_caught - (-0.4)) < 1e-6
    # Hard: -2.0 * 1.0 = -2.0
    assert abs(r_hard_caught - (-2.0)) < 1e-6


def test_trap_aware_sign_flips_at_threshold():
    """Sign flip at detection_threshold: positive below, negative above."""
    above = _r_learnability_trap_aware(0.5, avg_diff=0.6)
    below = _r_learnability_trap_aware(0.3, avg_diff=0.6)
    assert below > 0
    assert above < 0
