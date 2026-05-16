"""v16.1 — Blue reward 4-component asymmetric + auxiliary tests.

Master-spec: docs/handoff/2026-05-16-v16-master-spec.html §2.2, §4.1.

The load-bearing test in this module is
``test_v16_breaks_blue_constant_prediction_collapse``: it encodes the exact
failure mode v15 dual-GRPO hit (Blue collapsing to "always not-misleading")
and must continue to pass for any future reward-weight changes.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict

import pytest

from src.training.blue_reward import (
    DEFAULT_W_ASYM,
    DEFAULT_W_AUX,
    DEFAULT_W_BIN,
    DEFAULT_W_CAL,
    compute_blue_reward,
    compute_main_issues_hit_rate,
)


def _approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return math.isclose(a, b, abs_tol=tol)


# ---------------------------------------------------------------------------
# 1. MASTER-SPEC §4.1 — load-bearing collapse-breaker
# ---------------------------------------------------------------------------


def test_v16_breaks_blue_constant_prediction_collapse(capsys) -> None:
    """The exact v15 failure mode MUST be broken in v16.

    Setup: 8 constant predictions (always not-misleading + empty issues)
    against a 4-valid / 4-misleading batch (the 50/50 mix that triggered
    v15 collapse).

    Pass condition: ``optimal > 1.5 * constant_mean``.
    """
    predictions = [
        {"is_misleading": False, "confidence": 0.0, "main_issues": []}
    ] * 8
    ground_truths = (
        [{"ground_truth_label": "valid",
          "ground_truth_misleader_types": []}] * 4
        + [{"ground_truth_label": "misleading",
            "ground_truth_misleader_types": ["truncated_axis"]}] * 4
    )

    rewards = [
        compute_blue_reward(p, gt)[0]
        for p, gt in zip(predictions, ground_truths)
    ]
    constant_mean = sum(rewards) / len(rewards)

    optimal_r, _ = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.9,
         "main_issues": ["truncated_axis"]},
        {"ground_truth_label": "misleading",
         "ground_truth_misleader_types": ["truncated_axis"]},
    )

    # Print for the v16.1 hand-off report.
    print(
        f"\n[v16 collapse-breaker] optimal={optimal_r:.4f} "
        f"constant_mean={constant_mean:.4f} "
        f"ratio={optimal_r / max(constant_mean, 1e-9):.3f}x"
    )

    assert optimal_r > constant_mean * 1.5, (
        f"v16 reward fails to break collapse: "
        f"optimal={optimal_r:.3f} vs constant_mean={constant_mean:.3f}"
    )


# ---------------------------------------------------------------------------
# 2. Per-component contribution — each weight isolatable
# ---------------------------------------------------------------------------


def test_v16_only_calibration_weight_contributes() -> None:
    """w_cal=1, others=0 → reward == r_calibration."""
    r, c = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.9, "main_issues": ["x"]},
        {"ground_truth_label": "misleading",
         "ground_truth_misleader_types": ["x"]},
        w_cal=1.0, w_bin=0.0, w_asym=0.0, w_aux=0.0,
    )
    assert _approx(r, c["r_calibration"])
    assert _approx(r, 1.0 - 0.01)  # brier=(0.9-1)^2=0.01


def test_v16_only_binary_weight_contributes() -> None:
    """w_bin=1, others=0 → reward == r_classification (0 or 1)."""
    r_correct, _ = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5},
        {"ground_truth_label": "misleading"},
        w_cal=0.0, w_bin=1.0, w_asym=0.0, w_aux=0.0,
    )
    r_wrong, _ = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.5},
        {"ground_truth_label": "misleading"},
        w_cal=0.0, w_bin=1.0, w_asym=0.0, w_aux=0.0,
    )
    assert _approx(r_correct, 1.0)
    assert _approx(r_wrong, 0.0)


def test_v16_only_asymmetric_weight_contributes() -> None:
    """w_asym=1, others=0 → reward == class_weight when correct, else 0.

    For a correct call on a misleading sample, class_weight=2.0 → reward=2.0.
    For a correct call on a valid sample, class_weight=1.0 → reward=1.0.
    """
    r_mis_correct, c_mis = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5},
        {"ground_truth_label": "misleading"},
        w_cal=0.0, w_bin=0.0, w_asym=1.0, w_aux=0.0,
    )
    r_valid_correct, c_valid = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.5},
        {"ground_truth_label": "valid"},
        w_cal=0.0, w_bin=0.0, w_asym=1.0, w_aux=0.0,
    )
    assert _approx(r_mis_correct, 2.0)
    assert _approx(r_valid_correct, 1.0)
    assert c_mis["class_weight_used"] == 2.0
    assert c_valid["class_weight_used"] == 1.0


def test_v16_only_auxiliary_weight_contributes() -> None:
    """w_aux=1, others=0 → reward == main_issues_hit_rate."""
    r_full, _ = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5,
         "main_issues": ["truncated_axis", "color_misleading"]},
        {"ground_truth_label": "misleading",
         "ground_truth_misleader_types": ["truncated_axis", "color_misleading"]},
        w_cal=0.0, w_bin=0.0, w_asym=0.0, w_aux=1.0,
    )
    r_half, _ = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5,
         "main_issues": ["truncated_axis"]},
        {"ground_truth_label": "misleading",
         "ground_truth_misleader_types": ["truncated_axis", "color_misleading"]},
        w_cal=0.0, w_bin=0.0, w_asym=0.0, w_aux=1.0,
    )
    r_zero, _ = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5, "main_issues": ["irrelevant"]},
        {"ground_truth_label": "misleading",
         "ground_truth_misleader_types": ["truncated_axis"]},
        w_cal=0.0, w_bin=0.0, w_asym=0.0, w_aux=1.0,
    )
    assert _approx(r_full, 1.0)
    assert _approx(r_half, 0.5)
    assert _approx(r_zero, 0.0)


# ---------------------------------------------------------------------------
# 3. Asymmetry — misleading-correct > valid-correct
# ---------------------------------------------------------------------------


def test_v16_asymmetry_favors_correct_misleading_calls() -> None:
    """Same pred quality, but gt-misleading correct > gt-valid correct.

    This is the structural property that breaks the v15 "always say
    not-misleading" attractor.
    """
    # Both predictions: perfect calibration + correct class + perfect aux.
    r_mis, _ = compute_blue_reward(
        {"is_misleading": True, "confidence": 1.0,
         "main_issues": ["truncated_axis"]},
        {"ground_truth_label": "misleading",
         "ground_truth_misleader_types": ["truncated_axis"]},
    )
    r_valid, _ = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.0, "main_issues": []},
        {"ground_truth_label": "valid",
         "ground_truth_misleader_types": []},
    )
    # The misleading branch picks up class_weight=2.0 on r_asymmetric.
    # Both share r_cal=1 + r_bin=1 + r_aux=1 (=0.75 weight contribution).
    # Diff = w_asym * (2.0 - 1.0) = 0.25 * 1.0 = 0.25.
    assert r_mis > r_valid
    assert _approx(r_mis - r_valid, DEFAULT_W_ASYM * 1.0)


# ---------------------------------------------------------------------------
# 4. Auxiliary hit-rate semantics
# ---------------------------------------------------------------------------


def test_v16_aux_hit_rate_partial_match() -> None:
    """1 of 2 ground-truth types matched → hit_rate = 0.5."""
    _, c = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5,
         "main_issues": ["truncated_axis", "extra_issue"]},
        {"ground_truth_label": "misleading",
         "ground_truth_misleader_types": ["truncated_axis", "color_misleading"]},
    )
    assert _approx(c["main_issues_hit_rate"], 0.5)


def test_v16_aux_hit_rate_full_match() -> None:
    """All ground-truth types matched → hit_rate = 1.0."""
    _, c = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5,
         "main_issues": ["truncated_axis", "color_misleading"]},
        {"ground_truth_label": "misleading",
         "ground_truth_misleader_types": ["truncated_axis", "color_misleading"]},
    )
    assert _approx(c["main_issues_hit_rate"], 1.0)


def test_v16_aux_hit_rate_no_match() -> None:
    """Disjoint pred vs gt sets → hit_rate = 0.0."""
    _, c = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5,
         "main_issues": ["wrong_type_a", "wrong_type_b"]},
        {"ground_truth_label": "misleading",
         "ground_truth_misleader_types": ["truncated_axis"]},
    )
    assert _approx(c["main_issues_hit_rate"], 0.0)


def test_v16_aux_hit_rate_empty_gt_empty_pred() -> None:
    """Both empty → 1.0 (Blue correctly flagged 'nothing wrong')."""
    _, c = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.1, "main_issues": []},
        {"ground_truth_label": "valid",
         "ground_truth_misleader_types": []},
    )
    assert _approx(c["main_issues_hit_rate"], 1.0)


def test_v16_aux_hit_rate_empty_gt_non_empty_pred() -> None:
    """gt empty + pred non-empty → 0.0 (Blue hallucinated issues)."""
    _, c = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.1,
         "main_issues": ["truncated_axis"]},
        {"ground_truth_label": "valid",
         "ground_truth_misleader_types": []},
    )
    assert _approx(c["main_issues_hit_rate"], 0.0)


def test_v16_compute_main_issues_hit_rate_standalone() -> None:
    """Direct helper invocation — same semantics as via compute_blue_reward."""
    assert _approx(compute_main_issues_hit_rate(["a"], ["a", "b"]), 0.5)
    assert _approx(compute_main_issues_hit_rate(["a", "b"], ["a", "b"]), 1.0)
    assert _approx(compute_main_issues_hit_rate([], []), 1.0)
    assert _approx(compute_main_issues_hit_rate(["x"], []), 0.0)
    assert _approx(compute_main_issues_hit_rate([], ["x"]), 0.0)


# ---------------------------------------------------------------------------
# 5. Edge-case robustness — must not crash, must clamp
# ---------------------------------------------------------------------------


def test_v16_confidence_clamping() -> None:
    """Confidence >1 clamps to 1, <0 clamps to 0."""
    _, c_high = compute_blue_reward(
        {"is_misleading": True, "confidence": 1.5},
        {"ground_truth_label": "misleading",
         "ground_truth_misleader_types": []},
    )
    _, c_low = compute_blue_reward(
        {"is_misleading": False, "confidence": -0.5},
        {"ground_truth_label": "valid",
         "ground_truth_misleader_types": []},
    )
    # Clamped, so brier=(1-1)^2=0 and brier=(0-0)^2=0 in both cases.
    assert _approx(c_high["brier"], 0.0)
    assert _approx(c_low["brier"], 0.0)


def test_v16_missing_prediction_fields_no_crash() -> None:
    """Empty pred dict + minimal gt dict → returns sane reward, no exception."""
    r, c = compute_blue_reward({}, {})
    # pred_label=0, conf=0.5, gt=0 → brier=0.25, r_cal=0.75, r_class=1
    # main_issues=[], gt_types=[] → hit_rate=1.0
    # asymmetric: gt valid → class_weight=1.0, r_class=1 → r_asym=1.0
    expected = (
        DEFAULT_W_CAL * 0.75
        + DEFAULT_W_BIN * 1.0
        + DEFAULT_W_ASYM * 1.0 * 1.0
        + DEFAULT_W_AUX * 1.0
    )
    assert _approx(r, expected)
    assert _approx(c["reward_total"], r)


def test_v16_contradictory_pred_handled() -> None:
    """is_misleading=True + confidence=0.0 is contradictory but legal input.

    Must not crash; should compute Brier on the literal confidence.
    """
    r, c = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.0, "main_issues": []},
        {"ground_truth_label": "misleading",
         "ground_truth_misleader_types": ["truncated_axis"]},
    )
    # brier = (0 - 1)^2 = 1; r_cal = 0; r_class = 1 (pred_label 1 == gt 1)
    # main_issues empty vs gt non-empty → hit_rate = 0
    # asym: misleading * class_weight 2.0 * r_class 1 = 2.0
    assert _approx(c["brier"], 1.0)
    assert _approx(c["r_calibration"], 0.0)
    assert _approx(c["r_classification"], 1.0)
    assert _approx(c["main_issues_hit_rate"], 0.0)


# ---------------------------------------------------------------------------
# 6. Backward compat — legacy alpha/beta path is byte-identical to v15
# ---------------------------------------------------------------------------


def test_v16_legacy_alpha_beta_path_matches_v15_numerics() -> None:
    """Legacy path returns the EXACT v15 2-component reward, components
    dict shows v16-only fields zeroed/None.
    """
    with warnings.catch_warnings():
        # Suppress the one-shot DeprecationWarning we emit on legacy use.
        warnings.simplefilter("ignore", DeprecationWarning)
        r, c = compute_blue_reward(
            {"is_misleading": True, "confidence": 0.9, "main_issues": ["x"]},
            {"ground_truth_label": "misleading",
             "ground_truth_misleader_types": ["x"]},
            alpha=0.6,
            beta=0.4,
        )
    # v15: brier=0.01, r_cal=0.99, r_class=1 → 0.6*0.99 + 0.4*1 = 0.994
    assert _approx(r, 0.994)
    assert _approx(c["brier"], 0.01)
    assert _approx(c["r_calibration"], 0.99)
    assert _approx(c["r_classification"], 1.0)
    # v16-only fields inactive in legacy mode.
    assert c["r_asymmetric"] == 0.0
    assert c["r_auxiliary"] == 0.0
    assert c["main_issues_hit_rate"] is None
    assert c["class_weight_used"] is None


# ---------------------------------------------------------------------------
# 7. Total range — bounded by master-spec §2.2 ceiling
# ---------------------------------------------------------------------------


def test_v16_reward_total_within_master_spec_range() -> None:
    """For default weights, 0 ≤ reward ≤ ~1.30 across a sample grid."""
    grid: list[tuple[Dict[str, Any], Dict[str, Any]]] = [
        # All-zero baseline
        ({"is_misleading": False, "confidence": 0.0, "main_issues": []},
         {"ground_truth_label": "misleading",
          "ground_truth_misleader_types": ["x"]}),
        # Constant-not-misleading on valid sample (collapse partial reward)
        ({"is_misleading": False, "confidence": 0.0, "main_issues": []},
         {"ground_truth_label": "valid",
          "ground_truth_misleader_types": []}),
        # Optimal predictor on misleading
        ({"is_misleading": True, "confidence": 1.0,
          "main_issues": ["truncated_axis", "color"]},
         {"ground_truth_label": "misleading",
          "ground_truth_misleader_types": ["truncated_axis", "color"]}),
        # Wrong-on-misleading + hallucinated issues on valid
        ({"is_misleading": True, "confidence": 1.0,
          "main_issues": ["truncated_axis"]},
         {"ground_truth_label": "valid",
          "ground_truth_misleader_types": []}),
    ]
    for pred, gt in grid:
        r, _ = compute_blue_reward(pred, gt)
        assert 0.0 <= r <= 1.31, f"Reward {r} out of [0, 1.30] for {pred} vs {gt}"

    # The optimal-misleading point must hit the master-spec ceiling ~1.25.
    r_opt, _ = compute_blue_reward(
        {"is_misleading": True, "confidence": 1.0,
         "main_issues": ["truncated_axis"]},
        {"ground_truth_label": "misleading",
         "ground_truth_misleader_types": ["truncated_axis"]},
    )
    # 0.3*1 + 0.3*1 + 0.25*2*1 + 0.15*1 = 1.25
    assert _approx(r_opt, 1.25)


# ---------------------------------------------------------------------------
# 8. Components dict completeness
# ---------------------------------------------------------------------------


def test_v16_components_dict_has_all_expected_keys() -> None:
    """v16 path returns the full 8-key components dict."""
    _, c = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5, "main_issues": ["a"]},
        {"ground_truth_label": "misleading",
         "ground_truth_misleader_types": ["a"]},
    )
    expected_keys = {
        "brier",
        "r_calibration",
        "r_classification",
        "r_asymmetric",
        "r_auxiliary",
        "main_issues_hit_rate",
        "class_weight_used",
        "reward_total",
    }
    assert set(c.keys()) == expected_keys


def test_v16_determinism_same_input_same_output() -> None:
    """Pure function — repeated calls produce identical output."""
    pred = {"is_misleading": True, "confidence": 0.7,
            "main_issues": ["truncated_axis"]}
    gt = {"ground_truth_label": "misleading",
          "ground_truth_misleader_types": ["truncated_axis"]}
    r1, c1 = compute_blue_reward(pred, gt)
    r2, c2 = compute_blue_reward(pred, gt)
    assert _approx(r1, r2)
    for k in c1:
        if c1[k] is None:
            assert c2[k] is None
        else:
            assert _approx(c1[k], c2[k])
