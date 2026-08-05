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
    predictions = [{"is_misleading": False, "confidence": 0.0, "main_issues": []}] * 8
    ground_truths = [
        {"ground_truth_label": "valid", "ground_truth_misleader_types": []}
    ] * 4 + [
        {
            "ground_truth_label": "misleading",
            "ground_truth_misleader_types": ["truncated_axis"],
        }
    ] * 4

    rewards = [
        compute_blue_reward(p, gt)[0] for p, gt in zip(predictions, ground_truths)
    ]
    constant_mean = sum(rewards) / len(rewards)

    optimal_r, _ = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.9, "main_issues": ["truncated_axis"]},
        {
            "ground_truth_label": "misleading",
            "ground_truth_misleader_types": ["truncated_axis"],
        },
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
        {"ground_truth_label": "misleading", "ground_truth_misleader_types": ["x"]},
        w_cal=1.0,
        w_bin=0.0,
        w_asym=0.0,
        w_aux=0.0,
    )
    assert _approx(r, c["r_calibration"])
    assert _approx(r, 1.0 - 0.01)  # brier=(0.9-1)^2=0.01


def test_v16_only_binary_weight_contributes() -> None:
    """w_bin=1, others=0 → reward == r_classification (0 or 1)."""
    r_correct, _ = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5},
        {"ground_truth_label": "misleading"},
        w_cal=0.0,
        w_bin=1.0,
        w_asym=0.0,
        w_aux=0.0,
    )
    r_wrong, _ = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.5},
        {"ground_truth_label": "misleading"},
        w_cal=0.0,
        w_bin=1.0,
        w_asym=0.0,
        w_aux=0.0,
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
        w_cal=0.0,
        w_bin=0.0,
        w_asym=1.0,
        w_aux=0.0,
    )
    r_valid_correct, c_valid = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.5},
        {"ground_truth_label": "valid"},
        w_cal=0.0,
        w_bin=0.0,
        w_asym=1.0,
        w_aux=0.0,
    )
    assert _approx(r_mis_correct, 2.0)
    assert _approx(r_valid_correct, 1.0)
    assert c_mis["class_weight_used"] == 2.0
    assert c_valid["class_weight_used"] == 1.0


def test_v16_only_auxiliary_weight_contributes() -> None:
    """w_aux=1, others=0 → reward == main_issues_hit_rate."""
    r_full, _ = compute_blue_reward(
        {
            "is_misleading": True,
            "confidence": 0.5,
            "main_issues": ["truncated_axis", "color_misleading"],
        },
        {
            "ground_truth_label": "misleading",
            "ground_truth_misleader_types": ["truncated_axis", "color_misleading"],
        },
        w_cal=0.0,
        w_bin=0.0,
        w_asym=0.0,
        w_aux=1.0,
    )
    r_half, _ = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5, "main_issues": ["truncated_axis"]},
        {
            "ground_truth_label": "misleading",
            "ground_truth_misleader_types": ["truncated_axis", "color_misleading"],
        },
        w_cal=0.0,
        w_bin=0.0,
        w_asym=0.0,
        w_aux=1.0,
    )
    r_zero, _ = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5, "main_issues": ["irrelevant"]},
        {
            "ground_truth_label": "misleading",
            "ground_truth_misleader_types": ["truncated_axis"],
        },
        w_cal=0.0,
        w_bin=0.0,
        w_asym=0.0,
        w_aux=1.0,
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
        {"is_misleading": True, "confidence": 1.0, "main_issues": ["truncated_axis"]},
        {
            "ground_truth_label": "misleading",
            "ground_truth_misleader_types": ["truncated_axis"],
        },
    )
    r_valid, _ = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.0, "main_issues": []},
        {"ground_truth_label": "valid", "ground_truth_misleader_types": []},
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
        {
            "is_misleading": True,
            "confidence": 0.5,
            "main_issues": ["truncated_axis", "extra_issue"],
        },
        {
            "ground_truth_label": "misleading",
            "ground_truth_misleader_types": ["truncated_axis", "color_misleading"],
        },
    )
    assert _approx(c["main_issues_hit_rate"], 0.5)


def test_v16_aux_hit_rate_full_match() -> None:
    """All ground-truth types matched → hit_rate = 1.0."""
    _, c = compute_blue_reward(
        {
            "is_misleading": True,
            "confidence": 0.5,
            "main_issues": ["truncated_axis", "color_misleading"],
        },
        {
            "ground_truth_label": "misleading",
            "ground_truth_misleader_types": ["truncated_axis", "color_misleading"],
        },
    )
    assert _approx(c["main_issues_hit_rate"], 1.0)


def test_v16_aux_hit_rate_no_match() -> None:
    """Disjoint pred vs gt sets → hit_rate = 0.0."""
    _, c = compute_blue_reward(
        {
            "is_misleading": True,
            "confidence": 0.5,
            "main_issues": ["wrong_type_a", "wrong_type_b"],
        },
        {
            "ground_truth_label": "misleading",
            "ground_truth_misleader_types": ["truncated_axis"],
        },
    )
    assert _approx(c["main_issues_hit_rate"], 0.0)


def test_v16_aux_hit_rate_empty_gt_empty_pred() -> None:
    """Both empty → 1.0 (Blue correctly flagged 'nothing wrong')."""
    _, c = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.1, "main_issues": []},
        {"ground_truth_label": "valid", "ground_truth_misleader_types": []},
    )
    assert _approx(c["main_issues_hit_rate"], 1.0)


def test_v16_aux_hit_rate_empty_gt_non_empty_pred() -> None:
    """gt empty + pred non-empty → 0.0 (Blue hallucinated issues)."""
    _, c = compute_blue_reward(
        {"is_misleading": False, "confidence": 0.1, "main_issues": ["truncated_axis"]},
        {"ground_truth_label": "valid", "ground_truth_misleader_types": []},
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
        {"ground_truth_label": "misleading", "ground_truth_misleader_types": []},
    )
    _, c_low = compute_blue_reward(
        {"is_misleading": False, "confidence": -0.5},
        {"ground_truth_label": "valid", "ground_truth_misleader_types": []},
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
        {
            "ground_truth_label": "misleading",
            "ground_truth_misleader_types": ["truncated_axis"],
        },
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
            {"ground_truth_label": "misleading", "ground_truth_misleader_types": ["x"]},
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
        (
            {"is_misleading": False, "confidence": 0.0, "main_issues": []},
            {"ground_truth_label": "misleading", "ground_truth_misleader_types": ["x"]},
        ),
        # Constant-not-misleading on valid sample (collapse partial reward)
        (
            {"is_misleading": False, "confidence": 0.0, "main_issues": []},
            {"ground_truth_label": "valid", "ground_truth_misleader_types": []},
        ),
        # Optimal predictor on misleading
        (
            {
                "is_misleading": True,
                "confidence": 1.0,
                "main_issues": ["truncated_axis", "color"],
            },
            {
                "ground_truth_label": "misleading",
                "ground_truth_misleader_types": ["truncated_axis", "color"],
            },
        ),
        # Wrong-on-misleading + hallucinated issues on valid
        (
            {
                "is_misleading": True,
                "confidence": 1.0,
                "main_issues": ["truncated_axis"],
            },
            {"ground_truth_label": "valid", "ground_truth_misleader_types": []},
        ),
    ]
    for pred, gt in grid:
        r, _ = compute_blue_reward(pred, gt)
        # Bug M fix (v24i): wrong predictions now contribute -0.5*class_weight
        # via r_asymmetric, so the floor extends below 0. The lower bound is
        # roughly: -w_asym * 0.5 * max_class_weight = -0.25 * 0.5 * 2 = -0.25
        # (when gt=misleading and pred=valid, the worst case).
        assert -0.30 <= r <= 1.31, f"Reward {r} out of [-0.30, 1.30] for {pred} vs {gt}"

    # The optimal-misleading point must hit the master-spec ceiling ~1.25.
    r_opt, _ = compute_blue_reward(
        {"is_misleading": True, "confidence": 1.0, "main_issues": ["truncated_axis"]},
        {
            "ground_truth_label": "misleading",
            "ground_truth_misleader_types": ["truncated_axis"],
        },
    )
    # 0.3*1 + 0.3*1 + 0.25*2*1 + 0.15*1 = 1.25
    assert _approx(r_opt, 1.25)


# ---------------------------------------------------------------------------
# 8. Components dict completeness
# ---------------------------------------------------------------------------


def test_v16_components_dict_has_all_expected_keys() -> None:
    """v16 path returns the full components dict — all v16-required keys
    must be present.  Newer reward extensions (v22a calibration_type,
    v22c aux_trap_weighting, …) may add diagnostic-only keys; we assert
    superset rather than exact equality so additive extensions don't
    break this test.
    """
    _, c = compute_blue_reward(
        {"is_misleading": True, "confidence": 0.5, "main_issues": ["a"]},
        {"ground_truth_label": "misleading", "ground_truth_misleader_types": ["a"]},
    )
    required_keys = {
        "brier",
        "r_calibration",
        "r_classification",
        "r_asymmetric",
        "r_auxiliary",
        "main_issues_hit_rate",
        "class_weight_used",
        "reward_total",
    }
    assert required_keys.issubset(c.keys()), (
        f"v16 components dict missing required keys: "
        f"{required_keys - set(c.keys())}"
    )


def test_v16_determinism_same_input_same_output() -> None:
    """Pure function — repeated calls produce identical output."""
    pred = {"is_misleading": True, "confidence": 0.7, "main_issues": ["truncated_axis"]}
    gt = {
        "ground_truth_label": "misleading",
        "ground_truth_misleader_types": ["truncated_axis"],
    }
    r1, c1 = compute_blue_reward(pred, gt)
    r2, c2 = compute_blue_reward(pred, gt)
    assert _approx(r1, r2)
    for k in c1:
        v1, v2 = c1[k], c2[k]
        if v1 is None:
            assert v2 is None
        elif isinstance(v1, (bool, str)):
            # Diagnostic-only keys (calibration_type, aux_trap_weighting):
            # require literal equality, not numeric closeness.
            assert v1 == v2
        else:
            assert _approx(v1, v2)


# ===========================================================================
# v16.2 — Red anti-empty modifications penalty (master-spec §2.4)
# ===========================================================================
#
# These tests exercise the Red GRPO worker's new 6th reward dimension. They
# cover (a) the pure step-function helper, (b) master-spec §4.2 monotonicity
# (empty < single < triple), and (c) the v15 backward-compat guarantee that
# ``red_mod_count_weight=0.0`` reproduces v15 5-dim numerics bit-exactly.


from src.training.lora_subprocess_worker_grpo_red import (  # noqa: E402
    DEFAULT_RED_MOD_COUNT_WEIGHT,
    _compute_5dim_red_reward,
    _compute_mod_count_reward,
)


def _mod(field: str = "y_axis.min_value", value: Any = 80) -> Dict[str, Any]:
    """Helper: build a syntactically valid ConfigModification dict."""
    return {
        "field": field,
        "value": value,
        "action": "set",
        "reason": "truncate axis to exaggerate growth",
    }


def _build_red_completion(mods: list[Dict[str, Any]]) -> str:
    """Helper: serialise a Red completion JSON with the given mods list."""
    import json as _json

    return _json.dumps(
        {
            "config_modifications": mods,
            "intended_deception": "exaggerate growth",
            "novelty_claim": "known_combo",
        }
    )


# ---------------------------------------------------------------------------
# 1. Pure helper — _compute_mod_count_reward step function
# ---------------------------------------------------------------------------


def test_v16_mod_count_helper_zero_mods_is_zero() -> None:
    """0 modifications → 0.0 reward (the v15 exploit gets nothing)."""
    assert _compute_mod_count_reward([]) == 0.0


def test_v16_mod_count_helper_single_mod_is_half() -> None:
    """1 modification → 0.5 reward (partial credit for actually attacking)."""
    assert _compute_mod_count_reward([_mod()]) == 0.5


def test_v16_mod_count_helper_two_mods_is_one() -> None:
    """2 modifications → 1.0 reward (the cap kicks in at the first multi-mod)."""
    assert _compute_mod_count_reward([_mod(), _mod("title", "Misleading title")]) == 1.0


def test_v16_mod_count_helper_many_mods_caps_at_one() -> None:
    """5 modifications → still 1.0 — the cap intentionally avoids inflation."""
    mods = [_mod(f"field_{i}", i) for i in range(5)]
    assert _compute_mod_count_reward(mods) == 1.0


def test_v16_mod_count_helper_non_list_input_safe() -> None:
    """Defensive: non-list input (None, str, dict) returns 0.0, no crash."""
    assert _compute_mod_count_reward(None) == 0.0  # type: ignore[arg-type]
    assert _compute_mod_count_reward("not_a_list") == 0.0  # type: ignore[arg-type]
    assert _compute_mod_count_reward({"oops": True}) == 0.0  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Master-spec §4.2 monotonicity — empty < single < triple
# ---------------------------------------------------------------------------


def test_v16_red_empty_lt_single_lt_triple_monotonicity() -> None:
    """Master-spec §4.2 — Red 6-dim total grows monotonically with mod count.

    Same prompt, same metadata; only the mod list length differs. With
    weight=0.15, the gap empty→single is 0.075 and single→triple is 0.075.
    """
    meta = {
        "input_chart_type": "bar",
        "fixed_baseline": None,
        "ia_weight": 0.0,
        "ia_clamp": 0.3,
        "detection_threshold": 0.4,
    }
    weight = DEFAULT_RED_MOD_COUNT_WEIGHT  # 0.15

    empty_completion = _build_red_completion([])
    single_completion = _build_red_completion([_mod()])
    triple_completion = _build_red_completion(
        [_mod(), _mod("title", "Misleading"), _mod("color.primary_color", "red")]
    )

    empty_reward = _compute_5dim_red_reward(
        completion=empty_completion,
        reward_metadata=meta,
        step=0,
        total_steps=1,
        simplified=False,
        real_blue_result=None,
        mod_count_weight=weight,
    )
    single_reward = _compute_5dim_red_reward(
        completion=single_completion,
        reward_metadata=meta,
        step=0,
        total_steps=1,
        simplified=False,
        real_blue_result=None,
        mod_count_weight=weight,
    )
    triple_reward = _compute_5dim_red_reward(
        completion=triple_completion,
        reward_metadata=meta,
        step=0,
        total_steps=1,
        simplified=False,
        real_blue_result=None,
        mod_count_weight=weight,
    )

    print(
        f"\n[v16.2 master-spec §4.2] empty={empty_reward:.4f} "
        f"single={single_reward:.4f} triple={triple_reward:.4f} "
        f"(weight={weight})"
    )

    assert (
        empty_reward < single_reward
    ), f"empty {empty_reward:.4f} must be < single {single_reward:.4f}"
    assert (
        single_reward < triple_reward
    ), f"single {single_reward:.4f} must be < triple {triple_reward:.4f}"


def test_v16_red_anti_empty_contribution_gap_matches_spec() -> None:
    """The 6th-dim contribution to the weighted sum is ``weight × step``.

    We verify this by comparing the SAME completion text at two different
    weight values (0.0 vs 0.15). All other reward components (validity,
    learnability, severity, diversity, IA) are deterministic functions of
    the completion text only, so the difference between the two totals
    isolates the 6th-dim contribution exactly — modulo the [0,1] clamp.
    """
    meta = {
        "detection_threshold": 0.4,
        "ia_weight": 0.0,
    }
    # Use a completion with multi-mods so r_mod_count=1.0 (the largest step).
    # Choose mods whose text + field paths do NOT push the 5-dim total above
    # 1.0 - 0.15 = 0.85 so the clamp doesn't bite when we add the 6th-dim
    # contribution at weight=0.15. legend.position has no severity-keyword
    # overlap and no novelty_claim="possible_new", so r_diversity=0 and
    # severity stays low — total well under 0.85.
    benign_mods = [
        {
            "field": "legend.position",
            "value": "top",
            "action": "set",
            "reason": "rearrange visual layout",
        },
        {
            "field": "legend.orientation",
            "value": "horizontal",
            "action": "set",
            "reason": "alter legend layout",
        },
    ]
    completion = _build_red_completion(benign_mods)

    r_w0 = _compute_5dim_red_reward(
        completion=completion,
        reward_metadata=meta,
        step=0,
        total_steps=1,
        simplified=False,
        real_blue_result=None,
        mod_count_weight=0.0,
    )
    r_w15 = _compute_5dim_red_reward(
        completion=completion,
        reward_metadata=meta,
        step=0,
        total_steps=1,
        simplified=False,
        real_blue_result=None,
        mod_count_weight=0.15,
    )

    expected_gap = 0.15 * 1.0  # multi-mods → r_mod_count = 1.0

    # If r_w15 didn't hit the clamp at 1.0, the gap should be exactly 0.15.
    # Otherwise the gap is min(0.15, 1.0 - r_w0). Both situations are fine
    # for the spec; we just verify the gap is positive and at most expected.
    actual_gap = r_w15 - r_w0
    assert 0.0 < actual_gap <= expected_gap + 1e-9, (
        f"6th-dim contribution out of [0, {expected_gap}]: "
        f"r_w0={r_w0:.4f} r_w15={r_w15:.4f} gap={actual_gap:.4f}"
    )

    # And when the 5-dim total is comfortably below 0.85, the gap equals
    # the full weight × 1.0 step exactly. legend-only completion satisfies
    # this in practice (no severity keywords → low r_severity / r_learnability).
    if r_w0 + expected_gap <= 1.0:
        assert math.isclose(actual_gap, expected_gap, abs_tol=1e-9), (
            f"unclamped 6th-dim contribution should equal {expected_gap}: "
            f"r_w0={r_w0:.6f} r_w15={r_w15:.6f} gap={actual_gap:.6f}"
        )


# ---------------------------------------------------------------------------
# 3. v15 backward compat — weight=0.0 ⇒ byte-identical v15 5-dim numerics
# ---------------------------------------------------------------------------


def test_v16_red_weight_zero_is_v15_byte_identical() -> None:
    """``mod_count_weight=0.0`` MUST reproduce the v15 5-dim total exactly.

    This is the spec's "v16 backward compatible (via weight=0)" guarantee.
    We compare:
      * v15 path: call without the new kwarg (defaults to 0.0)
      * explicit-zero path: call with mod_count_weight=0.0
    Both must equal each other, and both must equal v15's pre-v16.2 numerics
    for the same input (which we encode by the *absence* of the 6th-dim term).
    """
    meta = {
        "input_chart_type": "bar",
        "fixed_baseline": None,
        "ia_weight": 0.0,
        "ia_clamp": 0.3,
        "detection_threshold": 0.4,
    }

    # Use a completion that has SOME modifications so r_validity /
    # r_learnability / r_severity all engage — i.e. a realistic v15 reward
    # surface, not the empty-mod boundary where v16 and v15 collapse to
    # the same numerics trivially.
    completion = _build_red_completion(
        [
            _mod("y_axis.min_value", 80),
            _mod("color.primary_color", "red"),
        ]
    )

    r_no_arg = _compute_5dim_red_reward(
        completion=completion,
        reward_metadata=meta,
        step=0,
        total_steps=1,
        simplified=False,
        real_blue_result=None,
        # no mod_count_weight kwarg — exercises the default value.
    )
    r_explicit_zero = _compute_5dim_red_reward(
        completion=completion,
        reward_metadata=meta,
        step=0,
        total_steps=1,
        simplified=False,
        real_blue_result=None,
        mod_count_weight=0.0,
    )

    assert math.isclose(r_no_arg, r_explicit_zero, abs_tol=0.0), (
        f"weight=0.0 must reproduce default-arg behaviour exactly: "
        f"r_no_arg={r_no_arg} r_explicit_zero={r_explicit_zero}"
    )

    # And the v16 reward with weight=0.15 must DIFFER (multi-mod completion
    # picks up +0.15*1.0=0.15, possibly clamped) — proves the wiring works.
    r_v16 = _compute_5dim_red_reward(
        completion=completion,
        reward_metadata=meta,
        step=0,
        total_steps=1,
        simplified=False,
        real_blue_result=None,
        mod_count_weight=0.15,
    )
    # The multi-mod completion gets r_mod_count=1.0, weight=0.15 → +0.15
    # contribution unless clamped at 1.0. r_no_arg without the 6th dim is
    # at most ~1.0 (5-dim weight sum = 1.0 by construction of
    # _get_reward_weights_grpo). Often the multi-mod completion will hit
    # the clamp, in which case r_v16 == 1.0 >= r_no_arg.
    assert r_v16 >= r_no_arg


def test_v16_red_default_constant_matches_spec() -> None:
    """The locked v16 default weight is 0.15 per master-spec §2.4."""
    assert DEFAULT_RED_MOD_COUNT_WEIGHT == 0.15


# ---------------------------------------------------------------------------
# 4. Schema additivity — GRPOWorkerResult round-trips new fields
# ---------------------------------------------------------------------------


def test_v16_red_grpo_schema_carries_new_fields() -> None:
    """GRPOWorkerResult must round-trip the v16.2 anti-empty diagnostics."""
    from src.training.grpo_result_schema import GRPOWorkerResult

    obj = GRPOWorkerResult(
        success=True,
        red_mod_count_weight=0.15,
        red_mod_count_empty=2,
        red_mod_count_single=3,
        red_mod_count_multi=5,
    )
    d = obj.to_dict()
    assert d["red_mod_count_weight"] == 0.15
    assert d["red_mod_count_empty"] == 2
    assert d["red_mod_count_single"] == 3
    assert d["red_mod_count_multi"] == 5

    # Reverse round-trip — also verifies from_dict does NOT warn on these
    # keys (they are first-class schema fields, not unknown drift).
    obj2 = GRPOWorkerResult.from_dict(d)
    assert obj2.red_mod_count_weight == 0.15
    assert obj2.red_mod_count_empty == 2
    assert obj2.red_mod_count_single == 3
    assert obj2.red_mod_count_multi == 5
