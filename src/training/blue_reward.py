"""Brier + Binary hybrid reward for the Blue GRPO worker.

v15 Phase 2 — master spec §2.Q2 + §7.2.

Formula (locked, do NOT tune):

    R_blue = alpha * (1 - Brier_score) + beta * I[prediction_correct]

    where:
        Brier_score = (predicted_confidence - ground_truth_label) ** 2
        predicted_confidence  in [0, 1] — interpreted as P(misleading)
        ground_truth_label    in {0, 1} — 1 = misleading, 0 = valid
        I[prediction_correct] = 1 if pred_label == gt_label else 0
        alpha = 0.6  (calibration weight)
        beta  = 0.4  (classification anchor weight)
        alpha + beta = 1.0

Confidence semantics (master spec §7.2 ambiguity resolution):
    We adopt interpretation **(a)**: ``confidence == P(misleading)``.

    Rationale: the Brier formula ``(pred_conf - gt_label) ** 2`` is well-defined
    only when ``pred_conf`` and ``gt_label`` live on the same scale.  Under the
    alternative interpretation (b) — ``confidence == P(prediction)`` — a high-
    confidence wrong prediction would yield a low Brier (good calibration of a
    wrong call), which is exactly the pathology Q2 cites Brier-only for.

    The existing Blue agent reasoning prompt (``REASONING_SYSTEM_PROMPT`` in
    ``src/agents/blue_agent/reasoner.py``) writes "What is your confidence
    level (0.0-1.0)?" without specifying which probability is being asked.
    The Blue GRPO worker (``lora_subprocess_worker_grpo_blue.py``) therefore
    ships its own critique prompt that explicitly asks for P(misleading).
    See ``BLUE_CRITIQUE_PROMPT`` in that module.

This module is pure: no I/O, no logging, no side effects.  Easy to test
exhaustively against edge cases (missing fields, out-of-range values,
malformed gt labels).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

# Default hyperparameters — master spec §2.Q2 + §7.2.  Locked.
DEFAULT_ALPHA: float = 0.6
DEFAULT_BETA: float = 0.4


def compute_blue_reward(
    prediction: Dict[str, Any],
    ground_truth: Dict[str, Any],
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
) -> Tuple[float, Dict[str, float]]:
    """Compute Brier + Binary hybrid reward for a single Blue prediction.

    Args:
        prediction: Parsed Blue model output.  Expected keys:
            * ``is_misleading`` (bool, optional) — Blue's binary call.
              Missing / falsy → treated as ``False`` (pred_label = 0.0).
            * ``confidence`` (float, optional) — P(misleading) in [0, 1].
              Missing → defaults to 0.5 (maximum-entropy guess).
              Out-of-range values are clamped to [0, 1].
            Extra keys (e.g. ``main_issues``, ``explanation``) are ignored.
            Empty dict is valid input — treated as ``{is_misleading: False,
            confidence: 0.5}``.
        ground_truth: Ground-truth metadata.  Expected key:
            * ``ground_truth_label`` (str) — ``"misleading"`` → gt_label=1.0,
              anything else (``"valid"``, missing, None) → gt_label=0.0.
        alpha: Calibration weight.  Default 0.6 — locked per master spec.
        beta: Classification weight.  Default 0.4 — locked per master spec.

    Returns:
        (reward_total, components) where components is a dict with keys:
            * ``brier``           — (pred_conf - gt_label) ** 2  in [0, 1]
            * ``r_calibration``   — 1 - brier                    in [0, 1]
            * ``r_classification``— 1.0 if correct else 0.0
            * ``reward_total``    — alpha*r_cal + beta*r_class    in [0, 1]
    """
    # --- Parse prediction (robust to missing / malformed fields) ---
    pred_label: float = 1.0 if prediction.get("is_misleading") else 0.0

    # ``confidence`` may be missing, None, or a non-float-coercible value.
    # Default 0.5 = maximum-entropy guess.  Out-of-range values clamp.
    raw_conf = prediction.get("confidence", 0.5)
    try:
        pred_conf = float(raw_conf) if raw_conf is not None else 0.5
    except (TypeError, ValueError):
        pred_conf = 0.5
    # Clamp to [0, 1] — Blue may emit slightly out-of-range numbers under
    # high temperature; the formula breaks down outside this interval.
    pred_conf = max(0.0, min(1.0, pred_conf))

    # --- Parse ground truth (only "misleading" → 1, everything else → 0) ---
    gt_label: float = (
        1.0 if ground_truth.get("ground_truth_label") == "misleading" else 0.0
    )

    # --- Brier score (continuous calibration signal) ---
    brier: float = (pred_conf - gt_label) ** 2  # in [0, 1]
    r_calibration: float = 1.0 - brier          # in [0, 1]

    # --- Binary classification anchor ---
    r_classification: float = 1.0 if pred_label == gt_label else 0.0

    # --- Hybrid ---
    reward_total: float = alpha * r_calibration + beta * r_classification

    return reward_total, {
        "brier": brier,
        "r_calibration": r_calibration,
        "r_classification": r_classification,
        "reward_total": reward_total,
    }
