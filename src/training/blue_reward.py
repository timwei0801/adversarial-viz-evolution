"""Blue GRPO reward — v16 4-component asymmetric + auxiliary formula.

Status: v16.1 (2026-05-16). Replaces the v15 2-component Brier+Binary reward
that produced mode collapse in dual-GRPO training (see
``memory/project_v15_full_result.md``).

----------------------------------------------------------------------------
v16 formula (master-spec §2.2) — locked weights, do NOT tune:

    R_blue =  w_cal  * (1 - Brier)                            # calibration
            + w_bin  * I[correct]                              # binary anchor
            + w_asym * class_weight * I[correct]               # asymmetric
            + w_aux  * main_issues_hit_rate                    # auxiliary

    Brier              = (pred_confidence - gt_label) ** 2
    pred_confidence    in [0, 1] — interpreted as P(misleading)
    gt_label           in {0, 1} — 1 = misleading, 0 = valid
    I[correct]         = 1 iff pred_label == gt_label
    class_weight       = class_weight_misleading (2.0) if gt is misleading
                         else class_weight_valid  (1.0)
    main_issues_hit_rate
        |pred_issues ∩ gt_types| / max(|gt_types|, 1)   if gt_types non-empty
        1.0  if gt_types is empty AND pred_issues is empty (both agree
             there is nothing to flag — a valid chart)
        0.0  if gt_types is empty AND pred_issues is non-empty
             (Blue hallucinated issues on a valid chart)

    Default weights (locked per master-spec):
        w_cal  = 0.30
        w_bin  = 0.30
        w_asym = 0.25
        w_aux  = 0.15
    Default class weights:
        class_weight_misleading = 2.0
        class_weight_valid      = 1.0

    Maximum attainable reward ≈ 1.30 (gt=misleading, perfect calibration,
    correct binary call, full main_issues match).

----------------------------------------------------------------------------
Why v16 vs v15 (master-spec §1, §2.3):

v15's 2-component formula  R = 0.6*(1 - Brier) + 0.4*I[correct]
allowed the "always predict not-misleading" policy to score 0.5 group-mean
with zero group-variance on 50/50 misleading/valid batches → GRPO advantage
collapsed to 0, policy froze.

v16 asymmetry breaks the symmetry: correctly flagging a misleading chart
earns the class_weight (2.0) multiplier on the asymmetric term, while
correctly identifying a valid chart only earns 1.0.  The constant predictor
"always not-misleading" therefore tops out at ~0.85 (only the valid samples
score), while the optimal classifier scores ~1.25 — a 0.4 gap large enough
to keep gradients alive.

----------------------------------------------------------------------------
Backward compatibility:

If a caller passes ``alpha=...`` and/or ``beta=...`` (the v15 kwargs), the
function falls back to the v15 2-component formula EXACTLY:

    R = alpha * (1 - Brier) + beta * I[correct]

This preserves byte-for-byte equivalence for the v15 Blue worker
(``lora_subprocess_worker_grpo_blue.py``) which still wires explicit
alpha/beta from yaml config.  The components dict still exposes all v16
keys (with v16-only fields set to 0 / None) so downstream logging code does
not break.  A one-shot ``DeprecationWarning`` is emitted on first legacy
call.

----------------------------------------------------------------------------
Module is pure: no I/O, no logging, no side effects.  Exhaustively tested
in ``tests/test_v16_asymmetric_reward.py`` (v16 formula) and
``tests/test_v15_phase2.py`` (legacy alpha/beta path).
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Tuple

# Log-loss calibration clipping: clamp pred_conf to [eps, 1-eps] so that
# max log-loss = log(1/eps) is finite. Choice of eps determines the shape:
#  - eps=1e-6 → max=13.8, log-loss penalty is GENTLER than Brier mid-range
#               (most of the [0,1] range maps to small normalised values)
#  - eps=0.02 → max=log(50)≈3.91, log-loss penalty roughly comparable to
#               Brier at moderate-wrong predictions, MORE TUNED at the
#               eps boundary itself (clamping). This is the design used
#               in 2025 RLCR / Rewarding Doubt for VLM critic calibration.
# We use eps=0.02 — gives a sharper boundary penalty than Brier while
# keeping the [0,1] reward range compatible with the v16 weight schema.
_LOG_LOSS_EPS: float = 0.02
_LOG_LOSS_MAX: float = math.log(1.0 / _LOG_LOSS_EPS)


def _log_loss_calibration(pred_conf: float, gt_label: float) -> float:
    """Symmetric log-loss reward, normalised to [0, 1] (1 = perfect).

    Pure log-loss = −[gt·log(p) + (1−gt)·log(1−p)] would diverge for p∈{0,1}
    contradicting gt. We clamp p to [eps, 1−eps] to bound it, then scale
    by log(1/eps) so the reward sits in [0, 1] like (1−Brier).

    Shape (eps=0.02, max=3.91):
        * pred_conf = 0.5, gt = 1.0  → log_loss=0.69, r_cal=0.82
          (Brier 0.75 — log-loss slightly GENTLER on uncertainty)
        * pred_conf = 0.1, gt = 1.0  → log_loss=2.30, r_cal=0.41
          (Brier 0.19 — log-loss GENTLER on moderate-wrong)
        * pred_conf = 0.02, gt = 1.0 → log_loss=3.91, r_cal=0.00
          (Brier 0.04 — log-loss HARSHER at boundary)
        * pred_conf = 0.95, gt = 1.0 → log_loss=0.05, r_cal=0.99
          (Brier 0.9975 — close)

    Combined effect: log-loss has a STEEPER GRADIENT near the {0, 1}
    boundary (the binary attractor) than Brier — moving away from
    pred_conf=0 toward 0.1 gives a much bigger reward gain under log-loss
    (0.00→0.41 = +0.41) than under Brier (0.04→0.19 = +0.15). This is the
    intervention against under-flagger attractor: the model has stronger
    incentive to leave pred_conf=0 once it sees the gradient.
    """
    p = max(_LOG_LOSS_EPS, min(1.0 - _LOG_LOSS_EPS, pred_conf))
    log_loss = -(gt_label * math.log(p) + (1.0 - gt_label) * math.log(1.0 - p))
    return 1.0 - log_loss / _LOG_LOSS_MAX

# v16 default hyperparameters — master-spec §2.2.  LOCKED, do NOT tune.
DEFAULT_W_CAL: float = 0.30
DEFAULT_W_BIN: float = 0.30
DEFAULT_W_ASYM: float = 0.25
DEFAULT_W_AUX: float = 0.15
DEFAULT_CLASS_WEIGHT_MISLEADING: float = 2.0
DEFAULT_CLASS_WEIGHT_VALID: float = 1.0

# v15 legacy defaults — kept for backward compat.  See "Backward compatibility"
# above.  When a caller passes ``alpha`` and/or ``beta`` we treat that as an
# explicit opt-in to the v15 2-component formula.
DEFAULT_ALPHA: float = 0.6
DEFAULT_BETA: float = 0.4

# One-shot deprecation flag (module-level) — avoid spamming warnings in
# hot training loops that call this thousands of times per epoch.
_LEGACY_WARNED: bool = False


def _parse_pred_label(prediction: Dict[str, Any]) -> float:
    """``prediction.is_misleading`` → 1.0 / 0.0, missing/falsy → 0.0."""
    return 1.0 if prediction.get("is_misleading") else 0.0


def _parse_pred_confidence(prediction: Dict[str, Any]) -> float:
    """``prediction.confidence`` → clamped float in [0, 1], default 0.5."""
    raw = prediction.get("confidence", 0.5)
    try:
        conf = float(raw) if raw is not None else 0.5
    except (TypeError, ValueError):
        conf = 0.5
    return max(0.0, min(1.0, conf))


def _parse_gt_label(ground_truth: Dict[str, Any]) -> float:
    """``ground_truth.ground_truth_label`` == "misleading" → 1.0 else 0.0."""
    return 1.0 if ground_truth.get("ground_truth_label") == "misleading" else 0.0


def _parse_pred_main_issues(prediction: Dict[str, Any]) -> List[str]:
    """``prediction.main_issues`` → list of strings; missing → []."""
    raw = prediction.get("main_issues") or []
    if not isinstance(raw, (list, tuple)):
        return []
    # Coerce each entry to str to make set() membership well-defined when
    # Blue accidentally emits ints or enums.
    return [str(x) for x in raw]


def _parse_gt_misleader_types(ground_truth: Dict[str, Any]) -> List[str]:
    """``ground_truth.ground_truth_misleader_types`` → list of strings; missing → []."""
    raw = ground_truth.get("ground_truth_misleader_types") or []
    if not isinstance(raw, (list, tuple)):
        return []
    return [str(x) for x in raw]


def _difficulty_weight(type_str: str) -> float:
    """Return detection_difficulty / 5.0 ∈ [0.2, 1.0] for a misleader type string.

    Unknown / unparseable type strings default to 0.2 (= difficulty 1, the
    floor of the 1-5 scale).  This keeps the weighted hit-rate well-defined
    when Blue or the GT label uses a string not present in the taxonomy.

    Lazy-imported to avoid a circular dependency between training and data
    layers (blue_reward is pure logic; data.misleader_types is heavier).
    """
    try:
        from src.data.misleader_types import MisleaderType, MISLEADER_TAXONOMY
        try:
            t = MisleaderType(type_str)
        except ValueError:
            return 0.2
        meta = MISLEADER_TAXONOMY.get(t)
        if meta is None:
            return 0.2
        return max(0.2, min(1.0, float(meta.detection_difficulty) / 5.0))
    except Exception:
        return 0.2


def compute_main_issues_hit_rate(
    pred_main_issues: List[str],
    gt_misleader_types: List[str],
    *,
    trap_weighting: bool = False,
) -> float:
    """Compute Blue's main_issues recall over ground-truth misleader types.

    Master-spec §2.5 logic:

        - gt non-empty:  |pred ∩ gt| / |gt|       (recall over GT)
        - gt empty, pred empty:  1.0  (both agree there's nothing to flag)
        - gt empty, pred non-empty: 0.0  (Blue hallucinated issues)

    The function is symmetric in ``pred_main_issues`` ordering — we treat it
    as a set.  Duplicate entries in either list are folded by ``set()``.

    When ``trap_weighting=True`` (v22c-B, ChartCynics-style):
        - numerator   = sum(detection_difficulty[t]/5.0  for t in pred ∩ gt)
        - denominator = sum(detection_difficulty[t]/5.0  for t in gt)
        Catching a CONTEXT_OMISSION (difficulty 5) is worth 5x catching a
        TRUNCATED_AXIS (difficulty 1).  This rewards Blue more for catching
        the hard traps that Red learns to use over time.  The empty-pred /
        empty-gt corner cases are unchanged.
    """
    pred_set = set(pred_main_issues)
    gt_set = set(gt_misleader_types)
    if not gt_set:
        return 1.0 if not pred_set else 0.0
    if not trap_weighting:
        return len(pred_set & gt_set) / len(gt_set)
    hit_set = pred_set & gt_set
    num = sum(_difficulty_weight(t) for t in hit_set)
    den = sum(_difficulty_weight(t) for t in gt_set)
    if den <= 0.0:
        return 0.0
    return num / den


def compute_blue_reward(
    prediction: Dict[str, Any],
    ground_truth: Dict[str, Any],
    *,
    w_cal: float = DEFAULT_W_CAL,
    w_bin: float = DEFAULT_W_BIN,
    w_asym: float = DEFAULT_W_ASYM,
    w_aux: float = DEFAULT_W_AUX,
    class_weight_misleading: float = DEFAULT_CLASS_WEIGHT_MISLEADING,
    class_weight_valid: float = DEFAULT_CLASS_WEIGHT_VALID,
    calibration_type: str = "brier",
    aux_trap_weighting: bool = False,
    # Legacy v15 aliases — passing either triggers backward-compat path.
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
) -> Tuple[float, Dict[str, Any]]:
    """v16 4-component Blue reward (master-spec §2.2).

    Args:
        prediction: Parsed Blue model output.  Expected keys (all optional —
            missing fields default sanely, never crash):
                * ``is_misleading`` (bool) — Blue's binary call.
                  Missing / falsy → pred_label = 0.0.
                * ``confidence`` (float) — P(misleading) in [0, 1].
                  Missing → 0.5 (max-entropy).  Out-of-range → clamped.
                * ``main_issues`` (list[str]) — misleader types Blue flags.
                  Missing → [].
            Extra keys (e.g. ``explanation``) are ignored.
        ground_truth: Ground-truth metadata.  Expected keys:
                * ``ground_truth_label`` (str) — "misleading" → gt=1.0,
                  anything else → gt=0.0.
                * ``ground_truth_misleader_types`` (list[str]) — true
                  misleader types attached to the chart.  Missing → [].
        w_cal, w_bin, w_asym, w_aux: v16 component weights.  Defaults are
            locked at master-spec values (0.30 / 0.30 / 0.25 / 0.15).
        class_weight_misleading, class_weight_valid: asymmetric multipliers
            applied to the I[correct] term.  Defaults locked at 2.0 / 1.0.
        alpha, beta: LEGACY v15 weights.  If either is non-None, this
            function returns the v15 2-component reward exactly
            (``alpha*(1-Brier) + beta*I[correct]``) and emits a one-shot
            ``DeprecationWarning``.  v16-only component fields in the
            returned dict are zeroed / None-d so downstream logging stays
            structurally identical.

    Returns:
        ``(reward_total, components)`` where ``components`` always carries:
            * ``brier``               — (pred_conf - gt_label) ** 2
            * ``r_calibration``       — 1.0 - brier
            * ``r_classification``    — 1.0 if pred_label == gt_label else 0.0
            * ``r_asymmetric``        — class_weight * r_classification
                                         (0.0 under legacy path)
            * ``r_auxiliary``         — main_issues_hit_rate
                                         (0.0 under legacy path)
            * ``main_issues_hit_rate``— same as r_auxiliary
                                         (None under legacy path)
            * ``class_weight_used``   — the class_weight actually applied
                                         (None under legacy path)
            * ``reward_total``        — final reward (same as first return)
    """
    # --- Parse inputs (robust to missing / malformed fields) ----------------
    pred_label = _parse_pred_label(prediction)
    pred_conf = _parse_pred_confidence(prediction)
    gt_label = _parse_gt_label(ground_truth)

    # --- Shared core: Brier + binary --------------------------------------
    # Brier is always computed (for logging continuity across calibration_type
    # variants); r_calibration is sourced from the active calibration formula.
    brier: float = (pred_conf - gt_label) ** 2          # in [0, 1]
    if calibration_type == "brier":
        r_calibration: float = 1.0 - brier               # in [0, 1]
    elif calibration_type == "log_loss":
        r_calibration = _log_loss_calibration(pred_conf, gt_label)
    else:
        raise ValueError(
            f"calibration_type must be 'brier' or 'log_loss', "
            f"got {calibration_type!r}"
        )
    r_classification: float = 1.0 if pred_label == gt_label else 0.0

    # --- Legacy v15 backward-compat path ----------------------------------
    if alpha is not None or beta is not None:
        global _LEGACY_WARNED
        if not _LEGACY_WARNED:
            warnings.warn(
                "compute_blue_reward(alpha=, beta=) is deprecated. "
                "Migrate to the v16 4-component formula (w_cal/w_bin/"
                "w_asym/w_aux).  See src/training/blue_reward.py docstring.",
                DeprecationWarning,
                stacklevel=2,
            )
            _LEGACY_WARNED = True
        a = DEFAULT_ALPHA if alpha is None else float(alpha)
        b = DEFAULT_BETA if beta is None else float(beta)
        reward_total = a * r_calibration + b * r_classification
        components: Dict[str, Any] = {
            "brier": brier,
            "r_calibration": r_calibration,
            "r_classification": r_classification,
            # v16-only fields zeroed so legacy callers don't suddenly see
            # extra reward they didn't ask for.
            "r_asymmetric": 0.0,
            "r_auxiliary": 0.0,
            "main_issues_hit_rate": None,
            "class_weight_used": None,
            "reward_total": reward_total,
        }
        return reward_total, components

    # --- v16 path ---------------------------------------------------------
    pred_main_issues = _parse_pred_main_issues(prediction)
    gt_types = _parse_gt_misleader_types(ground_truth)
    hit_rate = compute_main_issues_hit_rate(
        pred_main_issues,
        gt_types,
        trap_weighting=aux_trap_weighting,
    )

    # Asymmetric multiplier — gates harder on misleading samples to break
    # the "always predict not-misleading" attractor (master-spec §2.3).
    if gt_label >= 0.5:  # gt == misleading
        class_weight = float(class_weight_misleading)
    else:
        class_weight = float(class_weight_valid)

    # Bug M (v24i, 2026-05-27): the original `class_weight * r_classification`
    # multiplied zero by anything → asymmetric penalty for WRONG predictions
    # was always 0. That made class_weight_valid > 1.0 a no-op for FPs and
    # let the over-flagger attractor live on. The fix gives wrong predictions
    # an explicit NEGATIVE contribution scaled by class_weight, so the
    # constant "always predict misleading" policy scores below the perfect
    # classifier in reward landscape (gap big enough to be visible to GRPO
    # advantage even under collapsed groups).
    if r_classification >= 0.5:  # correct
        r_asymmetric = class_weight
    else:  # wrong — explicit penalty scaled by class_weight
        r_asymmetric = -0.5 * class_weight
    r_auxiliary = hit_rate

    reward_total = (
        w_cal * r_calibration
        + w_bin * r_classification
        + w_asym * r_asymmetric
        + w_aux * r_auxiliary
    )

    components = {
        "brier": brier,
        "r_calibration": r_calibration,
        "r_classification": r_classification,
        "r_asymmetric": r_asymmetric,
        "r_auxiliary": r_auxiliary,
        "main_issues_hit_rate": hit_rate,
        "class_weight_used": class_weight,
        "calibration_type": calibration_type,
        "aux_trap_weighting": aux_trap_weighting,
        "reward_total": reward_total,
    }
    return reward_total, components
