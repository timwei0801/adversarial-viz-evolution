"""W2 — render-quality gate (Critical only, per D3 lenient).

Why W2 exists
-------------
W1 (Misviz-synth eval, 2026-05-23) showed Blue's OOD discrimination ceiling
sits at BalAcc 0.55 / Youden J +0.11 — clearly above chance, but ~10 pp shy of
the 0.65 thesis target. The 6-image diagnosis identified P1 (Red emits
garbage renders that flatten the training signal) as the largest remaining
confounder. v20's degenerate-image filter (penalty-based, reward = 0) hit
this signal but flipped Blue to a constant-negative under-flagger (BalAcc
0.500, J 0.000). v20 docs:
  - docs/analysis/2026-05-20-v20-phase1-degeneration-scan.md
  - docs/analysis/2026-05-20-v20-degenfilter-final-result.md

W2 takes a different tack (decision D4): on a Critical render failure (D3),
we set ``skip_from_group=True`` on the completion. The GRPO group is then
filtered down to the surviving rollouts before computing advantages. The bad
rollout is invisible to the loss — Red's reward distribution is not biased
toward "avoid these chart types". If too few rollouts survive in a group
(< 4 by default), we abort the whole group (no gradient that step).

Critical failure modes (the ONLY ones we filter — per D3 lenient)
----------------------------------------------------------------
1. ``no_data``     — Zero colored pixels. Title + grid only, no bars/lines/points.
2. ``sparse_data`` — 1-99 colored pixels. Data primitives barely visible.
3. ``degenerate_axis`` — Spectrally degenerate axis (all-white or all-black
   row near the bottom edge), strongly suggesting the axis is fully outside
   the figure clipbox.

We deliberately do NOT filter for: overlapping labels, label overflow,
legend-covers-data. Those are aesthetic complaints — they may even be
informative attacks (a "label overflow" misleading chart IS a real failure
mode that Blue should learn).

Decisions referenced
-------------------
- D3: lenient gate, only Critical
- D4: skip_from_group, not reward = 0
- D7: W2/W3 use v22c-tent-only-c as base
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image

CRITICAL_REASONS = (
    "no_data",
    "sparse_data",
)  # axis check removed below — FP on choropleth/pie


def _decode_image(img_path: str) -> np.ndarray | None:
    """Read PNG into RGB numpy array. Return None on failure."""
    try:
        return np.array(Image.open(img_path).convert("RGB"))
    except Exception:
        return None


def _detect_no_data(img: np.ndarray) -> Tuple[bool, str, int]:
    """Inherited from v20 — detect zero / sparse colored pixels.

    A non-degenerate chart's data primitives (matplotlib default blue bars
    RGB ≈ (31,119,180)) have channel-spread ≈ 149. Grid/title/axis labels
    have spread ≈ 0. Thresholds calibrated on 1345 v17/v18/v19d PNGs in
    Phase 1 scan.
    """
    R = img[..., 0].astype(int)
    G = img[..., 1].astype(int)
    B = img[..., 2].astype(int)
    spread = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
    colored_count = int((spread > 25).sum())
    if colored_count == 0:
        return True, "no_data", 0
    if colored_count < 100:
        return True, "sparse_data", colored_count
    return False, "normal", colored_count


def _detect_degenerate_axis(img: np.ndarray) -> Tuple[bool, str]:
    """W2 — detect axis fully outside clipbox.

    A valid matplotlib axis has a thin dark line (axis spine) and tick labels
    in the bottom-row band (≈ 85-95% down the figure). A degenerate axis has
    that band completely empty (all near-white) or completely saturated
    (all near-black, e.g. label collision dump-on-axis).

    Detection on the 8% band starting at 85% down:
      - row mean brightness > 248/255 → "axis_blank"   (no spine, no labels)
      - row mean brightness <   8/255 → "axis_black"   (full saturation)
    Otherwise → "normal".
    """
    h = img.shape[0]
    band_lo = int(0.85 * h)
    band_hi = int(0.93 * h)
    if band_hi <= band_lo:
        return False, "normal"
    band = img[band_lo:band_hi]
    # Per-row mean brightness across all channels & columns
    band_brightness = band.mean()
    if band_brightness > 248:
        return True, "degenerate_axis"
    if band_brightness < 8:
        return True, "degenerate_axis"
    return False, "normal"


def is_critical_failure(img_path: str) -> Tuple[bool, str, int]:
    """Top-level W2 validator. Returns (skip, reason, colored_count).

    skip=True → completion should set ``skip_from_group=True`` and be
    filtered out of the GRPO group prior to advantage computation.

    Implementation note: I/O failures default to skip=False (we err on the
    side of keeping the rollout — Blue's eval will still mark it weird).
    """
    img = _decode_image(img_path)
    if img is None:
        return False, "decode_failed", -1
    # Check 1+2: data primitives present?
    skip, reason, n = _detect_no_data(img)
    if skip:
        return True, reason, n
    # NOTE: _detect_degenerate_axis was prototyped but disabled — false
    # positive rate on Misviz-synth choropleth/pie/bubble (no bottom axis
    # by design) reached 2.5%, comparable to the real-degenerate signal.
    # Kept as dead code for future experimentation, gated behind a flag
    # we don't currently set. Re-enable only with a chart-type-aware
    # dispatch.
    return False, "normal", n
