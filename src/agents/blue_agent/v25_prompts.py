"""V25 Plan B prompts and parser — 28-dimensional multi-label score schema.

The v17-v24 pipeline used a binary `is_misleading: True/False` decision
that pre-shaped Blue's output into bimodal {[0.05,0.15], [0.85,0.95]}
confidences (see `experiments/build_blue_misviz_sft_v3.py:291-293` and
`docs/research/2026-05-28-root-cause-audit.md` Focus G).

V25 replaces the binary head with a per-type continuous likelihood
output, in two stages:
1. SFT (`build_blue_misviz_sft_v4.py`) trains the new format with
   30% borderline cases at scores ∈ U(0.3, 0.6).
2. GRPO uses a multi-label reward + calibration bonus
   (`blue_reward_v25.py`, to be added).

This module is the single source of truth for the prompt definitions
so SFT, GRPO worker, and eval pipeline (vision_analyzer + reasoner)
all see the IDENTICAL prompt — preventing Bug I/J/L family
mismatches.
"""

from __future__ import annotations

import json
import re
from typing import Optional, Tuple

from src.data.misleader_types import MisleaderType

# 28 misleader type values, in stable order (used as JSON keys + score-vector ordering)
TYPES_28: list[str] = [t.value for t in MisleaderType]
assert len(TYPES_28) == 28, f"Expected 28 types, got {len(TYPES_28)}"

# One-line description per type for prompting
TYPE_DESCRIPTIONS: dict[str, str] = {
    "truncated_axis": "y-axis baseline above zero on a bar/area chart",
    "inverted_axis": "axis direction is reversed (high values at bottom)",
    "dual_axis_manipulation": "two y-axes overlay implying false correlation",
    "non_linear_scale": "log/sqrt scale without indication",
    "inconsistent_intervals": "tick spacing is non-uniform on a linear axis",
    "missing_axis_labels": "axis lacks units or value labels",
    "aspect_ratio_distortion": "chart proportions stretched to exaggerate trends",
    "3d_distortion": "3D effects distort visual comparison",
    "area_size_manipulation": "shape areas not proportional to data",
    "perspective_distortion": "perspective view makes nearer items look bigger",
    "bubble_size_scaling": "bubble size scaled by radius instead of area",
    "cherry_picking": "data range filtered to hide unfavorable values",
    "binning_manipulation": "histogram bin edges chosen to mislead",
    "aggregation_deception": "data grouped at level that hides variation",
    "outlier_hiding": "outliers removed without disclosure",
    "baseline_manipulation": "reference baseline shifted to exaggerate",
    "color_manipulation": "color palette misleads (e.g. red=good)",
    "misleading_annotation": "labels/arrows pointing to wrong takeaway",
    "chart_type_mismatch": "chart type wrong for the data (e.g. pie for time series)",
    "legend_manipulation": "legend ordering or omission distorts interpretation",
    "correlation_causation": "chart implies causation from correlation",
    "context_omission": "removed context changes meaning",
    "framing_bias": "title/framing pre-conditions interpretation",
    "comparison_distortion": "compared items not on same scale or category",
    "misrepresentation": "axis warped piecewise to fake a trend",
    "concealed_uncertainty": "error bars or uncertainty hidden",
    "missing_normalization": "raw counts shown where rates needed",
    "cumulative_misuse": "cumulative sum used where rate is more honest",
}
assert set(TYPE_DESCRIPTIONS.keys()) == set(TYPES_28), "TYPE_DESCRIPTIONS list mismatch"

# Locked schema string for the assistant target (used in SFT + prompt schema documentation)
_SCHEMA_KEYS_LINES = ",\n    ".join(f'"{t}": <float 0..1>' for t in TYPES_28)
SCHEMA_DOC: str = f"""{{
  "scores": {{
    {_SCHEMA_KEYS_LINES}
  }},
  "explanation": "<one-sentence reason for the highest-scoring technique>"
}}"""


def build_v25_system_prompt() -> str:
    """Single source-of-truth for the V25 system prompt."""
    type_lines = "\n".join(f"  - {t}: {TYPE_DESCRIPTIONS[t]}" for t in TYPES_28)
    return (
        "You are an expert chart auditor. For each chart, you evaluate how "
        "LIKELY it is that each of 28 specific misleading techniques is "
        "present.\n\n"
        "CRITICAL RULES:\n"
        "1. Output a CONTINUOUS likelihood per technique on a 0.0-1.0 scale.\n"
        "2. Use 0.0-0.2 when the technique is clearly absent.\n"
        "3. Use 0.3-0.6 when the technique is ambiguous or partially present.\n"
        "4. Use 0.7-1.0 when the technique is clearly present.\n"
        "5. DO NOT collapse all scores to 0 or 1 — use the full range.\n"
        "6. A chart may have zero, one, or multiple techniques present.\n"
        "7. Output ONLY a JSON object. No prose, no markdown fences.\n\n"
        "The 28 misleader techniques:\n"
        f"{type_lines}\n\n"
        "Output schema (exactly these keys, in this order):\n"
        f"{SCHEMA_DOC}"
    )


V25_USER_PROMPT: str = (
    "Analyze this chart for misleading techniques. Output the 28-dim score "
    "vector and a one-sentence explanation as specified."
)


def build_v25_assistant_target(
    scores: dict[str, float],
    explanation: str,
) -> str:
    """Render the assistant-side JSON target for an SFT record.

    Score keys must be a subset of ``TYPES_28``; missing keys get 0.0.
    """
    full = {t: float(scores.get(t, 0.0)) for t in TYPES_28}
    obj = {"scores": full, "explanation": explanation}
    return json.dumps(obj, separators=(",", ":"))


def parse_v25_response(text: str) -> Tuple[Optional[dict], str]:
    """Parse a V25 model response into a normalised scores dict.

    Returns ``(scores_dict_or_None, reason)``. On success, ``scores_dict``
    has all 28 keys with values clamped to [0, 1]. On failure, ``None``
    and a reason string.
    """
    if not text:
        return None, "empty response"
    parsed = None
    try:
        parsed = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                return None, "json parse failed"
        else:
            return None, "no json block found"
    if not isinstance(parsed, dict):
        return None, "top-level not dict"
    scores = parsed.get("scores")
    if not isinstance(scores, dict):
        return None, "no scores dict"
    out: dict[str, float] = {}
    for t in TYPES_28:
        v = scores.get(t, 0.0)
        if not isinstance(v, (int, float)):
            try:
                v = float(v)
            except Exception:
                v = 0.0
        out[t] = max(0.0, min(1.0, float(v)))
    return out, "ok"


def predict_binary(
    scores: dict[str, float], threshold: float = 0.5
) -> tuple[bool, float, list[str]]:
    """Compute binary is_misleading + max_confidence + detected types.

    Returns ``(is_misleading, max_score, detected_types)``.
    """
    if not scores:
        return False, 0.0, []
    max_score = max(scores.values())
    detected = [t for t, s in scores.items() if s >= threshold]
    return (max_score >= threshold), float(max_score), detected


__all__ = [
    "TYPES_28",
    "TYPE_DESCRIPTIONS",
    "SCHEMA_DOC",
    "V25_USER_PROMPT",
    "build_v25_system_prompt",
    "build_v25_assistant_target",
    "parse_v25_response",
    "predict_binary",
]
