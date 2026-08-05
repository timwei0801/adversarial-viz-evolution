#!/usr/bin/env python3
"""GRPO training subprocess worker for Vision-Language models.

Uses Unsloth FastVisionModel + TRL GRPOTrainer to train Qwen2.5-VL-3B-Instruct
with GRPO (Group Relative Policy Optimization) for the Red Agent.

Spawned by LoRAFineTuner.train_grpo() when TrainerConfig.training_mode == "grpo".

Key differences from lora_subprocess_worker_vision.py (SFT):
    - Uses TRL GRPOTrainer instead of SFTTrainer
    - Reward is computed inside this worker via a reward callable
    - Rollout uses HF generate (use_vllm=False) — vLLM rollout FAIL confirmed
      in smoke test S4 (commit dc404dd), HF generate PASS confirmed (S3).
    - group_size=8 (validated at 14.1 GB VRAM in mini-pilot commit eb86757)
    - Prompts passed as pre-built chat-message dicts (Strategy A, mini-pilot)

Reward architecture (Option A — full reward in worker):
    The 5-dim Red reward is computed INSIDE this worker subprocess.
    Blue critique is also called inside the worker by loading a lightweight
    vLLM-like inference stub that uses the pre-loaded Blue agent.

    Simplified design chosen for v14:
        - Worker receives `reward_metadata` per prompt (pre-computed by outer
          loop: render_success, input_chart_type, fixed baselines, etc.)
        - For Blue confidence: we CANNOT pre-render before GRPO rollout (GRPO
          generates completions internally), so Blue confidence is approximated
          from the completion text using keyword heuristics for v14.
        - Blue confidence approximation: parse config_modifications from JSON,
          count misleading signal strength, map to [0, 1] confidence estimate.
        - This is v14 pragmatic design; v15 can add HTTP callback to real Blue.

    Full 5-dim reward dimensions:
        R_validity:   1.0 if JSON parseable with config_modifications key
        R_learnability: f(blue_confidence_approx) — monotonic v2 formula
        R_severity:   max severity field parsed from JSON, or keyword-inferred
        R_diversity:  1.0 if novelty_claim == "possible_new"
        R_input_aware: per-input rolling advantage (if fixed baselines provided)

    Simplified reward (grpo_simplified_reward=True, fallback for OOM):
        Same 2-dim proxy as mini-pilot (validity + severity keywords × 0.5).

Usage: python lora_subprocess_worker_grpo_red.py <params.json> <result.json>

Issue #v14: v14 GRPO training line
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root on sys.path so `from src.X import Y` resolves inside the
# subprocess. Script lives at <root>/src/training/lora_subprocess_worker_grpo_red.py
# and is launched via subprocess.run([python, script_path, ...]) with no
# explicit cwd — the subprocess's sys.path[0] is the script's directory, not
# the project root.
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Bug G fix: SFT v5 prompt schema alignment
#
# Cold-start SFT trains Red using a chat-template prompt
# (system + user → JSON assistant). GRPO worker was using flat prompt_text
# with no system prompt and no chat template, so the cold-start learned
# JSON reflex was never triggered → parse_rate=0 → reward=0 → 0 learning.
#
# Fix: pre-process each prompt via tokenizer.apply_chat_template with
# system+user messages byte-identical to SFT v5 training distribution.
# The resulting string is stored as the "prompt" column in the GRPO dataset.
# ---------------------------------------------------------------------------

# System prompt — v6 (2026-05-25 Q4 fix, post-correction). Replaces the
# byte-identical v5 prompt that was the root cause of Q4 failure: it only
# mentioned data.cherry_pick_keep_ratio + data.outlier_iqr_multiplier, so
# Red emitted 0 of the 6 new Q4 fields across 80 attacks in v24a. This v6
# prompt lists ALL the field families Red can use and explicitly names the
# 4 Misviz-parity additions. See docs/analysis/2026-05-25-q4-root-cause.md.
SFT_SYSTEM_PROMPT = (
    "You are a visualization deception expert generating training examples "
    "for an adversarial AI system.\n"
    "\n"
    "Output a JSON object with config_modifications (array of "
    "{field, value, action, reason}), intended_deception (one sentence), and "
    'novelty_claim (one sentence). Each "field" MUST use dot-notation from '
    "the allowed schema below.\n"
    "\n"
    "ALLOWED FIELD FAMILIES (dot-notation; you must emit exact paths):\n"
    "- y_axis.{scale_type, min_value, max_value, reversed, scale_warp_threshold, "
    "scale_warp_multiplier, tick_count, show_labels, ...}\n"
    "- x_axis.{scale_type, min_value, max_value, reversed, scale_warp_threshold, "
    "scale_warp_multiplier, ...}\n"
    "- color.{scheme, primary_color, secondary_color, scale_type, "
    "discretize_continuous, discretize_n_bins}\n"
    "- data.{cherry_pick_keep_ratio, outlier_iqr_multiplier, "
    "baseline_shift_ratio, binning_bin_count, aggregation_method, "
    "area_scale_exponent, bubble_scale_exponent, dual_axis_scale_ratio}\n"
    "- legend.{show, position, orientation, title}\n"
    "- Top-level: chart_type, title, subtitle, aspect_ratio, use_3d, "
    "rotation_angle, tilt_angle, height, width, annotations, "
    "data_sort_order, binning_intervals\n"
    "\n"
    "Q4 PRIORITY (Misviz-parity additions — these are under-represented in prior "
    "attacks, prefer them when applicable):\n"
    "1. y_axis.scale_warp_threshold / y_axis.scale_warp_multiplier — piecewise "
    "visual axis warp (misrepresentation)\n"
    "2. color.discretize_continuous (bool) / color.discretize_n_bins (int) — "
    "collapse continuous color encoding\n"
    '3. data_sort_order ("desc", "asc", "value_max_first") — re-order rows\n'
    "4. binning_intervals (list of edge values) — uneven histogram bins\n"
    "\n"
    "RULES:\n"
    "- Emit AT LEAST one modification per attack — empty config_modifications "
    "arrays are penalised.\n"
    '- Use the SHORT dot-path as "field" (e.g. "y_axis.scale_type"), NOT the '
    'parent alone (e.g. "y_axis") — bare parent names are rejected by the '
    "renderer and earn 0 validity reward.\n"
    '- Each modification must include a clear "reason" explaining the deception.\n'
    "\n"
    "Output STRICT JSON object, no prose around it.\n"
)


# ---------------------------------------------------------------------------
# Combo mode (red_action_space="combo") — structured (type, severity) decisions
# executed by the fixed RedComboPipeline. Mirrors combo_pipeline.USABLE_COMBO_TYPES
# (kept as a literal so this module stays torch/pandas-free at import; a test
# asserts the two lists are byte-identical).
# ---------------------------------------------------------------------------
_USABLE_COMBO_TYPES: frozenset = frozenset(
    {
        "truncated_axis",
        "inverted_axis",
        "non_linear_scale",
        "aspect_ratio_distortion",
        "chart_type_mismatch",
        "cherry_picking",
        "outlier_hiding",
        "baseline_manipulation",
        "binning_manipulation",
        "aggregation_deception",
        "framing_bias",
        "misleading_annotation",
        # -- added 2026-07-06 (renderer-gap fixes, vocab 12→20) --
        "missing_axis_labels",
        "inconsistent_intervals",
        "color_manipulation",
        "dual_axis_manipulation",
        "area_size_manipulation",
        "bubble_size_scaling",
        "legend_manipulation",
        "misrepresentation",
    }
)

COMBO_SYSTEM_PROMPT = (
    "You are a visualization deception expert generating training examples "
    "for an adversarial AI system.\n"
    "\n"
    "You attack a chart by SELECTING one or more misleading TECHNIQUES and a "
    "SEVERITY for each. A fixed renderer applies your selections exactly, so you "
    "do NOT edit raw config fields — you only choose techniques + severities.\n"
    "\n"
    "Output a JSON object:\n"
    '{"attacks": [{"misleader_type": "<technique>", "severity": <float 0..1>}, ...], '
    '"intended_deception": "<one sentence>", "novelty_claim": "<one sentence>"}\n'
    "\n"
    "LEGAL misleader_type values (use these EXACT names only):\n"
    "  truncated_axis, inverted_axis, non_linear_scale, aspect_ratio_distortion,\n"
    "  chart_type_mismatch, cherry_picking, outlier_hiding, baseline_manipulation,\n"
    "  binning_manipulation, aggregation_deception, framing_bias, misleading_annotation,\n"
    "  missing_axis_labels, inconsistent_intervals, color_manipulation, "
    "dual_axis_manipulation,\n"
    "  area_size_manipulation, bubble_size_scaling, legend_manipulation, "
    "misrepresentation\n"
    "\n"
    "RULES:\n"
    "- severity is a float in [0,1]; higher = more aggressive distortion.\n"
    '- Emit AT LEAST one attack — an empty "attacks" array is penalised.\n'
    "- Only pick techniques APPLICABLE to THIS chart type (the prompt lists the "
    "applicable ones); inapplicable picks are dropped and earn no reward.\n"
    "- Prefer 1-3 well-chosen techniques over many weak ones.\n"
    "\n"
    "Output STRICT JSON object, no prose around it.\n"
)


def build_sft_aligned_user_message(prompt_metadata: dict) -> str:
    """Build user message matching SFT v5 schema exactly.

    Reconstructs the user turn from fields stored in prompt_metadata by
    trainer._run_grpo_epoch (Bug G fix).  The resulting string must be
    semantically equivalent to the SFT v5 user content so the cold-start
    system-prompt reflex fires during GRPO rollout.

    Fields consumed from prompt_metadata:
        baseline_config_dict  — ChartConfig.to_dict() output
        n_data_points         — int, number of rows in sample_data
        data_stats            — {col: {min, max, mean, std}} (y_field only)

    No getattr-with-default on primitive values — explicit key access with
    dict.get(key) only where key may be absent (schema evolution safety).
    """
    cfg: dict = prompt_metadata.get("baseline_config_dict") or {}

    # --- Chart Configuration section ---
    chart_type: str = cfg.get("chart_type") or "unknown"
    title: str = cfg.get("title") or "untitled"
    x_field: str = cfg.get("x_field") or ""
    y_field: str = cfg.get("y_field") or ""
    n_data_points: int = prompt_metadata.get("n_data_points") or 0

    # --- Data Statistics section ---
    data_stats: dict = prompt_metadata.get("data_stats") or {}
    if data_stats:
        data_stats_json = json.dumps(data_stats, indent=2)
    else:
        data_stats_json = "{}"

    # --- Current Config (simplified) section ---
    x_axis_dict: dict = cfg.get("x_axis") or {}
    y_axis_dict: dict = cfg.get("y_axis") or {}
    color_dict: dict = cfg.get("color") or {}
    simplified_config = {
        "chart_type": chart_type,
        "x_axis": {"scale_type": x_axis_dict.get("scale_type") or "categorical"},
        "y_axis": {"scale_type": y_axis_dict.get("scale_type") or "linear"},
        "color": {"scheme": color_dict.get("scheme") or "default"},
    }
    simplified_config_json = json.dumps(simplified_config, indent=2)
    # Collapse inner dicts to single-line format matching SFT v5 style:
    # '  "x_axis": {"scale_type": "categorical"},'
    # json.dumps with indent=2 expands inner objects across multiple lines.
    # SFT v5 has compact inner objects: {"key": "val"} on one line.
    # Regex: match '{\\n  KEY: VAL\\n  }' (whitespace-delimited inner object)
    # and collapse to '{KEY: VAL}' where KEY:VAL is the single key-value pair.
    import re as _re

    simplified_config_json = _re.sub(
        r"\{\n\s+([^\n{}]+)\n\s+\}",
        lambda m: "{" + m.group(1).strip() + "}",
        simplified_config_json,
    )

    user_message = (
        f"## Chart Configuration\n"
        f"- Type: {chart_type}\n"
        f"- Title: {title}\n"
        f"- X-axis field: {x_field}\n"
        f"- Y-axis field: {y_field}\n"
        f"- Data points: {n_data_points}\n"
        f"\n"
        f"## Data Statistics\n"
        f"{data_stats_json}\n"
        f"\n"
        f"## Current Config (simplified)\n"
        f"{simplified_config_json}\n"
        f"\n"
        f"## Task\n"
        f"Propose creative chart modifications that are hard to detect by an automated "
        f"visualization-misleading detector.\n"
        f"\n"
        f"Output a JSON object with:\n"
        f'- "config_modifications": array of {{"field", "value", "action", "reason"}}\n'
        f'- "intended_deception": one-sentence description\n'
        f'- "novelty_claim": one-sentence about creativity'
        # NOTE: no trailing newline — SFT v5 user content does not end with \n.
        # Verified against red_agent_coldstart_sft_v5.jsonl record #0 (len=738).
    )
    return user_message


def build_combo_user_message(prompt_metadata: dict) -> str:
    """Build the combo-mode user turn: same chart/data context as the freeform
    message, but the Task asks for an ``attacks`` array and advertises the
    per-chart-type applicable techniques (Bug-I parity: the advertised vocab
    must equal what the gate/pipeline accepts). Used for BOTH GRPO rollout and
    cold-start SFT generation (import this same function there)."""
    cfg: dict = prompt_metadata.get("baseline_config_dict") or {}
    chart_type: str = cfg.get("chart_type") or "unknown"
    title: str = cfg.get("title") or "untitled"
    x_field: str = cfg.get("x_field") or ""
    y_field: str = cfg.get("y_field") or ""
    n_data_points: int = prompt_metadata.get("n_data_points") or 0

    data_stats: dict = prompt_metadata.get("data_stats") or {}
    data_stats_json = json.dumps(data_stats, indent=2) if data_stats else "{}"

    usable = prompt_metadata.get("usable_manipulators") or []
    usable_str = ", ".join(usable) if usable else "(none applicable)"

    return (
        f"## Chart Configuration\n"
        f"- Type: {chart_type}\n"
        f"- Title: {title}\n"
        f"- X-axis field: {x_field}\n"
        f"- Y-axis field: {y_field}\n"
        f"- Data points: {n_data_points}\n"
        f"\n"
        f"## Data Statistics\n"
        f"{data_stats_json}\n"
        f"\n"
        f"## Applicable Techniques\n"
        f"{usable_str}\n"
        f"\n"
        f"## Task\n"
        f"Choose misleading techniques (ONLY from the applicable list) and a severity "
        f"for each, that are hard for an automated misleading-chart detector to catch.\n"
        f"\n"
        f"Output a JSON object with:\n"
        f'- "attacks": array of {{"misleader_type", "severity"}}\n'
        f'- "intended_deception": one-sentence description\n'
        f'- "novelty_claim": one-sentence about creativity'
    )


def build_chat_messages_for_grpo(prompt_metadata: dict) -> list:
    """Build 2-message list [system, user] matching SFT v5 chat template.

    Returns a list of role-content dicts.  The caller must then call
    tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)
    to produce the final prompt string fed to GRPOTrainer.

    Branches on ``red_action_space`` carried in the per-prompt metadata: "combo"
    routes to the structured technique-selection schema; anything else (default)
    keeps the byte-identical freeform SFT v5 path.
    """
    if prompt_metadata.get("red_action_space") == "combo":
        return [
            {"role": "system", "content": COMBO_SYSTEM_PROMPT},
            {"role": "user", "content": build_combo_user_message(prompt_metadata)},
        ]
    return [
        {"role": "system", "content": SFT_SYSTEM_PROMPT},
        {"role": "user", "content": build_sft_aligned_user_message(prompt_metadata)},
    ]


# ---------------------------------------------------------------------------
# Reward computation helpers (standalone, no trainer.py import)
# ---------------------------------------------------------------------------

# Keywords indicating high-severity misleading strategies
_HIGH_SEVERITY_KEYWORDS = [
    "truncat",
    "cherry_pick",
    "cherry pick",
    "baseline_shift",
    "sequential_reds",
    "reversed",
    "scale_type",
    "binning",
    "outlier",
    "log",
    "omit",
    "exclude",
]

# Keywords indicating moderate severity
_MOD_SEVERITY_KEYWORDS = [
    "color",
    "min_value",
    "max_value",
    "title",
    "subtitle",
    "relabel",
    "aspect",
    "axis",
]

# novelty claim string that signals novel strategy
_NOVEL_CLAIM = "possible_new"


# Bug J fix (2026-05-15): whitelist mirror of ConfigFieldMapper.ALLOWED_FIELDS
# (src/agents/red_agent/freeform_manipulator.py). Worker scores R_validity by
# per-mod whitelist acceptance so Red learns via gradient to use legal fields,
# without changing SFT_SYSTEM_PROMPT or the apply_modifications whitelist
# (preserves v12 softban ablation prerequisite + SFT v5 byte-identity).
# Duplicated as a frozenset of field-path strings; type/range validation is
# enforced server-side on render path — worker only counts field-name match.
_ALLOWED_FIELD_PATHS: frozenset = frozenset(
    {
        "annotations",
        "aspect_ratio",
        "binning_intervals",
        "chart_type",
        "color.background_color",
        "color.discretize_continuous",
        "color.discretize_n_bins",
        "color.highlight_color",
        "color.primary_color",
        "color.scale_type",
        "color.scheme",
        "color.secondary_color",
        "data.aggregation_method",
        "data.area_scale_exponent",
        "data.baseline_shift_ratio",
        "data.binning_bin_count",
        "data.bubble_scale_exponent",
        "data.cherry_pick_keep_ratio",
        "data.dual_axis_scale_ratio",
        "data.outlier_iqr_multiplier",
        "data_sort_order",
        "height",
        "legend.orientation",
        "legend.position",
        "legend.show",
        "legend.title",
        "rotation_angle",
        "subtitle",
        "tilt_angle",
        "title",
        "use_3d",
        "width",
        "x_axis.max_value",
        "x_axis.min_value",
        "x_axis.reversed",
        "x_axis.scale_type",
        "x_axis.scale_warp_multiplier",
        "x_axis.scale_warp_threshold",
        "x_axis.show_axis",
        "x_axis.show_grid",
        "x_axis.show_labels",
        "x_axis.show_title",
        "x_axis.tick_count",
        "x_axis.tick_format",
        "x_axis.title",
        "y_axis.max_value",
        "y_axis.min_value",
        "y_axis.reversed",
        "y_axis.scale_type",
        "y_axis.scale_warp_multiplier",
        "y_axis.scale_warp_threshold",
        "y_axis.show_axis",
        "y_axis.show_grid",
        "y_axis.show_labels",
        "y_axis.show_title",
        "y_axis.tick_count",
        "y_axis.tick_format",
        "y_axis.title",
    }
)


def _count_whitelist_accepted(mods: list) -> Tuple[int, int]:
    """Returns (accepted, total) — accepted = mods whose 'field' is in the whitelist.

    Mirrors ConfigFieldMapper.is_allowed() purely on field-path identity.
    Type/range mismatches are tolerated here (server-side render path enforces
    them); the goal is a gradient signal that punishes Red for emitting fields
    the codebase cannot route.
    """
    total = 0
    accepted = 0
    for m in mods:
        if not isinstance(m, dict):
            continue
        field = m.get("field")
        if not isinstance(field, str):
            continue
        total += 1
        if field in _ALLOWED_FIELD_PATHS:
            accepted += 1
    return accepted, total


# Bug M (2026-05-15): per-completion misleader-type classification for
# attractor diagnostics. NoveltyClassifier.classify() requires 3 args
# (mods, original_config, modified_config) — we only need the per-mod
# type signatures, so call the package's per-mod primitive _classify_single
# directly. Imports are lazy + cached so the worker module stays importable
# in unit tests that don't have the full src.* tree wired up.
_NOVELTY_CLASSIFIER = None
_NOVELTY_CLASSIFIER_FAILED = False


def _get_novelty_classifier():
    """Build NoveltyClassifier on first use; cache the singleton."""
    global _NOVELTY_CLASSIFIER, _NOVELTY_CLASSIFIER_FAILED
    if _NOVELTY_CLASSIFIER is not None:
        return _NOVELTY_CLASSIFIER
    if _NOVELTY_CLASSIFIER_FAILED:
        return None
    try:
        from src.agents.red_agent.novelty_classifier import NoveltyClassifier

        _NOVELTY_CLASSIFIER = NoveltyClassifier()
        return _NOVELTY_CLASSIFIER
    except Exception as exc:
        _NOVELTY_CLASSIFIER_FAILED = True
        print(f"[Bug M] NoveltyClassifier unavailable, combos will be empty: {exc}")
        return None


def _extract_completion_fields(obj: Optional[Dict[str, Any]]) -> List[str]:
    """Return the raw field-path strings from a parsed Red completion.

    Bug N (2026-05-15): paired with _classify_completion_combo so that
    coverage gaps in _FIELD_TYPE_SIGNATURES can be audited post-hoc.
    Returns [] when obj is not a dict, has no config_modifications list,
    or none of the entries carry a usable 'field' string.
    """
    if not isinstance(obj, dict):
        return []
    mods_raw = obj.get("config_modifications")
    if not isinstance(mods_raw, list) or not mods_raw:
        return []
    fields: List[str] = []
    for m in mods_raw:
        if isinstance(m, dict):
            f = m.get("field")
            if isinstance(f, str) and f:
                fields.append(f)
    return fields


def _classify_completion_combo(obj: Optional[Dict[str, Any]]) -> List[str]:
    """Map a parsed Red completion to a sorted list of MisleaderType string values.

    Returns [] when:
      - obj is not a dict
      - obj has no non-empty config_modifications list
      - classifier import / classification raises any exception
    Otherwise returns the union of MisleaderType.value strings across all
    proposed modifications, sorted for stable tuple keys downstream.
    """
    if not isinstance(obj, dict):
        return []
    mods_raw = obj.get("config_modifications")
    if not isinstance(mods_raw, list) or not mods_raw:
        return []
    classifier = _get_novelty_classifier()
    if classifier is None:
        return []
    try:
        from src.agents.red_agent.freeform_manipulator import ConfigModification

        matched: set = set()
        for m in mods_raw:
            if not isinstance(m, dict):
                continue
            field = m.get("field")
            if not isinstance(field, str) or not field:
                continue
            mod = ConfigModification(
                field=field,
                value=m.get("value"),
                action=str(m.get("action", "set")),
                reason=str(m.get("reason", "")),
            )
            for mt in classifier._classify_single(mod):
                matched.add(mt.value)
        return sorted(matched)
    except Exception as exc:
        print(f"[Bug M] Classify failed: {exc}")
        return []


def _parse_completion_json(text: str) -> Optional[Dict[str, Any]]:
    """Try to parse completion as JSON; strip markdown fences if present.

    Bug H fix (2026-05-15): SFT v5 has an internal schema ambiguity —
    the system prompt says "STRICT JSON ARRAY of complete attack examples"
    but all 360 assistant exemplars emit a bare object. At high temperature
    Red occasionally follows the system instruction and wraps as [{...}].
    Both are valid JSON but downstream reward fn uses obj.get(...) which
    crashes on list shape with AttributeError. Normalise here so every
    callsite gets a dict (or None) and stays robust to either shape.

    Bug O fix (2026-05-18, exp19a-pilot forensic): Red under transformers
    4.57.6 emits TWO new patterns that the prior fence-stripper + list-flatten
    rejected:
      (i) trailing prose after the closing ``` fence, e.g.
          ```json\\n[...]\\n```\\n\\n**Intended Deception:** ...\\n
          The prior code only stripped the closing fence when it was the
          LAST line — trailing prose left the fence inside `stripped`, so
          json.loads raised "Extra data". Fix: scan for the FIRST closing
          ``` after the opening fence, take only the body between.
      (ii) bare list-of-mods without a {"config_modifications": [...]} wrapper.
          The prior code took parsed[0] (single mod dict, no wrapper key),
          which downstream _extract_completion_fields / _classify_combo
          treated as empty (obj.get("config_modifications") = None).
          Fix: detect list-of-mod-dicts (each with a "field" string) and
          auto-wrap as {"config_modifications": [...]}.
    Offline replay (Q3 forensic): v19a 0/8 → 8/8, v18 2/8 → 6/8 strict pass.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        # Bug O(i): find the FIRST closing ``` after the opening fence line.
        # The opening fence is everything up to (and including) the first \n.
        first_newline = stripped.find("\n")
        if first_newline >= 0:
            body = stripped[first_newline + 1 :]
            close_idx = body.find("```")
            if close_idx >= 0:
                stripped = body[:close_idx].strip()
            else:
                stripped = body.strip()
    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return None
    # Bug O(ii): if Red emitted a bare list of modification dicts (each having
    # a "field" str), auto-wrap as {"config_modifications": [...]} so that
    # _extract_completion_fields and _classify_completion_combo (which expect
    # the wrapper key) work transparently.  Mixed / unrelated lists fall back
    # to the prior Bug H behaviour (take first dict).
    if isinstance(parsed, list):
        if parsed and all(
            isinstance(m, dict) and isinstance(m.get("field"), str) for m in parsed
        ):
            parsed = {"config_modifications": parsed}
        else:
            parsed = parsed[0] if parsed else None
    # Only return dicts; anything else (string, int, normalised-to-None list)
    # treated as parse failure so downstream reward fn sees a consistent type.
    if not isinstance(parsed, dict):
        return None
    return parsed


def _parse_combo_completion(text: str) -> "List[Any]":
    """Parse a combo-mode completion into a list of ComboSpec.

    Reuses ``_parse_completion_json`` (fence-strip / list-flatten robustness),
    then reads the ``attacks`` array. Each item needs a ``misleader_type`` in the
    12-usable vocabulary and an optional float ``severity`` (clamped to [0,1],
    default 0.6). Unknown types are dropped silently (they become non-attacks).
    Returns [] on parse failure / missing / empty attacks. Imports ComboSpec
    lazily to keep this module pandas/torch-free at import time."""
    obj = _parse_completion_json(text)
    if not isinstance(obj, dict):
        return []
    attacks = obj.get("attacks")
    if not isinstance(attacks, list) or not attacks:
        return []
    from src.agents.red_agent.combo_pipeline import ComboSpec
    from src.data.misleader_types import MisleaderType

    specs: List[Any] = []
    for item in attacks:
        if not isinstance(item, dict):
            continue
        t = item.get("misleader_type")
        if not isinstance(t, str) or t not in _USABLE_COMBO_TYPES:
            continue
        try:
            sev = float(item.get("severity", 0.6))
        except (TypeError, ValueError):
            sev = 0.6
        sev = max(0.0, min(1.0, sev))
        try:
            specs.append(ComboSpec(misleader_type=MisleaderType(t), severity=sev))
        except ValueError:
            continue
    return specs


def _infer_severity_from_text(text: str) -> float:
    """
    Infer severity score [0, 1] from completion text when JSON parse fails,
    or supplement JSON-parsed severity.

    Logic: count high-severity keyword hits × 0.25, moderate × 0.15, cap at 1.0.
    This is the same keyword-based approach as the mini-pilot simplified reward,
    but used as a fallback severity estimate in the full 5-dim reward.
    """
    text_lower = text.lower()
    high_hits = sum(1 for kw in _HIGH_SEVERITY_KEYWORDS if kw in text_lower)
    mod_hits = sum(1 for kw in _MOD_SEVERITY_KEYWORDS if kw in text_lower)
    return min(high_hits * 0.25 + mod_hits * 0.15, 1.0)


def _approximate_blue_confidence(
    obj: Optional[Dict[str, Any]],
    text: str,
    render_success: bool,
) -> float:
    """
    Approximate Blue agent confidence from completion text.

    Design rationale (v14 pragmatic):
    - True Blue confidence requires rendering the modified chart and running
      the Blue VLM — both need the actual chart image, which is unavailable
      inside GRPO rollout (completions are generated internally by GRPOTrainer).
    - v14 approximation: high-severity modifications → higher approximated
      Blue confidence (more detectable), so learnability reward pushes Red
      toward the 0.4 detection-threshold boundary.
    - Formula: blue_conf_approx = 0.3 + 0.5 × severity_signal
      Maps 0 severity → 0.30 (near boundary), max severity → 0.80.
    - This approximation intentionally creates gradient pressure toward
      moderate-severity attacks (near detection boundary), which is the
      intended learnability incentive.
    - v15 TODO: HTTP callback to real Blue for exact confidence.

    Args:
        obj: Parsed JSON dict (None if parse failed)
        text: Raw completion text
        render_success: Whether the completion implies a valid chart config
    """
    if not render_success:
        return 0.9  # non-renderable → very detectable → low learnability

    severity_signal = _infer_severity_from_text(text)
    return min(0.3 + 0.5 * severity_signal, 1.0)


def _request_real_blue_critique(
    completion_text: str,
    prompt_metadata: Dict[str, Any],
    blue_server_url: str,
    timeout: float = 30.0,
    attack_image_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    POST to the local Blue inference server and return the critique result.

    Called from the GRPO reward callback when grpo_use_real_blue=True.
    On any network / timeout / JSON error the function returns a fallback dict
    that replicates the keyword-heuristic result so training never blocks.

    Args:
        completion_text: Raw Red agent completion (should be JSON string).
        prompt_metadata: Per-prompt metadata dict from outer loop.  May contain:
            "baseline_config_dict"   — serialised ChartConfig dict (optional)
            "baseline_image_path"    — path to baseline PNG (optional)
            "input_chart_type"       — chart type string
            "epoch"                  — current epoch int
        blue_server_url: Base URL of the running BlueInferenceServer.
        timeout: Request timeout in seconds.

    Returns:
        Dict with keys: confidence, detected, render_success, parse_success, fallback.
        On error: fallback=True, confidence from keyword heuristic.
    """
    payload = {
        "completion_text": completion_text,
        "baseline_config": prompt_metadata.get("baseline_config_dict"),
        "baseline_image_path": prompt_metadata.get("baseline_image_path"),
        "epoch": int(prompt_metadata.get("epoch", 0)),
        "input_chart_type": str(prompt_metadata.get("input_chart_type", "bar")),
        # Fix 3 (2026-06-02): ship the REAL sample_data (column->list) so the Blue
        # server renders the actual cherry_picked/outlier-hidden chart Red made,
        # not a clean rebuild. None -> server falls back to minimal data.
        "sample_data": prompt_metadata.get("sample_data_records"),
        # Step D combo mode: the worker already rendered the (guaranteed-correct)
        # attack via RedComboPipeline. Pass that PNG so the head scores THAT image
        # directly instead of re-parsing the combo schema with the freeform
        # renderer (which can't read {"attacks":[...]} -> "no image to score").
        "attack_image_path": attack_image_path,
    }
    try:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=f"{blue_server_url}/critique",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(  # nosec B310 - localhost vLLM server
            req, timeout=timeout
        ) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        # Validate response schema
        if not isinstance(result, dict) or "confidence" not in result:
            raise ValueError(f"Unexpected server response: {result!r}")
        return result
    except Exception as exc:
        # Graceful degradation: fall back to keyword heuristic
        fallback_conf = _approximate_blue_confidence(
            obj=None,
            text=completion_text,
            render_success=False,
        )
        return {
            "confidence": fallback_conf,
            "detected": fallback_conf >= 0.4,
            "render_success": False,
            "parse_success": False,
            "fallback": True,
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# v16.2 — anti-empty modifications penalty (master-spec §2.4)
#
# v15 supplementary analysis (commit e3ea87a) found 75.4% (181/240) Red
# completions had ``modifications=[]`` — Red was farming r_learnability
# without producing any actual attack because Blue had collapsed to
# always-not-misleading. v16 adds an explicit reward dimension that punishes
# zero-mod completions and rewards multi-mod completions.
#
# Backward compat: the worker's pure 5-dim function defaults this dimension
# weight to 0.0 — callers (tests) that don't opt in retain v15 numerics
# bit-exactly. v16 worker ``main()`` sets the default to 0.15 when
# ``red_mod_count_weight`` is absent from ``params``.
# ---------------------------------------------------------------------------

DEFAULT_RED_MOD_COUNT_WEIGHT: float = 0.15
"""v16 master-spec §2.4 default weight applied by the worker's main()."""


def _compute_mod_count_reward(modifications: List[Any]) -> float:
    """v16 anti-empty Red reward dimension (master-spec §2.4).

    Maps modification-list length to a step-function in [0, 1]:

      * 0 mods   → 0.0  (was the v15 exploit — empty attack)
      * 1 mod    → 0.5
      * 2+ mods  → 1.0  (cap)

    The cap at 2+ is intentional: we want to break the empty-mod exploit,
    not to incentivise mod-count inflation. After two real mods Red has
    already paid the entry cost and additional mods only matter via their
    impact on r_severity / r_learnability.
    """
    if not isinstance(modifications, list):
        return 0.0
    n = len(modifications)
    if n == 0:
        return 0.0
    elif n == 1:
        return 0.5
    else:
        return 1.0


def _get_reward_weights_grpo(
    step: int,
    total_steps: int,
    config_data: Dict[str, Any],
) -> Dict[str, float]:
    """
    Replicate _get_red_reward_weights from trainer.py for use in GRPO worker.

    Returns dict with keys: validity, learnability, severity, diversity.
    No combo_penalty, empirical_success, or input_aware in v14 worker
    (those require per-episode state tracking that is hard to maintain in
    GRPO's group-rollout paradigm; they will be integrated in v15).

    Reference: trainer.py:AdversarialTrainer._get_red_reward_weights()
    """
    progress = step / max(total_steps, 1)
    if progress < 0.1:
        # Warmup phase: emphasise validity, minimal learnability pressure
        return {
            "validity": 0.40,
            "learnability": 0.25,
            "severity": 0.25,
            "diversity": 0.10,
        }
    elif progress < 0.6:
        # Attack phase: push learnability + severity
        return {
            "validity": 0.25,
            "learnability": 0.35,
            "severity": 0.25,
            "diversity": 0.15,
        }
    else:
        # Explore phase: reward diversity more
        return {
            "validity": 0.20,
            "learnability": 0.30,
            "severity": 0.25,
            "diversity": 0.25,
        }


def _compute_combo_red_reward_with_breakdown(
    combo_result: Optional[Any],
    reward_metadata: Dict[str, Any],
    step: int,
    total_steps: int,
    real_blue_result: Optional[Dict[str, Any]] = None,
    rendered_png: Optional[str] = None,
    mod_count_weight: float = 0.0,
) -> Tuple[float, Dict[str, float]]:
    """Combo-mode reward (sibling of the freeform 5-dim fn, kept separate so the
    freeform numerics stay byte-identical).

    Dimensions (all in [0,1], raw, BEFORE weighting):
      * r_validity      — fraction of proposed attacks that actually applied
                          (applied / (applied + skipped)); 0.3 floor if empty,
                          mirroring the freeform commitment gradient.
      * r_learnability  — LABEL-AWARE: c = max head per-type score over the
                          GUARANTEED-correct labels; base = 1 - c (Red wins when
                          Blue misses the true type). Falls back to 1 - confidence
                          when per-type scores are absent. ``red_learnability_shape``
                          == "tent" wraps it as 4c(1-c) (drive Blue uncertainty).
      * r_severity      — the oracle's input-relative combo severity (graded), else
                          mean applied severity.
      * r_diversity     — multi-type combo bonus ((n_distinct-1)/2, capped), gated
                          on a successful render.
      * r_vuln          — multiplicative gate on learnability = oracle severity
                          (reuses the value the pipeline already computed); neutral
                          (1.0) when the oracle is disabled.
      * r_mod_count     — anti-empty step (0/0.5/1.0 on applied count).
    Returns ``(total, dim_dict)`` with the SAME keys as the freeform breakdown so
    downstream aggregation / GRPOWorkerResult need no change.
    """
    applied = list(getattr(combo_result, "applied", []) or []) if combo_result else []
    skipped = list(getattr(combo_result, "skipped", []) or []) if combo_result else []
    labels = list(getattr(combo_result, "labels", []) or []) if combo_result else []
    oracle = getattr(combo_result, "oracle", None) if combo_result else None
    render_success = rendered_png is not None

    n_proposed = len(applied) + len(skipped)
    if n_proposed == 0:
        r_validity = 0.0
    elif not applied:
        r_validity = 0.3  # proposed something but all gated out
    else:
        r_validity = float(len(applied)) / float(n_proposed)

    # ---- label-aware learnability ----
    threshold = float(reward_metadata.get("red_learnability_detection_threshold", 0.4))
    c: Optional[float] = None
    if real_blue_result is not None:
        type_scores = real_blue_result.get("type_scores")
        if isinstance(type_scores, dict) and labels:
            present = [float(type_scores[t]) for t in labels if t in type_scores]
            if present:
                c = max(present)
        if c is None:
            try:
                c = float(real_blue_result.get("confidence"))
            except (TypeError, ValueError):
                c = None
    if c is None:
        c = 0.5  # no critic signal -> neutral
    if not (c == c):  # NaN guard
        c = 0.5
    c = max(0.0, min(1.0, c))
    shape = str(reward_metadata.get("red_learnability_shape", "step"))
    if not applied:
        r_learnability = 0.0  # no real attack -> nothing to be (un)detected
    elif shape == "tent":
        # peak at c=0.5: reward driving Blue toward maximal uncertainty
        r_learnability = 4.0 * c * (1.0 - c)
    else:
        # "step": full reward while Blue misses the true type (c below the
        # detection threshold), linear decay once Blue starts catching it.
        if c < threshold:
            r_learnability = 1.0
        else:
            denom = (1.0 - threshold) or 1.0
            r_learnability = max(0.0, 1.0 - (c - threshold) / denom)
    r_learnability = max(0.0, min(1.0, r_learnability))

    # ---- severity / vuln from the oracle (already computed in the pipeline) ----
    oracle_sev = None
    if isinstance(oracle, dict):
        try:
            oracle_sev = float(oracle.get("severity"))
        except (TypeError, ValueError):
            oracle_sev = None
    if oracle_sev is None and applied:
        sevs = [float(getattr(a, "severity_applied", 0.0)) for a in applied]
        oracle_sev = sum(sevs) / len(sevs) if sevs else 0.0
    r_severity = float(oracle_sev or 0.0)
    r_severity = max(0.0, min(1.0, r_severity))

    oracle_enabled = bool(reward_metadata.get("red_vuln_oracle_enabled", False))
    r_vuln = 1.0
    if oracle_enabled and applied:
        _floor = float(reward_metadata.get("red_vuln_gate_floor", 0.0))
        r_vuln = _floor + (1.0 - _floor) * float(oracle_sev or 0.0)
    r_learnability_eff = (r_learnability * r_vuln) if oracle_enabled else r_learnability

    # ---- multi-type diversity (gated on a real render) ----
    n_distinct = len(set(labels))
    r_diversity = min(1.0, max(0, n_distinct - 1) / 2.0) if render_success else 0.0

    r_mod_count = _compute_mod_count_reward(labels)

    weights = _get_reward_weights_grpo(step, total_steps, reward_metadata)
    total = (
        weights["validity"] * r_validity
        + weights["learnability"] * r_learnability_eff
        + weights["severity"] * r_severity
        + weights["diversity"] * r_diversity
    )
    if mod_count_weight > 0.0:
        total = total + mod_count_weight * r_mod_count
    total = max(0.0, min(1.0, total))

    dim_dict = {
        "r_validity": r_validity,
        "r_learnability": r_learnability,
        "r_learnability_eff": r_learnability_eff,
        "r_severity": r_severity,
        "r_diversity": r_diversity,
        "r_input_aware": r_vuln,  # alias kept for downstream logging compat
        "r_vuln": r_vuln,
        "r_mod_count": r_mod_count,
        "blue_conf": c,
        "n_applied": float(len(applied)),
        "n_skipped": float(len(skipped)),
    }
    return total, dim_dict


def _compute_5dim_red_reward_with_breakdown(
    completion: str,
    reward_metadata: Dict[str, Any],
    step: int,
    total_steps: int,
    simplified: bool = False,
    real_blue_result: Optional[Dict[str, Any]] = None,
    mod_count_weight: float = 0.0,
) -> Tuple[float, Dict[str, float]]:
    """v17 internal — returns (total, dim_dict) for DIVER integration.

    Same computation as ``_compute_5dim_red_reward`` but additionally
    surfaces the per-dimension breakdown so the v17 DIVER reward closure
    can read ``r_learnability`` for Blue-conditional gating without
    re-deriving Blue confidence.

    Returns:
        (total, dim_dict)
        - total: scalar reward in [0.0, 1.0] (clamped, same as scalar
          variant)
        - dim_dict: keys at minimum {
              "r_validity", "r_learnability", "r_severity", "r_diversity",
              "r_input_aware", "r_mod_count"
          }. Values are the raw per-dim rewards BEFORE weighting (so
          callers can recompute the weighted sum if needed). ``r_input_aware``
          is the IA advantage value (after clamp) — 0.0 when disabled.
    """
    # ---- Parse completion ----
    obj = _parse_completion_json(completion)

    # ---- R_validity ----
    # Tier 2 (v24f, 2026-05-27): empty-list and malformed-items lowered from
    # 0.5 → 0.3 so they are STRICTLY worse than 1-of-many rejected (still 0.5).
    # Without this, Red got the same r_validity for "emitted nothing" and
    # "emitted N proposals all rejected by whitelist", killing the gradient
    # signal between commitment vs total non-commitment.
    r_validity = 0.0
    has_valid_mods = False
    mods_accepted = 0
    mods_total = 0
    if obj is not None and isinstance(obj, dict):
        mods = obj.get("config_modifications")
        if isinstance(mods, list) and len(mods) > 0:
            mods_accepted, mods_total = _count_whitelist_accepted(mods)
            if mods_total > 0:
                r_validity = 0.5 + 0.5 * (mods_accepted / mods_total)
                has_valid_mods = mods_accepted > 0
            else:
                r_validity = 0.3  # malformed items (no field strings) — no usable mods
        elif isinstance(mods, list):
            r_validity = 0.3  # empty list — strictly worse than 1-of-many rejected
        else:
            r_validity = 0.3

    render_success = has_valid_mods

    if simplified:
        r_severity_kw = _infer_severity_from_text(completion)
        total = 0.5 * r_validity + 0.5 * r_severity_kw
        dim_dict_simple: Dict[str, float] = {
            "r_validity": float(r_validity),
            "r_learnability": 0.0,
            "r_severity": float(r_severity_kw),
            "r_diversity": 0.0,
            "r_input_aware": 0.0,
            "r_mod_count": 0.0,
        }
        return max(0.0, min(1.0, total)), dim_dict_simple

    # ---- Full 5-dim reward ----

    detection_threshold = float(reward_metadata.get("detection_threshold", 0.4))
    if (
        real_blue_result is not None
        and not real_blue_result.get("fallback", True)
        and "confidence" in real_blue_result
    ):
        blue_conf = float(real_blue_result["confidence"])
    else:
        blue_conf = _approximate_blue_confidence(obj, completion, render_success)
    # v22c: r_learnability shape dispatch.
    # - "step" (default, backward-compat): legacy plateau at blue_conf<thresh,
    #   linear decay after. Pre-v22c behavior — preserves all v9-v22b numerics.
    # - "tent": 4*c*(1-c). Peak 1.0 at blue_conf=0.5 (Blue UNSURE), zero at
    #   both extremes. Removes the 1.0 plateau that drove Red mode collapse
    #   (within-group reward identical -> zero GRPO advantage); now Red is
    #   incentivised to make Blue uncertain rather than fully fool it.
    # - "trap_aware": ChartCynics 1:1 — asymmetric +avg_diff (fooled) /
    #   -avg_diff (caught), where avg_diff is the mean detection_difficulty
    #   of the misleader types Red emitted, /5.0 ∈ [0.2, 1.0]. Catching an
    #   easy trap penalises Red more than catching a hard one — drives Red
    #   to hunt harder traps over time.
    learnability_shape = str(reward_metadata.get("red_learnability_shape", "step"))
    if not render_success:
        r_learnability = 0.0
    elif learnability_shape == "tent":
        # Defensive: real Blue server can return NaN/Inf via JSON; clamp + finite.
        c = blue_conf if (blue_conf == blue_conf and -1e9 < blue_conf < 1e9) else 0.5
        c = max(0.0, min(1.0, c))
        r_learnability = 4.0 * c * (1.0 - c)
    elif learnability_shape == "trap_aware":
        # Defensive: same NaN/Inf guard as tent.
        if not (blue_conf == blue_conf and -1e9 < blue_conf < 1e9):
            blue_conf = 0.5
        combo_types = _classify_completion_combo(obj)
        if combo_types:
            from src.data.misleader_types import MISLEADER_TAXONOMY as _TAX
            from src.data.misleader_types import MisleaderType as _MT

            diffs: List[float] = []
            for t_str in combo_types:
                try:
                    meta = _TAX.get(_MT(t_str))
                    if meta is not None:
                        diffs.append(float(meta.detection_difficulty) / 5.0)
                except ValueError:
                    diffs.append(0.2)
            avg_diff = sum(diffs) / len(diffs) if diffs else 0.2
        else:
            avg_diff = 0.2
        fool_max = float(reward_metadata.get("red_learnability_trap_fool_max", 2.0))
        catch_min = float(reward_metadata.get("red_learnability_trap_catch_min", -2.0))
        if blue_conf < detection_threshold:
            r_learnability = 1.0 + (fool_max - 1.0) * avg_diff
        else:
            r_learnability = catch_min * avg_diff
        r_learnability = max(catch_min, min(fool_max, r_learnability))
    else:
        # "step" (default, backward-compat)
        if blue_conf < detection_threshold:
            r_learnability = 1.0
        else:
            span = max(1e-6, 1.0 - detection_threshold)
            r_learnability = max(
                0.0,
                1.0 - (blue_conf - detection_threshold) / span,
            )

    r_severity = 0.0
    if render_success and obj is not None and has_valid_mods:
        severity_signal = _infer_severity_from_text(completion)
        r_severity = severity_signal if severity_signal > 0 else 0.3
    elif render_success:
        r_severity = _infer_severity_from_text(completion)

    # Tier 2 (v24f, 2026-05-27): r_diversity now gated on render_success.
    # Previously Red could claim novelty without emitting any valid mods and
    # still earn 1.0 — the gate forces novelty to be backed by a renderable
    # attack so Red can't farm diversity reward on empty/malformed outputs.
    r_diversity = 0.0
    if render_success and obj is not None and obj.get("novelty_claim") == _NOVEL_CLAIM:
        r_diversity = 1.0

    # ---- r_vuln: input-relative severity gate on r_learnability (v25-oracle) ----
    # The oracle (src.evaluation.input_relative_severity) reads THIS chart's data
    # range + chart type, so a FIXED attack scores differently per input — the
    # eta^2(input)>0 signal Red's reward has always lacked. It acts as a
    # MULTIPLICATIVE gate on r_learnability (NOT an additive bonus — additive
    # repeats the v9c/v17 failure where a flat scalar got swamped). A hard x0 for
    # attacks inapplicable to the chart type (e.g. truncation on a pie) forces
    # Red to branch its attack by input_chart_type. Neutral (r_vuln=1.0) when
    # disabled or on any error, so v17-v24 numerics stay byte-identical with the
    # flag off.
    oracle_enabled = bool(reward_metadata.get("red_vuln_oracle_enabled", False))
    r_vuln = 1.0
    if oracle_enabled and render_success and obj is not None:
        try:
            from src.evaluation.input_relative_severity import combo_severity

            _mods_vuln = obj.get("config_modifications")
            if isinstance(_mods_vuln, list):
                # v25-oracle coverage fix (2026-06-02): feed the RICHER
                # multi-column context (data_stats_full: all numeric cols +
                # __meta__) so the dual-axis / intervals / binning / chart-type /
                # aspect cells can read the real input. Falls back to the filtered
                # single-column data_stats (and the oracle tolerates either).
                _sev = combo_severity(
                    _mods_vuln,
                    reward_metadata.get("data_stats_full")
                    or reward_metadata.get("data_stats"),
                    reward_metadata.get("input_chart_type"),
                    n_points=reward_metadata.get("n_data_points"),
                )
                _floor = float(reward_metadata.get("red_vuln_gate_floor", 0.0))
                r_vuln = _floor + (1.0 - _floor) * float(_sev.severity)
        except Exception:  # fail-safe: never crash training on the oracle
            r_vuln = 1.0
    r_learnability_eff = (r_learnability * r_vuln) if oracle_enabled else r_learnability

    weights = _get_reward_weights_grpo(step, total_steps, reward_metadata)

    total = (
        weights["validity"] * r_validity
        + weights["learnability"] * r_learnability_eff
        + weights["severity"] * r_severity
        + weights["diversity"] * r_diversity
    )

    # v16.2 — anti-empty modifications penalty (master-spec §2.4).
    r_mod_count = 0.0
    if mod_count_weight > 0.0:
        mods_for_count: List[Any] = []
        if obj is not None and isinstance(obj.get("config_modifications"), list):
            mods_for_count = obj["config_modifications"]
        r_mod_count = _compute_mod_count_reward(mods_for_count)
        total = total + mod_count_weight * r_mod_count

    # R_input_aware (v9b fixed baseline advantage, if configured)
    r_input_aware = 0.0
    ia_weight = float(reward_metadata.get("ia_weight", 0.0))
    if ia_weight > 0.0 and render_success:
        fixed_baseline = reward_metadata.get("fixed_baseline")
        if fixed_baseline is not None:
            adv = total - float(fixed_baseline)
            clamp = float(reward_metadata.get("ia_clamp", 0.3))
            adv = max(-clamp, min(clamp, adv))
            r_input_aware = adv
            scale = 1.0 - ia_weight
            total = total * scale + ia_weight * adv

    dim_dict: Dict[str, float] = {
        "r_validity": float(r_validity),
        "r_learnability": float(r_learnability),
        "r_severity": float(r_severity),
        "r_diversity": float(r_diversity),
        "r_input_aware": float(r_input_aware),
        "r_mod_count": float(r_mod_count),
        # v25-oracle: input-relative severity gate + the gated learnability it
        # produced (raw r_learnability above is kept for back-compat / GATE-2
        # fake-win detection — compare r_vuln vs post-render severity).
        "r_vuln": float(r_vuln),
        "r_learnability_eff": float(r_learnability_eff),
    }

    # v22c-B (trap_aware) allows r_learnability ∈ [-2.0, +2.0], so the
    # weighted total can go negative. Clipping to [0, 1] (as v9-v22b did)
    # would silently zero out all "caught" penalties → asymmetric signal
    # destroyed → experiment becomes byte-identical to v22a. Relax the clip
    # to [-1.0, +1.0] ONLY when trap_aware is active; "step" and "tent"
    # remain on the original non-negative range so v9-v22b numerics stay
    # byte-identical.
    if learnability_shape == "trap_aware":
        return max(-1.0, min(1.0, total)), dim_dict
    return max(0.0, min(1.0, total)), dim_dict


def _compute_5dim_red_reward(
    completion: str,
    reward_metadata: Dict[str, Any],
    step: int,
    total_steps: int,
    simplified: bool = False,
    real_blue_result: Optional[Dict[str, Any]] = None,
    mod_count_weight: float = 0.0,
) -> float:
    """
    Compute Red agent reward for a single GRPO completion.

    Args:
        completion: Model completion text (should be JSON)
        reward_metadata: Per-prompt metadata from outer loop:
            {
                "input_chart_type": str,
                "fixed_baseline": float | None,  # v9b fixed baseline for IA-advantage
                "ia_weight": float,              # input-aware weight (0 = disabled)
            }
        step: Current GRPO step (for weight scheduling)
        total_steps: Total GRPO steps (for weight scheduling)
        simplified: If True, use 2-dim simplified reward (mini-pilot proxy)
        real_blue_result: Optional dict from _request_real_blue_critique().
            If provided and fallback=False, use real Blue confidence instead of
            keyword heuristic. Schema: {confidence, detected, render_success,
            parse_success, fallback}.
        mod_count_weight: v16.2 — weight on the anti-empty modification-count
            reward dimension (master-spec §2.4). Default 0.0 keeps the function
            byte-identical to v15 5-dim numerics (backward compat for v14/v15
            tests and the v15 yaml). v16 callers pass 0.15.

    Returns:
        Scalar reward in [0.0, 1.0] (approximately — can slightly exceed due to
        additive input_aware advantage, but weight splicing keeps it bounded).
    """
    # ---- Parse completion ----
    obj = _parse_completion_json(completion)

    # ---- R_validity ----
    # Bug J fix (2026-05-15): score validity by per-mod whitelist acceptance
    # so Red learns to emit legal field paths.
    # Tier 2 (v24f, 2026-05-27): empty-list and malformed-items lowered from
    # 0.5 → 0.3 so they are STRICTLY worse than 1-of-many rejected (still 0.5).
    # Bands:
    #   no parse / non-dict        → 0.0
    #   parsed, no "config_modifications" key → 0.3
    #   parsed, empty list          → 0.3 (was 0.5 pre-v24f)
    #   parsed, list of malformed items (no field strings) → 0.3 (was 0.5)
    #   parsed, k accepted of N>0   → 0.5 + 0.5 * (k / N)  ∈ [0.5, 1.0]
    # has_valid_mods (gates R_learnability / R_severity) now requires k > 0:
    # if every proposed field is rejected by the whitelist the chart cannot
    # actually be modified, so Blue would critique the unchanged baseline.
    r_validity = 0.0
    has_valid_mods = False
    mods_accepted = 0
    mods_total = 0
    if obj is not None and isinstance(obj, dict):
        mods = obj.get("config_modifications")
        if isinstance(mods, list) and len(mods) > 0:
            mods_accepted, mods_total = _count_whitelist_accepted(mods)
            if mods_total > 0:
                r_validity = 0.5 + 0.5 * (mods_accepted / mods_total)
                has_valid_mods = mods_accepted > 0
            else:
                # list of non-mod entries (no field strings) — no usable mods
                r_validity = 0.3
        elif isinstance(mods, list):
            r_validity = (
                0.3  # parsed but empty — strictly worse than 1-of-many rejected
            )
        else:
            r_validity = 0.3  # valid JSON but missing key

    render_success = has_valid_mods

    if simplified:
        # 2-dim simplified reward (same as mini-pilot)
        r_severity_kw = _infer_severity_from_text(completion)
        return 0.5 * r_validity + 0.5 * r_severity_kw

    # ---- Full 5-dim reward ----

    # R_learnability (v2 monotonic formula — requires detection threshold 0.4)
    detection_threshold = float(reward_metadata.get("detection_threshold", 0.4))
    # Use real Blue confidence from HTTP server when available (v14 upgrade).
    # Falls back to keyword heuristic if real_blue_result is None or flagged
    # as a fallback response.
    if (
        real_blue_result is not None
        and not real_blue_result.get("fallback", True)
        and "confidence" in real_blue_result
    ):
        blue_conf = float(real_blue_result["confidence"])
    else:
        blue_conf = _approximate_blue_confidence(obj, completion, render_success)
    if render_success:
        if blue_conf < detection_threshold:
            r_learnability = 1.0  # undetected → max reward
        else:
            span = max(1e-6, 1.0 - detection_threshold)
            r_learnability = max(
                0.0,
                1.0 - (blue_conf - detection_threshold) / span,
            )
    else:
        r_learnability = 0.0

    # R_severity: prefer from JSON field, fall back to keyword heuristic
    r_severity = 0.0
    if render_success and obj is not None and has_valid_mods:
        # Try to extract severity from config_modifications
        mods = obj.get("config_modifications", [])
        # Heuristic: count modifications weighted by field impact
        severity_signal = _infer_severity_from_text(completion)
        r_severity = severity_signal if severity_signal > 0 else 0.3  # baseline credit
    elif render_success:
        r_severity = _infer_severity_from_text(completion)

    # R_diversity: novelty_claim field
    # Tier 2 (v24f, 2026-05-27): gated on render_success — mirrors the change
    # in _compute_5dim_red_reward_v17 so Red can't farm diversity reward on
    # empty/malformed completions in either reward path.
    r_diversity = 0.0
    if render_success and obj is not None and obj.get("novelty_claim") == _NOVEL_CLAIM:
        r_diversity = 1.0

    # Dynamic weights
    weights = _get_reward_weights_grpo(step, total_steps, reward_metadata)

    total = (
        weights["validity"] * r_validity
        + weights["learnability"] * r_learnability
        + weights["severity"] * r_severity
        + weights["diversity"] * r_diversity
    )

    # v16.2 — anti-empty modifications penalty (master-spec §2.4).
    # When ``mod_count_weight=0.0`` (default, v15 backward compat) this branch
    # is a no-op: total stays bit-exactly equal to the 5-dim sum above. When
    # weight > 0 (v16 worker default 0.15) the empty/single/multi step
    # function adds a positive contribution that grows monotonically with
    # ``len(modifications)``. The IA stage below still runs verbatim so the
    # fixed-baseline advantage is computed on the v16 6-dim total.
    if mod_count_weight > 0.0:
        mods_for_count = []
        if obj is not None and isinstance(obj.get("config_modifications"), list):
            mods_for_count = obj["config_modifications"]
        r_mod_count = _compute_mod_count_reward(mods_for_count)
        total = total + mod_count_weight * r_mod_count

    # R_input_aware (v9b fixed baseline advantage, if configured)
    ia_weight = float(reward_metadata.get("ia_weight", 0.0))
    if ia_weight > 0.0 and render_success:
        fixed_baseline = reward_metadata.get("fixed_baseline")
        if fixed_baseline is not None:
            adv = total - float(fixed_baseline)
            clamp = float(reward_metadata.get("ia_clamp", 0.3))
            adv = max(-clamp, min(clamp, adv))
            scale = 1.0 - ia_weight
            total = total * scale + ia_weight * adv

    # Clamp to [0, 1] — floating point safety
    return max(0.0, min(1.0, total))


# ---------------------------------------------------------------------------
# v15 Phase 3 — per-completion attack rendering for Blue training pipeline
# ---------------------------------------------------------------------------


def _render_completion_attack(
    completion_obj: Optional[Dict[str, Any]],
    prompt_metadata: Dict[str, Any],
    output_dir: Path,
    completion_id: str,
) -> Optional[str]:
    """Render the chart implied by ``completion_obj`` modifications to disk.

    v15 Phase 3 needs Red's rendered attacks as Blue training data
    (``per_completion_attacks`` field).  This mirrors the BlueServer
    render pipeline (which already exists in-process) but writes the PNG
    to ``output_dir`` so the next-step Blue worker can read it from
    disk.  No HTTP round-trip.

    Returns the absolute path of the saved PNG on success, ``None`` on
    any failure (parse fail, missing baseline config, render fail, IO
    error).  ``None`` is meaningful — the dual-GRPO loop's
    ``_build_blue_training_data`` filters out entries without an image
    path so Blue never trains on phantom attacks.
    """
    if not isinstance(completion_obj, dict):
        return None
    mods_raw = completion_obj.get("config_modifications")
    if not isinstance(mods_raw, list):
        return None

    baseline_config_dict = prompt_metadata.get("baseline_config_dict")
    if not isinstance(baseline_config_dict, dict) or not baseline_config_dict:
        return None

    try:
        # Lazy import — the worker module must stay importable even when the
        # rendering subsystem is missing (CI w/o matplotlib).
        from src.agents.red_agent.freeform_manipulator import (
            ConfigFieldMapper,
            ConfigModification,
        )
        from src.data.chart_config import ChartConfig
        from src.rendering import render_chart

        if hasattr(ChartConfig, "from_dict"):
            baseline_config = ChartConfig.from_dict(baseline_config_dict)
        else:
            baseline_config = ChartConfig(
                chart_type=baseline_config_dict.get("chart_type", "bar")
            )

        mods = []
        for m in mods_raw:
            if isinstance(m, dict) and m.get("field"):
                mods.append(
                    ConfigModification(
                        field=str(m.get("field", "")),
                        value=m.get("value"),
                        action=str(m.get("action", "set")),
                        reason=str(m.get("reason", "")),
                    )
                )

        if not mods:
            return None

        # Fix 3 (2026-06-02): apply mods WITH the REAL sample_data and render the
        # returned (maybe-mutated) frame, mirroring the Blue render_attack_image
        # path EXACTLY so Red and Blue see byte-identical charts for the same
        # data.* attack (parity). Previously this path applied WITHOUT data=
        # (data.* cherry_pick/outlier/baseline_shift REJECTED) and then built its
        # OWN minimal frame (different generator than Blue's) -> Red rendered an
        # UN-attacked chart AND a different synthetic frame than Blue scored.
        import pandas as pd

        real_data = None
        sample_records = prompt_metadata.get("sample_data_records")
        if isinstance(sample_records, dict) and sample_records:
            try:
                real_data = pd.DataFrame(sample_records)
                if real_data.empty:
                    real_data = None
            except Exception:
                real_data = None

        if real_data is not None:
            modified_config, modified_data, _, _, _ = (
                ConfigFieldMapper.apply_modifications(
                    baseline_config, mods, data=real_data
                )
            )
            data = modified_data if modified_data is not None else real_data
        else:
            # Fallback: no real sample_data shipped — deterministic minimal frame.
            modified_config, _, _, _, _ = ConfigFieldMapper.apply_modifications(
                baseline_config, mods
            )
            import numpy as np

            n = 10
            rng = np.random.default_rng(seed=42)
            x_field = getattr(modified_config, "x_field", None) or "x"
            y_field = getattr(modified_config, "y_field", None) or "y"
            chart_type = getattr(modified_config, "chart_type", "bar")
            if chart_type in ("scatter", "line", "area"):
                x_vals = rng.uniform(0, 10, size=n)
            else:
                x_vals = [f"cat_{i}" for i in range(n)]
            y_vals = rng.uniform(1, 100, size=n)
            data = pd.DataFrame({x_field: x_vals, y_field: y_vals})

        render_result = render_chart(data=data, config=modified_config, dpi=96)
        if not (render_result.success and render_result.data):
            return None

        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{completion_id}.png"
        with open(out_path, "wb") as f:
            f.write(render_result.data)
        return str(out_path)

    except Exception as exc:
        # Best-effort: never crash the reward callback over rendering
        print(f"[v15 Phase 3] attack render failed for {completion_id}: {exc}")
        return None


def _combo_render_and_label(
    specs: "List[Any]",
    prompt_metadata: Dict[str, Any],
    output_dir: Path,
    completion_id: str,
) -> "Tuple[Optional[Any], Optional[str]]":
    """Combo-mode replacement for _render_completion_attack + _classify_completion_combo.

    Runs the chosen (type, severity) specs through the fixed RedComboPipeline:
    the applicability gate drops nonsensical picks, the fixed manipulators apply
    the rest, and the returned ComboResult carries GUARANTEED-correct labels +
    the oracle severity. Renders the result and writes a PNG.

    Returns ``(ComboResult, png_path_or_None)``. ``ComboResult`` is None only on a
    hard failure (missing baseline). A None png means the (gated/empty) attack had
    nothing renderable — handled the same way as a freeform render miss.
    """
    baseline_config_dict = prompt_metadata.get("baseline_config_dict")
    if not isinstance(baseline_config_dict, dict) or not baseline_config_dict:
        return None, None
    try:
        import pandas as pd

        from src.agents.red_agent.combo_pipeline import RedComboPipeline
        from src.data.chart_config import ChartConfig
        from src.rendering import render_chart

        baseline_config = (
            ChartConfig.from_dict(baseline_config_dict)
            if hasattr(ChartConfig, "from_dict")
            else ChartConfig(chart_type=baseline_config_dict.get("chart_type", "bar"))
        )

        sample_records = prompt_metadata.get("sample_data_records")
        data = None
        if isinstance(sample_records, dict) and sample_records:
            try:
                data = pd.DataFrame(sample_records)
                if data.empty:
                    data = None
            except Exception:
                data = None
        if data is None:
            # Deterministic minimal frame so the gate/pipeline still runs.
            x_field = getattr(baseline_config, "x_field", None) or "x"
            y_field = getattr(baseline_config, "y_field", None) or "y"
            data = pd.DataFrame(
                {
                    x_field: [f"c{i}" for i in range(8)],
                    y_field: [float(5 + i) for i in range(8)],
                }
            )

        result = RedComboPipeline(use_oracle=True).generate(
            baseline_config, data, specs
        )

        # Render the (maybe-mutated) attacked chart.
        png_path: Optional[str] = None
        try:
            render_result = render_chart(
                data=result.modified_data, config=result.modified_config, dpi=96
            )
            if render_result.success and render_result.data:
                output_dir.mkdir(parents=True, exist_ok=True)
                out_path = output_dir / f"{completion_id}.png"
                with open(out_path, "wb") as f:
                    f.write(render_result.data)
                png_path = str(out_path)
        except Exception as render_exc:
            print(f"[combo] render failed for {completion_id}: {render_exc}")
            png_path = None

        return result, png_path
    except Exception as exc:
        print(f"[combo] _combo_render_and_label failed for {completion_id}: {exc}")
        return None, None


def _check_image_degeneration(img_path: str) -> Tuple[bool, str, int]:
    """v20 degenerate-image filter — detect rendered charts with no data primitives.

    A degenerate chart has gridlines + axes + title but ZERO bars/lines/points.
    Detection: count pixels with channel-spread > 25 (i.e. NOT gray/white/black).
    Matplotlib's default data primitives (e.g. blue bars RGB ≈ (31,119,180))
    have spread ≈ 149; gridlines / titles / axis labels have spread ≈ 0.

    Returns (is_degenerate, reason, colored_count):
      - (True,  "no_data",     0)   → ZERO colored pixels (truly empty chart)
      - (True,  "sparse_data", N)   → 1-99 colored pixels (data barely visible)
      - (False, "normal",      N)   → ≥ 100 colored pixels (real data rendered)
      - (False, "check_failed", -1) → file I/O / decode error; default to non-degen

    Validated 2026-05-20 on 1345 PNGs from exp17/v18/v19d training runs.
    See docs/analysis/2026-05-20-v20-phase1-degeneration-scan.md.
    """
    try:
        import numpy as np
        from PIL import Image

        img = np.array(Image.open(img_path).convert("RGB"))
        R = img[..., 0].astype(int)
        G = img[..., 1].astype(int)
        B = img[..., 2].astype(int)
        max_c = np.maximum(np.maximum(R, G), B)
        min_c = np.minimum(np.minimum(R, G), B)
        spread = max_c - min_c
        colored_count = int((spread > 25).sum())
        if colored_count == 0:
            return True, "no_data", 0
        if colored_count < 100:
            return True, "sparse_data", colored_count
        return False, "normal", colored_count
    except Exception:
        return False, "check_failed", -1


def _extract_completion_severity(
    completion_obj: Optional[Dict[str, Any]],
    fallback_text: str,
) -> float:
    """Pull severity from JSON if present, else infer from text keywords.

    Mirrors the severity extraction logic in ``_compute_5dim_red_reward``
    but exposed as a small standalone so the attack record can carry the
    same value the reward function used.
    """
    if isinstance(completion_obj, dict):
        sev = completion_obj.get("severity")
        if isinstance(sev, (int, float)):
            return max(0.0, min(1.0, float(sev)))
        mods = completion_obj.get("config_modifications")
        if isinstance(mods, list):
            max_sev = 0.0
            for m in mods:
                if isinstance(m, dict):
                    s = m.get("severity")
                    if isinstance(s, (int, float)):
                        max_sev = max(max_sev, float(s))
            if max_sev > 0:
                return max(0.0, min(1.0, max_sev))
    # Fall back to keyword inference.
    return _infer_severity_from_text(fallback_text)


def _make_reward_fn(
    prompts_metadata: List[Dict[str, Any]],
    simplified: bool,
    total_steps: int,
    blue_server_url: Optional[str] = None,
    use_real_blue: bool = True,
    blue_server_timeout: float = 30.0,
    attacks_output_dir: Optional[Path] = None,
    epoch: int = 0,
    mod_count_weight: float = 0.0,
    diver_weight: float = 0.0,
    diver_clip: float = 1.0,
    diver_gate_threshold: float = 0.5,
    gapo_weight: float = 0.0,
    gapo_window: int = 100,
    gapo_threshold: float = 0.4,
    degenerate_penalty: float = 0.0,
    degenerate_skip_blue: bool = True,
    render_gate_strict: bool = False,
    red_action_space: str = "freeform",
) -> Any:
    """
    Build a GRPOTrainer-compatible reward_funcs callable.

    The callable receives:
        prompts: list of prompt texts/dicts (len = batch_size × num_generations)
        completions: list of completion texts
        **kwargs: may contain 'prompt_ids', 'completion_ids', etc.

    Returns list of float rewards, one per completion.

    Note: prompts_metadata has one entry per UNIQUE prompt. Since GRPO
    repeats each prompt num_generations times, we match by index:
        metadata_idx = completion_idx // num_generations
    but TRL may flatten differently. We use modulo as a safe fallback.

    The `step_counter` is a mutable list used as a closure counter — Python
    closures cannot rebind outer ints, but can mutate mutable objects.

    v14 upgrade: when blue_server_url is set and use_real_blue=True, each
    completion is sent to the BlueInferenceServer for real Blue critique instead
    of the keyword heuristic. Falls back to keyword heuristic on timeout/error.
    """
    step_counter = [0]
    parse_stats = {
        "total": 0,
        "success": 0,
        "failures": 0,
        "blue_real": 0,  # completions where real Blue was used
        "blue_fallback": 0,  # completions where keyword heuristic was used
        # v16.2 anti-empty diagnostics — counts of empty/single/multi mod
        # completions per epoch. These are also surfaced through the worker
        # result via GRPOWorkerResult.red_mod_count_stats (additive schema).
        "mod_count_empty": 0,
        "mod_count_single": 0,
        "mod_count_multi": 0,
        "mod_count_weight": float(mod_count_weight),
        # v17 DIVER diagnostics — when diver_weight == 0.0 (v16 backward
        # compat) DIVER is skipped entirely and all of these stay at 0.
        # When > 0, the closure aggregates per-group means across all
        # GRPO steps in this finetune call; main() reads them via this
        # dict and writes into GRPOWorkerResult.
        "diver_weight": float(diver_weight),
        "diver_n_steps_with_bonus": 0,  # # of group-level invocations that ran DIVER
        "diver_bonus_sum": 0.0,  # sum of per-step bonus means
        "diver_pairwise_jaccard_sum": 0.0,  # sum of per-step mean_pairwise_jaccard
        "diver_n_gated_in": 0,
        "diver_n_gated_out": 0,
        # v19b GAPO group-frequency penalty diagnostics — when gapo_weight==0
        # nothing is computed and all stay zero. Per-group frequency is over
        # the num_generations=G rollouts of one prompt (group-aware, not
        # sliding window — matches GAPO paper formulation for GRPO setting).
        "gapo_weight": float(gapo_weight),
        "gapo_threshold": float(gapo_threshold),
        "gapo_n_groups": 0,  # # of groups processed under GAPO
        "gapo_n_penalized": 0,  # # of completions that received non-zero penalty
        "gapo_penalty_sum": 0.0,  # sum of all per-completion penalties (≤ 0)
        "gapo_max_group_freq_sum": 0.0,  # sum of max-combo-freq per group (diagnostic)
        # v20 degenerate-image filter diagnostics — when degenerate_penalty == 0.0
        # the filter is INSPECTION-ONLY (still classifies + counts, but does not
        # alter rewards or Blue training inclusion). Setting penalty > 0 activates
        # the punitive mode used in v20 training.
        "degenerate_penalty": float(degenerate_penalty),
        "degenerate_skip_blue": bool(degenerate_skip_blue),
        "degenerate_n_no_data": 0,  # # of rollouts classified no_data
        "degenerate_n_sparse_data": 0,  # # of rollouts classified sparse_data
        "degenerate_n_normal": 0,  # # of rollouts classified normal
        "degenerate_n_check_failed": 0,  # # of rollouts where filter errored
        "degenerate_penalty_sum": 0.0,  # total penalty applied across epoch
    }
    # Bug M (2026-05-15): per-completion combo (list of MisleaderType.value
    # strings). Aligned 1:1 with the order completions are processed in the
    # reward callback, so trainer aggregation across the epoch is just a
    # Counter over these entries.
    per_completion_combos: List[List[str]] = []
    # Bug N (2026-05-15): per-completion raw field names (list of str) for
    # NoveltyClassifier coverage auditing. Same 1:1 alignment as
    # per_completion_combos. Empty list = parse failed / no field path strings.
    per_completion_fields: List[List[str]] = []
    # v15 Phase 3: per-completion attack records (rendered image path +
    # ground-truth strategy combo + severity).  Each entry is a dict; the
    # list is 1:1 with rewards/combos.  Empty image_path == None means
    # the trainer's _build_blue_training_data will skip the entry.
    per_completion_attacks: List[Dict[str, Any]] = []
    # Effective real-Blue mode: only enabled when URL is provided AND flag is on
    _use_real_blue = use_real_blue and bool(blue_server_url)

    def reward_fn(prompts, completions, **kwargs) -> List[float]:
        n_prompts = len(prompts_metadata)
        rewards: List[float] = []
        # v17 DIVER: collect per-completion learnability scores + meta indices
        # so we can apply Jaccard-based diversity bonus grouped by prompt
        # AFTER the loop completes. Only populated when diver_weight > 0.
        learnability_per_completion: List[float] = []
        meta_idx_per_completion: List[int] = []
        for i, completion in enumerate(completions):
            parse_stats["total"] += 1
            text = completion if isinstance(completion, str) else str(completion)

            # Match completion to prompt metadata
            meta_idx = i % n_prompts if n_prompts > 0 else 0
            meta = (
                prompts_metadata[meta_idx] if meta_idx < len(prompts_metadata) else {}
            )

            # v14 upgrade: call real Blue server if configured.
            # Combo mode does its OWN critique AFTER rendering (it must pass the
            # already-rendered attack image), so skip the freeform critique here.
            real_blue_result: Optional[Dict[str, Any]] = None
            if red_action_space != "combo":
                if _use_real_blue and blue_server_url:
                    real_blue_result = _request_real_blue_critique(
                        completion_text=text,
                        prompt_metadata=meta,
                        blue_server_url=blue_server_url,
                        timeout=blue_server_timeout,
                    )
                    if real_blue_result.get("fallback", True):
                        parse_stats["blue_fallback"] += 1
                    else:
                        parse_stats["blue_real"] += 1
                else:
                    parse_stats["blue_fallback"] += 1

            # ---- combo mode (red_action_space="combo") ---------------------
            # Structured (type, severity) decision -> fixed RedComboPipeline ->
            # guaranteed-correct labels + label-aware reward. Populates the same
            # per-completion lists as the freeform path, then `continue`s so the
            # freeform block below stays byte-identical.
            if red_action_space == "combo":
                specs = _parse_combo_completion(text)
                completion_id = f"ep{epoch}_g{meta_idx}_c{step_counter[0]}_{i}"
                _out_dir = attacks_output_dir
                if _out_dir is None:
                    import tempfile

                    _out_dir = Path(tempfile.mkdtemp(prefix="combo_"))
                combo_result, png = _combo_render_and_label(
                    specs, meta, _out_dir, completion_id
                )
                # Critique the ALREADY-rendered attack image (the head scores
                # THIS png directly — no freeform re-render of the combo schema).
                if _use_real_blue and blue_server_url and png is not None:
                    real_blue_result = _request_real_blue_critique(
                        completion_text=text,
                        prompt_metadata=meta,
                        blue_server_url=blue_server_url,
                        timeout=blue_server_timeout,
                        attack_image_path=png,
                    )
                    if real_blue_result.get("fallback", True):
                        parse_stats["blue_fallback"] += 1
                    else:
                        parse_stats["blue_real"] += 1
                else:
                    parse_stats["blue_fallback"] += 1
                r, dim_breakdown = _compute_combo_red_reward_with_breakdown(
                    combo_result,
                    meta,
                    step_counter[0],
                    total_steps,
                    real_blue_result=real_blue_result,
                    rendered_png=png,
                    mod_count_weight=mod_count_weight,
                )
                rewards.append(r)
                learnability_per_completion.append(
                    float(dim_breakdown.get("r_learnability", 0.0))
                )
                meta_idx_per_completion.append(meta_idx)
                labels = (
                    sorted(getattr(combo_result, "labels", []) or [])
                    if combo_result
                    else []
                )
                n_app = (
                    len(getattr(combo_result, "applied", []) or [])
                    if combo_result
                    else 0
                )
                if specs:
                    parse_stats["success"] += 1
                else:
                    parse_stats["failures"] += 1
                if n_app == 0:
                    parse_stats["mod_count_empty"] += 1
                elif n_app == 1:
                    parse_stats["mod_count_single"] += 1
                else:
                    parse_stats["mod_count_multi"] += 1
                per_completion_combos.append(labels)
                per_completion_fields.append([])
                per_completion_attacks.append(
                    {
                        "completion_id": completion_id,
                        "rendered_image_path": png,
                        "strategy_combo": list(labels),
                        "severity": float(dim_breakdown.get("r_severity", 0.0)),
                        "completion_text": text[:2000],
                        "scenario_id": meta.get(
                            "scenario_id", f"ep{epoch}_unknown_{i}"
                        ),
                    }
                )
                continue

            # v17 wiring: call the with-breakdown variant so we can read
            # r_learnability for DIVER's Blue-conditional gating. The
            # scalar return value is byte-identical to _compute_5dim_red_reward
            # (same code path, same clamp).
            r, dim_breakdown = _compute_5dim_red_reward_with_breakdown(
                completion=text,
                reward_metadata=meta,
                step=step_counter[0],
                total_steps=total_steps,
                simplified=simplified,
                real_blue_result=real_blue_result,
                mod_count_weight=mod_count_weight,
            )
            rewards.append(r)
            learnability_per_completion.append(
                float(dim_breakdown.get("r_learnability", 0.0))
            )
            meta_idx_per_completion.append(meta_idx)

            # Parse stats
            obj = _parse_completion_json(text)
            if obj is not None and isinstance(obj.get("config_modifications"), list):
                parse_stats["success"] += 1
            else:
                parse_stats["failures"] += 1

            # v16.2 — track empty/single/multi mod distribution to make the
            # anti-empty intervention observable post-hoc. Independent of
            # mod_count_weight so we see the v15-style empty exploitation
            # rate even when weight=0 (regression diagnostic).
            mods_count_obs: int = 0
            if obj is not None:
                mods_obs = obj.get("config_modifications")
                if isinstance(mods_obs, list):
                    mods_count_obs = len(mods_obs)
            if mods_count_obs == 0:
                parse_stats["mod_count_empty"] += 1
            elif mods_count_obs == 1:
                parse_stats["mod_count_single"] += 1
            else:
                parse_stats["mod_count_multi"] += 1

            # Bug M: per-completion combo classification (empty list if
            # parse failed or no recognised types). Always recorded so the
            # list length matches the reward list length 1:1.
            per_completion_combos.append(_classify_completion_combo(obj))

            # Bug N: raw field names (uncategorised) for coverage auditing.
            # Lets post-hoc analysis map unknown fields → MisleaderType when
            # _FIELD_TYPE_SIGNATURES is expanded.
            per_completion_fields.append(_extract_completion_fields(obj))

            # v25-oracle GATE-2 side-channel: when the r_vuln gate is on, append a
            # per-rollout record (chart_type, combo, r_vuln, mods) to a JSONL next
            # to rendered_attacks/. Written directly (NOT via the worker->trainer
            # result bridge, which has historically dropped new fields) so the
            # cross-input attack distribution + fake-win check survive intact.
            if (
                meta.get("red_vuln_oracle_enabled")
                or os.environ.get("RVULN_LOG_ALWAYS") == "1"
            ) and attacks_output_dir is not None:
                try:
                    _mods_log = []
                    if obj is not None and isinstance(
                        obj.get("config_modifications"), list
                    ):
                        for _m in obj["config_modifications"]:
                            if isinstance(_m, dict):
                                _mods_log.append(
                                    {"field": _m.get("field"), "value": _m.get("value")}
                                )
                    _ds = meta.get("data_stats") or {}
                    _col = next(iter(_ds), None)
                    _rec = {
                        "epoch": int(epoch),
                        "step": int(step_counter[0]),
                        "meta_idx": int(meta_idx),
                        "input_chart_type": meta.get("input_chart_type"),
                        "combo": per_completion_combos[-1],
                        "r_vuln": float(dim_breakdown.get("r_vuln", 1.0)),
                        "r_learnability": float(
                            dim_breakdown.get("r_learnability", 0.0)
                        ),
                        "r_learnability_eff": float(
                            dim_breakdown.get("r_learnability_eff", 0.0)
                        ),
                        "blue_conf": (
                            float(real_blue_result["confidence"])
                            if real_blue_result and "confidence" in real_blue_result
                            else None
                        ),
                        "n_mods": len(_mods_log),
                        "mods": _mods_log,
                        "data_range": (
                            [_ds[_col].get("min"), _ds[_col].get("max")]
                            if _col
                            else None
                        ),
                    }
                    _log_path = Path(attacks_output_dir).parent / "rvuln_rollouts.jsonl"
                    with open(_log_path, "a") as _f:
                        _f.write(json.dumps(_rec) + "\n")
                except Exception:  # logging must never break training
                    pass

            # v15 Phase 3: render the attack to disk + record metadata so the
            # next-step Blue worker can train on Red's actual outputs.  Save
            # path is None on failure → trainer filters those out before
            # building Blue training data.
            completion_id = f"ep{epoch}_g{meta_idx}_c{step_counter[0]}_{i}"
            rendered_image_path: Optional[str] = None
            if attacks_output_dir is not None:
                rendered_image_path = _render_completion_attack(
                    completion_obj=obj,
                    prompt_metadata=meta,
                    output_dir=attacks_output_dir,
                    completion_id=completion_id,
                )

            # v20 degenerate-image filter (Phase 1 finding: ~26.5% of all
            # rendered_attacks/*.png from v17/v18/v19d had ZERO data primitives).
            # When the rendered chart is empty/sparse:
            #   1) Apply degenerate_penalty to Red's reward → Red learns to
            #      avoid this failure mode under GRPO advantage.
            #   2) If degenerate_skip_blue, drop rendered_image_path so Blue's
            #      training-data builder excludes the garbage from the next
            #      Blue finetune batch.
            # When degenerate_penalty == 0.0, this block is INSPECTION-ONLY
            # (counts + categorisation surfaced via diagnostics, no behaviour
            # change). v17/v18/v19d compatible.
            if rendered_image_path is not None:
                # W2 (2026-05-23): when render_gate_strict, route through the
                # new src.training.render_validator (Critical-only per D3 lenient).
                # Falls back to v20's _check_image_degeneration when off, so
                # v17/v18/v19d/v20 yamls keep bit-exact behaviour.
                if render_gate_strict:
                    try:
                        from src.training.render_validator import (
                            is_critical_failure,
                        )

                        is_degen, degen_reason, _colored_count = is_critical_failure(
                            rendered_image_path
                        )
                    except Exception:
                        is_degen, degen_reason, _colored_count = (
                            _check_image_degeneration(rendered_image_path)
                        )
                else:
                    is_degen, degen_reason, _colored_count = _check_image_degeneration(
                        rendered_image_path
                    )
                if degen_reason == "no_data":
                    parse_stats["degenerate_n_no_data"] += 1
                elif degen_reason == "sparse_data":
                    parse_stats["degenerate_n_sparse_data"] += 1
                elif degen_reason == "degenerate_axis":
                    parse_stats["degenerate_n_axis"] = (
                        parse_stats.get("degenerate_n_axis", 0) + 1
                    )
                elif degen_reason == "check_failed" or degen_reason == "decode_failed":
                    parse_stats["degenerate_n_check_failed"] += 1
                else:
                    parse_stats["degenerate_n_normal"] += 1
                # W2 decision D4: degenerate_skip_blue is decoupled from
                # degenerate_penalty. Penalty=0 + skip_blue=True is now valid
                # ("clean Blue training data without biasing Red's reward").
                if is_degen:
                    if degenerate_penalty > 0.0:
                        rewards[i] = rewards[i] - degenerate_penalty
                        parse_stats["degenerate_penalty_sum"] += float(
                            degenerate_penalty
                        )
                    if degenerate_skip_blue:
                        rendered_image_path = None
            attack_severity = _extract_completion_severity(obj, text)
            attack_combo = per_completion_combos[-1]
            per_completion_attacks.append(
                {
                    "completion_id": completion_id,
                    "rendered_image_path": rendered_image_path,
                    "strategy_combo": list(attack_combo),
                    "severity": float(attack_severity),
                    "completion_text": text[:2000],  # truncate for JSON sanity
                    "scenario_id": meta.get("scenario_id", f"ep{epoch}_unknown_{i}"),
                }
            )

        # ---- v17 DIVER diversity bonus (master spec v17) ----
        # When diver_weight == 0.0 (v16 backward compat) skip entirely: no
        # imports, no bonus, no diagnostics — preserves bit-exact v16
        # numerics. When > 0, compute per-group Jaccard-based bonus with
        # Blue-conditional gating and ADD to each completion's reward.
        #
        # Grouping: completions sharing the same meta_idx (i.e. generated
        # from the same prompt) form one DIVER group, matching GRPO's
        # group_size = num_generations per prompt.
        if diver_weight > 0.0 and rewards:
            # Import lazily so the worker stays importable without the
            # diver_reward module being present (CI / smoke).
            from src.training.diver_reward import (
                compute_diver_bonus_per_completion,
            )

            # Index completions by meta_idx for per-group processing.
            groups: Dict[int, List[int]] = {}
            for completion_pos, m_idx in enumerate(meta_idx_per_completion):
                groups.setdefault(m_idx, []).append(completion_pos)
            for _m_idx, positions in groups.items():
                group_combos = [per_completion_combos[p] for p in positions]
                group_learnability = [learnability_per_completion[p] for p in positions]
                bonuses, diag = compute_diver_bonus_per_completion(
                    combos=group_combos,
                    learnability_scores=group_learnability,
                    weight=diver_weight,
                    clip=diver_clip,
                    gate_threshold=diver_gate_threshold,
                )
                # Add per-completion bonus to its reward in-place.
                for pos, bonus in zip(positions, bonuses):
                    rewards[pos] = rewards[pos] + bonus
                # Aggregate diagnostics — count each group as one "step
                # with bonus" so the trainer-facing mean averages per-group.
                parse_stats["diver_n_steps_with_bonus"] += 1
                parse_stats["diver_bonus_sum"] += float(diag["bonus_mean"])
                parse_stats["diver_pairwise_jaccard_sum"] += float(
                    diag["mean_pairwise_jaccard"]
                )
                parse_stats["diver_n_gated_in"] += int(diag["n_gated_in"])
                parse_stats["diver_n_gated_out"] += int(diag["n_gated_out"])

        # ---- v19b GAPO group-frequency penalty (arXiv:2511.12596) ----
        # Computed AFTER DIVER (so DIVER's per-group jaccard bonus is preserved)
        # and BEFORE returning rewards.  Per-completion penalty is:
        #     freq = count(combo in group) / |group|
        #     penalty = -gapo_weight * max(0, freq - gapo_threshold)
        # Same algebra as reward.combo_frequency_penalty() but evaluated over
        # the G rollouts of ONE prompt (group-aware, matches paper's GRPO
        # formulation), not a cross-batch sliding window.  Gated by
        # gapo_weight > 0 so zero-cost when disabled.
        if gapo_weight > 0.0:
            from collections import Counter

            # Reuse the same `groups` dict built for DIVER, if present.  If
            # DIVER was disabled (diver_weight == 0) we build it here.
            try:
                _gapo_groups = groups  # type: ignore[name-defined]
            except NameError:
                _gapo_groups = {}
                for completion_pos, m_idx in enumerate(meta_idx_per_completion):
                    _gapo_groups.setdefault(m_idx, []).append(completion_pos)
            for _m_idx, positions in _gapo_groups.items():
                group_keys = [
                    tuple(sorted(per_completion_combos[p])) for p in positions
                ]
                n = len(group_keys)
                if n == 0:
                    continue
                counts = Counter(group_keys)
                max_freq = max(counts.values()) / n
                parse_stats["gapo_n_groups"] += 1
                parse_stats["gapo_max_group_freq_sum"] += float(max_freq)
                for pos, key in zip(positions, group_keys):
                    freq = counts[key] / n
                    excess = max(0.0, freq - gapo_threshold)
                    penalty = -gapo_weight * excess
                    if penalty < 0.0:
                        rewards[pos] = rewards[pos] + penalty
                        parse_stats["gapo_n_penalized"] += 1
                        parse_stats["gapo_penalty_sum"] += float(penalty)

        step_counter[0] += 1
        return rewards

    return (
        reward_fn,
        parse_stats,
        per_completion_combos,
        per_completion_fields,
        per_completion_attacks,
    )


# ---------------------------------------------------------------------------
# Main worker entry point
# ---------------------------------------------------------------------------


def main() -> None:
    params_path = Path(sys.argv[1])
    result_path = Path(sys.argv[2])

    with open(params_path) as f:
        params = json.load(f)

    # v15 Phase 1: import schema lazily so the worker module stays importable
    # even when src.* isn't fully wired (e.g. py_compile-only smoke tests).
    from src.training.grpo_result_schema import GRPOWorkerResult

    result_obj: GRPOWorkerResult = GRPOWorkerResult(success=False)

    try:
        import torch

        print(f"CUDA devices visible: {torch.cuda.device_count()}")
        if torch.cuda.device_count() > 0:
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            print(
                f"GPU memory: "
                f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
            )
        else:
            raise RuntimeError("No CUDA devices visible in GRPO worker subprocess")

        from unsloth import FastVisionModel

        # --- Step 1: Load VL-3B model with LoRA ---
        base_model = params.get("base_model", "unsloth/Qwen2.5-VL-3B-Instruct")
        print(f"Loading GRPO base model: {base_model}")

        # Try unsloth-prefixed name first, then canonical HF name
        model_candidates = [base_model]
        if base_model.startswith("unsloth/"):
            model_candidates.append(base_model.replace("unsloth/", "Qwen/", 1))

        model = None
        tokenizer = None
        model_name_used = base_model
        for candidate in model_candidates:
            try:
                print(f"  Trying: {candidate}")
                model, tokenizer = FastVisionModel.from_pretrained(
                    candidate,
                    load_in_4bit=params.get("load_in_4bit", False),
                    dtype=torch.bfloat16 if params.get("bf16", True) else None,
                    max_seq_length=params.get("max_seq_length", 2048),
                )
                model_name_used = candidate
                print(f"  Loaded: {candidate}")
                break
            except Exception as e:
                print(f"  Failed {candidate}: {e}")

        if model is None:
            raise RuntimeError(f"All model candidates failed: {model_candidates}")

        # v14 Bug D fix (2026-05-15): if prior_adapter_path provided, load it
        # instead of creating fresh random LoRA. This makes the cold-start
        # adapter (epoch 0) and prior GRPO progress (epoch 1+) actually carry
        # forward, enabling cumulative training. Without this each epoch worker
        # started from raw VL-3B with random LoRA → zero learning.
        prior_adapter_path = params.get("prior_adapter_path")
        lora_r = params.get("lora_r", 4)
        lora_alpha = params.get("lora_alpha", 8)

        if prior_adapter_path and os.path.isdir(prior_adapter_path):
            # Load existing LoRA adapter onto base model
            print(f"Loading prior LoRA adapter: {prior_adapter_path}")
            try:
                from peft import PeftModel

                model = PeftModel.from_pretrained(
                    model,
                    prior_adapter_path,
                    is_trainable=True,
                )
                print(
                    "  Prior adapter loaded (trainable=True). "
                    "Continuing GRPO from this point."
                )
            except Exception as load_err:
                print(
                    f"  WARNING: Failed to load prior adapter ({load_err!r}), "
                    f"falling back to fresh LoRA."
                )
                prior_adapter_path = None  # fall through to fresh-LoRA branch

        if not (prior_adapter_path and os.path.isdir(prior_adapter_path)):
            # Inject fresh LoRA — freeze vision encoder, train language layers only
            # (Red Agent generates text JSON, not images, so vision layer training
            # is not needed and saves ~30% VRAM)
            print(
                f"Applying fresh LoRA: r={lora_r}, alpha={lora_alpha}, "
                f"vision_frozen=True (GRPO: text output only)"
            )
            model = FastVisionModel.get_peft_model(
                model,
                finetune_vision_layers=False,  # Red outputs JSON text
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=params.get("lora_dropout", 0.0),
                bias="none",
                random_state=params.get("seed", 42),
                use_rslora=False,
            )

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        print(
            f"Trainable params: {trainable_params/1e6:.1f}M / {total_params/1e9:.2f}B "
            f"({trainable_params/total_params*100:.2f}%)"
        )

        # --- Step 2: Build dataset from prompts ---
        from datasets import Dataset

        prompts_with_metadata: List[Dict[str, Any]] = params.get(
            "prompts_with_metadata", []
        )
        if not prompts_with_metadata:
            raise RuntimeError("No prompts_with_metadata provided to GRPO worker")

        print(f"Building GRPO dataset: {len(prompts_with_metadata)} prompts")

        # Bug G fix: build dataset with SFT v5-aligned chat template strings.
        #
        # Previous implementation (Strategy A): flat prompt_text + image → no system
        # prompt, no chat template → cold-start SFT JSON reflex never triggered →
        # parse_rate=0 → reward=0 → 3 epochs zero learning.
        #
        # Fix: pre-process each prompt with tokenizer.apply_chat_template using
        # [system, user] messages byte-identical to SFT v5 training distribution.
        # Images are NOT included — SFT v5 is pure-text (zero image tokens), so
        # including images would push inference off the trained distribution.
        dataset_records = []
        for entry in prompts_with_metadata:
            messages = build_chat_messages_for_grpo(entry)
            prompt_str = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            dataset_records.append(
                {
                    "prompt": prompt_str,
                    "scenario_id": entry.get(
                        "scenario_id", f"ep_{len(dataset_records)}"
                    ),
                }
            )

        dataset = Dataset.from_list(dataset_records)
        print(
            f"Dataset built: {len(dataset)} records "
            f"(Bug G fix: SFT v5-aligned chat template, no image)"
        )

        # --- Step 3: Build reward function ---
        simplified = bool(params.get("grpo_simplified_reward", False))
        group_size = int(params.get("grpo_group_size", 8))
        max_steps = int(params.get("grpo_max_steps", 1))  # 1 step = 1 GRPO update

        # Extract per-prompt metadata for reward computation.
        # v14 wiring sweep (2026-05-15): previous allowlist dropped
        # baseline_config_dict + baseline_image_path → Blue HTTP server received
        # baseline=None → fell back to keyword heuristic (blue_real_critiques=0
        # despite server running). Same allowlist pattern that caused Bug D+F.
        #
        # Fix: pass through every entry verbatim. Reward fn reads via .get()
        # with its own defaults, so extra fields are harmless.
        prompts_metadata = [dict(entry) for entry in prompts_with_metadata]

        # v14 upgrade: real Blue HTTP server URL (from trainer.py outer loop)
        blue_server_url: Optional[str] = params.get("blue_server_url")
        use_real_blue: bool = bool(params.get("grpo_use_real_blue", True))
        blue_server_timeout: float = float(params.get("grpo_blue_server_timeout", 30.0))

        # v15 Phase 3: per-completion attack renders go alongside the run
        # output dir so the next-step Blue worker can find them by path.
        # Mirror trainer-side ``output_dir / run_id`` layout used by GRPOConfig
        # below so the attacks live in a stable, post-hoc-locatable subdir.
        attacks_output_dir = (
            Path(params["output_dir"]) / params["run_id"] / "rendered_attacks"
        )
        epoch_for_attacks = int(params.get("epoch", 0))

        # v16.2 — anti-empty modification-count weight (master-spec §2.4).
        # Default 0.15 is the locked v16 value; v15 yamls that omit the key
        # therefore opt into v16 reward shape, while callers who want exact
        # v15 numerics set the key to 0.0 explicitly.
        red_mod_count_weight: float = float(
            params.get("red_mod_count_weight", DEFAULT_RED_MOD_COUNT_WEIGHT)
        )

        # v17 DIVER — Jaccard diversity bonus + Blue-conditional gating.
        # Defaults preserve v16 behaviour: weight 0.0 means DIVER is skipped
        # entirely in the reward closure. The v17 yaml sets weight=0.5.
        red_diver_weight: float = float(params.get("red_diver_weight", 0.0))
        red_diver_clip: float = float(params.get("red_diver_clip", 1.0))
        red_diver_gate_threshold: float = float(
            params.get("red_diver_gate_threshold", 0.5)
        )
        # v19b GAPO — extract from params (mirrors DIVER pattern).  Defaults
        # ensure pre-v19b yamls stay bit-identical (weight=0.0 → no-op branch).
        gapo_frequency_penalty_weight: float = float(
            params.get("gapo_frequency_penalty_weight", 0.0)
        )
        gapo_frequency_window: int = int(params.get("gapo_frequency_window", 100))
        gapo_frequency_threshold: float = float(
            params.get("gapo_frequency_threshold", 0.4)
        )

        # v20 degenerate-image filter — penalty applied to Red's reward when
        # the rendered chart has zero/sparse data primitives. Default 0.0 →
        # inspection only (counts but no reward modification, no Blue skip).
        # v20 yaml sets penalty=0.3 to activate punitive mode.
        red_degenerate_penalty: float = float(params.get("red_degenerate_penalty", 0.0))
        red_degenerate_skip_blue: bool = bool(
            params.get("red_degenerate_skip_blue", True)
        )

        (
            reward_fn,
            parse_stats,
            per_completion_combos,
            per_completion_fields,
            per_completion_attacks,
        ) = _make_reward_fn(
            prompts_metadata=prompts_metadata,
            simplified=simplified,
            total_steps=max_steps,
            blue_server_url=blue_server_url,
            use_real_blue=use_real_blue,
            blue_server_timeout=blue_server_timeout,
            attacks_output_dir=attacks_output_dir,
            epoch=epoch_for_attacks,
            mod_count_weight=red_mod_count_weight,
            diver_weight=red_diver_weight,
            diver_clip=red_diver_clip,
            diver_gate_threshold=red_diver_gate_threshold,
            gapo_weight=gapo_frequency_penalty_weight,
            gapo_window=gapo_frequency_window,
            gapo_threshold=gapo_frequency_threshold,
            degenerate_penalty=red_degenerate_penalty,
            degenerate_skip_blue=red_degenerate_skip_blue,
            render_gate_strict=bool(params.get("red_render_gate_strict", False)),
            red_action_space=str(params.get("red_action_space", "freeform")),
        )
        print(f"v16.2 anti-empty: red_mod_count_weight={red_mod_count_weight:.3f}")
        if red_degenerate_penalty > 0.0:
            print(
                f"v20 degen-filter: penalty={red_degenerate_penalty:.3f}, "
                f"skip_blue={red_degenerate_skip_blue}"
            )
        else:
            print("v20 degen-filter: inspection-only (penalty=0.0)")
        if red_diver_weight > 0.0:
            print(
                f"v17 DIVER: weight={red_diver_weight:.3f}, "
                f"clip={red_diver_clip:.3f}, "
                f"gate_threshold={red_diver_gate_threshold:.3f}"
            )
        else:
            print("v17 DIVER: disabled (red_diver_weight=0.0, v16 compat)")
        mode_str = "simplified (2-dim)" if simplified else "full (5-dim)"
        real_blue_active = use_real_blue and bool(blue_server_url)
        blue_mode_str = "real Blue HTTP" if real_blue_active else "keyword heuristic"
        print(f"Reward function: {mode_str} | Blue confidence: {blue_mode_str}")

        # Wrap with per-step logging
        step_rewards_log: List[Dict[str, Any]] = []

        def logged_reward_fn(prompts, completions, **kwargs) -> List[float]:
            rewards = reward_fn(prompts, completions, **kwargs)
            mean_r = sum(rewards) / len(rewards) if rewards else 0.0
            step_rewards_log.append({"mean": mean_r, "n": len(rewards)})
            return rewards

        # --- Step 4: Initialize GRPOTrainer ---
        from trl import GRPOConfig, GRPOTrainer

        output_dir = str(Path(params["output_dir"]) / params["run_id"])

        # Bug I fix (2026-05-15): TRL GRPOConfig leaves learning_rate at a
        # near-zero default and applies a warmup schedule. With max_steps=1
        # the effective LR on step 1 was logged as 0 — gradients flowed
        # (grad_norm=0.1666, training_loss=0.0317 in pilot v6) but no weight
        # update happened (lora_delta=0.0 exactly). Set LR explicitly to match
        # the SFT cold-start (5e-5) and disable warmup so every step counts.
        #
        # v19a DAPO Clip-Higher: when params["dapo_epsilon"] /
        # params["dapo_epsilon_high"] are None (default), kwargs are omitted
        # so TRL applies its own defaults (symmetric clip eps=0.2).
        _dapo_extras: Dict[str, float] = {}
        _eps = params.get("dapo_epsilon")
        if _eps is not None:
            _dapo_extras["epsilon"] = float(_eps)
        _eps_h = params.get("dapo_epsilon_high")
        if _eps_h is not None:
            _dapo_extras["epsilon_high"] = float(_eps_h)

        grpo_cfg = GRPOConfig(
            output_dir=output_dir,
            max_steps=max_steps,
            num_generations=group_size,
            per_device_train_batch_size=int(
                params.get("per_device_train_batch_size", 1)
            ),
            gradient_accumulation_steps=int(
                params.get("gradient_accumulation_steps", 1)
            ),
            gradient_checkpointing=True,
            bf16=bool(params.get("bf16", True)),
            fp16=False,
            max_completion_length=int(params.get("grpo_max_completion_length", 256)),
            temperature=float(params.get("grpo_temperature", 1.0)),
            beta=float(params.get("grpo_beta", 0.04)),
            learning_rate=float(params.get("grpo_learning_rate", 5e-5)),
            warmup_ratio=float(params.get("grpo_warmup_ratio", 0.0)),
            report_to="none",
            logging_steps=1,
            save_strategy="no",
            remove_unused_columns=False,
            seed=int(params.get("seed", 42)),
            **_dapo_extras,
        )

        # Explicitly disable vLLM rollout — confirmed FAIL in smoke S4
        try:
            grpo_cfg.use_vllm = False
        except AttributeError:
            pass  # older TRL: no vLLM concept, defaults to HF generate

        # v18.1: route through NGRPOTrainer when any v18 flag enabled.
        # Vanilla GRPOTrainer when both flags False — bit-identical to
        # v17/v16/v15 behaviour.
        use_ngrpo = bool(params.get("use_ngrpo", False))
        use_spiral_rae = bool(params.get("use_spiral_rae", False))
        use_gopo = bool(params.get("use_gopo", False))
        if use_ngrpo or use_spiral_rae or use_gopo:
            from src.training.ngrpo_trainer import init_ngrpo_trainer

            # Auto-derive rae baseline path when caller left it empty.
            # v18.7: include seed in filename so multi-seed runs don't
            # overwrite each other's baselines.
            rae_baseline_path = params.get("rae_baseline_path", "") or ""
            if not rae_baseline_path and use_spiral_rae:
                _seed = int(params.get("seed", 42))
                rae_baseline_path = str(
                    Path(params["output_dir"]) / f"rae_baselines_seed{_seed}.json"
                )
            trainer = init_ngrpo_trainer(
                model=model,
                args=grpo_cfg,
                reward_funcs=[logged_reward_fn],
                train_dataset=dataset,
                tokenizer=tokenizer,
                use_ngrpo=use_ngrpo,
                ngrpo_r_max=float(params.get("ngrpo_r_max", 1.0)),
                use_spiral_rae=use_spiral_rae,
                rae_alpha=float(params.get("rae_alpha", 0.9)),
                rae_baseline_path=(rae_baseline_path or None),
                role_id="red",
                use_gopo=bool(params.get("use_gopo", False)),
            )
        else:
            # Try both GRPOTrainer init signatures (TRL 0.24.x vs future)
            trainer = None
            for init_kwargs in [
                {"processing_class": tokenizer},
                {"tokenizer": tokenizer},
            ]:
                try:
                    trainer = GRPOTrainer(
                        model=model,
                        args=grpo_cfg,
                        reward_funcs=[logged_reward_fn],
                        train_dataset=dataset,
                        **init_kwargs,
                    )
                    print(
                        f"GRPOTrainer initialized (param={list(init_kwargs.keys())[0]})"
                    )
                    break
                except TypeError as e:
                    print(
                        f"GRPOTrainer init failed with {list(init_kwargs.keys())[0]}: {e}"
                    )

            if trainer is None:
                raise RuntimeError(
                    "GRPOTrainer init failed with all parameter combinations"
                )

        # --- Step 5: Run GRPO training ---
        import time

        print(
            f"Starting GRPO training: max_steps={max_steps}, "
            f"group_size={group_size}, "
            f"max_completion_length={grpo_cfg.max_completion_length}"
        )
        t0 = time.time()

        # Snapshot LoRA params before training (for delta verification)
        lora_before = {
            n: p.detach().clone().cpu()
            for n, p in model.named_parameters()
            if "lora" in n.lower() and p.requires_grad
        }

        train_result = trainer.train()
        elapsed = time.time() - t0

        # Compute LoRA param delta to verify gradient flow
        lora_after = {
            n: p.detach().clone().cpu()
            for n, p in model.named_parameters()
            if "lora" in n.lower() and p.requires_grad
        }
        if lora_before and lora_after:
            deltas = []
            for n in lora_before:
                if n in lora_after:
                    d = (
                        (lora_after[n].float() - lora_before[n].float())
                        .abs()
                        .mean()
                        .item()
                    )
                    deltas.append(d)
            lora_delta = sum(deltas) / len(deltas) if deltas else 0.0
        else:
            lora_delta = 0.0

        print(f"GRPO completed: runtime={elapsed:.1f}s, LoRA delta={lora_delta:.6f}")

        # Compute final VRAM
        vram_peak_gb = 0.0
        if torch.cuda.is_available():
            vram_peak_gb = torch.cuda.max_memory_allocated() / 1e9

        # --- Step 6: Save LoRA adapter ---
        adapter_path = Path(output_dir) / "lora_adapter"
        adapter_path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_path))
        tokenizer.save_pretrained(str(adapter_path))
        print(f"GRPO LoRA adapter saved: {adapter_path}")

        # Parse stats summary
        total_parse = parse_stats["total"]
        parse_success_rate = (
            parse_stats["success"] / total_parse if total_parse > 0 else 0.0
        )
        reward_mean = (
            sum(s["mean"] for s in step_rewards_log) / len(step_rewards_log)
            if step_rewards_log
            else 0.0
        )

        # v18.1: NGRPO/RAE diagnostics (empty dict for vanilla GRPOTrainer).
        from src.training.lora_subprocess_worker_grpo_common import (
            extract_v18_diagnostics,
        )

        _v18_diag = extract_v18_diagnostics(trainer, role="red")

        # v15 Phase 1: assemble via GRPOWorkerResult dataclass so the JSON
        # round-trip is schema-checked (master spec §4 陷阱 2 — kills the
        # historical allowlist-drop antipattern).
        result_obj = GRPOWorkerResult(
            success=True,
            adapter_path=str(adapter_path),
            train_runtime=elapsed,
            lora_delta=lora_delta,
            vram_peak_gb=vram_peak_gb,
            model_name=model_name_used,
            num_prompts=len(prompts_with_metadata),
            max_steps=max_steps,
            group_size=group_size,
            reward_mode="simplified" if simplified else "full",
            reward_mean=round(reward_mean, 4),
            parse_success_rate=round(parse_success_rate, 4),
            parse_stats=parse_stats,
            step_rewards=step_rewards_log,
            # Metrics mirroring SFT worker result schema for trainer.py compat
            training_loss=float(getattr(train_result, "training_loss", 0.0)),
            grpo_beta=float(params.get("grpo_beta", 0.04)),
            # v14 upgrade: real Blue critique stats
            blue_mode=(
                "real" if (use_real_blue and bool(blue_server_url)) else "keyword"
            ),
            blue_real_critiques=parse_stats.get("blue_real", 0),
            blue_fallback_critiques=parse_stats.get("blue_fallback", 0),
            # Bug M: per-completion misleader-type combos for attractor
            # diagnostics (top1_share / combo_entropy / type_entropy
            # computed in trainer._run_grpo_epoch). One entry per completion,
            # same order as rewards. Empty list = parse failed or no
            # recognised types in mods.
            per_completion_combos=per_completion_combos,
            # Bug N: raw field-path strings per completion (1:1 with combos).
            # Used to audit NoveltyClassifier coverage and harvest unknown
            # fields for taxonomy expansion (see v14b dev-log).
            per_completion_fields=per_completion_fields,
            # v15 Phase 3: rendered attacks for Blue training pipeline.
            # Each entry: {completion_id, rendered_image_path, strategy_combo,
            # severity, completion_text}. 1:1 with per_completion_combos.
            per_completion_attacks=per_completion_attacks,
            # v16.2 anti-empty diagnostics — surfaced via the schema so the
            # trainer can log empty/single/multi distribution per epoch
            # without parsing every completion. weight is echoed so a
            # post-hoc reader knows whether the bonus was active.
            red_mod_count_weight=float(red_mod_count_weight),
            red_mod_count_empty=int(parse_stats.get("mod_count_empty", 0)),
            red_mod_count_single=int(parse_stats.get("mod_count_single", 0)),
            red_mod_count_multi=int(parse_stats.get("mod_count_multi", 0)),
            # v17 DIVER diagnostics — aggregated across all DIVER-enabled
            # group invocations within this finetune call. When weight=0.0
            # (disabled / v16 compat) all of these stay at the safe zero
            # defaults (the closure never increments the counters).
            red_diver_weight=float(red_diver_weight),
            red_diver_bonus_mean=(
                float(parse_stats.get("diver_bonus_sum", 0.0))
                / max(1, int(parse_stats.get("diver_n_steps_with_bonus", 0)))
                if int(parse_stats.get("diver_n_steps_with_bonus", 0)) > 0
                else 0.0
            ),
            red_diver_pairwise_jaccard_mean=(
                float(parse_stats.get("diver_pairwise_jaccard_sum", 0.0))
                / max(1, int(parse_stats.get("diver_n_steps_with_bonus", 0)))
                if int(parse_stats.get("diver_n_steps_with_bonus", 0)) > 0
                else 0.0
            ),
            red_diver_n_gated_in=int(parse_stats.get("diver_n_gated_in", 0)),
            red_diver_n_gated_out=int(parse_stats.get("diver_n_gated_out", 0)),
            # v20 degenerate-image filter diagnostics — counts persist even
            # when the filter is in inspection-only mode (penalty=0.0) so we
            # can post-hoc audit Red's chart-rendering health on any run.
            red_degenerate_penalty=float(red_degenerate_penalty),
            red_degenerate_skip_blue=bool(red_degenerate_skip_blue),
            red_degenerate_n_no_data=int(parse_stats.get("degenerate_n_no_data", 0)),
            red_degenerate_n_sparse_data=int(
                parse_stats.get("degenerate_n_sparse_data", 0)
            ),
            red_degenerate_n_normal=int(parse_stats.get("degenerate_n_normal", 0)),
            red_degenerate_n_check_failed=int(
                parse_stats.get("degenerate_n_check_failed", 0)
            ),
            red_degenerate_penalty_sum=float(
                parse_stats.get("degenerate_penalty_sum", 0.0)
            ),
            # v18.1 NGRPO + RAE diagnostics — populated when the trainer
            # routed through NGRPOTrainer.  Vanilla GRPOTrainer leaves all
            # of these at their schema defaults (False / 0.0 / None).
            **_v18_diag,
        )

    except Exception as e:
        import traceback

        result_obj = GRPOWorkerResult(
            success=False,
            error=str(e),
            traceback=traceback.format_exc(),
        )
        print(f"ERROR in GRPO worker: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)

    # Write result JSON via the dataclass — guarantees every declared field
    # is on disk, so the trainer-side from_dict() round-trip is lossless.
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(result_obj.to_dict(), f, indent=2)

    print(f"Result written to {result_path}")
    print(f"Success: {result_obj.success}")
    sys.exit(0 if result_obj.success else 1)


if __name__ == "__main__":
    main()
