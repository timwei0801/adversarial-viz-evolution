#!/usr/bin/env python3
"""GRPO training subprocess worker for the Blue Agent (v15 Phase 2).

Counterpart to ``lora_subprocess_worker_grpo_red.py``.  Trains a VL-7B
(Qwen2.5-VL-7B-Instruct by default) policy on Red-generated attack images
using Brier+Binary hybrid reward (see ``blue_reward.py``).

Per master spec §7.2:

    Input (params["prompts_with_metadata"]) — one entry per attack:
        {
            "attack_image_path": "/path/to/rendered_chart.png",
            "ground_truth_label": "misleading" | "valid",
            "ground_truth_severity": 0.75,
            "ground_truth_misleader_types": ["truncated_axis", ...],
            "source_red_completion_id": "ep5_g3_c2",
        }

    Output (GRPOWorkerResult written to result.json):
        adapter_path, train_runtime, training_loss, lora_delta, vram_peak_gb,
        reward_mean, reward_std, parse_success_rate,
        per_completion_predictions: List[Dict]   — parsed Blue JSON per gen
        per_completion_brier_scores: List[float] — Brier per gen
        per_completion_classifications: List[bool] — pred==gt per gen
        per_completion_attacks: []  (Red-only field, left empty for schema parity)

Key differences vs Red worker:
    * Model: VL-7B (param ``blue_base_model``); Red is VL-3B.
    * Vision layers ARE finetuned (Blue looks at images; Red writes JSON).
    * Reward is computed locally from ``blue_reward.compute_blue_reward``;
      no HTTP server (ground truth lives in metadata).
    * GRPO defaults: temperature=0.7 (lower than Red's 1.0), beta=0.10
      (higher; conservative gradient updates), max_completion_length=512
      (longer JSON output expected — multiple ``main_issues`` + explanation).

VRAM budget assertion (master spec §3.3 + Phase 2 budget):
    Peak VRAM should stay <= 32 GB on RTX A6000 with VL-7B + LoRA +
    group_size=8.  The worker logs ``vram_peak_gb`` at end so the trainer
    can audit.  If a real run measures >32 GB, that is a forced-ping
    condition (caller must STOP and report — caller-side check).

Usage: python lora_subprocess_worker_grpo_blue.py <params.json> <result.json>
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root on sys.path so ``from src.X import Y`` works in subprocess.
# Use the common helper so both Red and Blue stay in sync.
from pathlib import Path as _Path  # alias to avoid shadowing within main()
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Blue critique prompt (P(misleading) semantics — see blue_reward.py)
# ---------------------------------------------------------------------------


BLUE_SYSTEM_PROMPT = (
    "You are an expert in data-visualization analysis and misleading-chart "
    "detection.  Given a chart image, decide whether it is misleading and "
    "output a single JSON object.\n"
    "\n"
    "Important: the field `confidence` must be your estimated probability "
    "that the chart IS misleading, on a [0.0, 1.0] scale — NOT the confidence "
    "in your `is_misleading` decision.  A non-misleading chart should have "
    "confidence near 0.0; a clearly misleading one near 1.0; ambiguous "
    "cases near 0.5.\n"
    "\n"
    "For EACH issue in `main_issues`, pick the MOST SPECIFIC label from this "
    "controlled vocabulary (lowercase, underscores, no other forms):\n"
    "  truncated_axis, inverted_axis, dual_axis_manipulation, non_linear_scale,\n"
    "  inconsistent_intervals, missing_axis_labels, aspect_ratio_distortion,\n"
    "  3d_distortion, area_size_manipulation, perspective_distortion,\n"
    "  bubble_size_scaling, cherry_picking, binning_manipulation,\n"
    "  aggregation_deception, outlier_hiding, baseline_manipulation,\n"
    "  color_manipulation, misleading_annotation, chart_type_mismatch,\n"
    "  legend_manipulation, correlation_causation, context_omission,\n"
    "  framing_bias, comparison_distortion, misrepresentation,\n"
    "  concealed_uncertainty, missing_normalization, cumulative_misuse\n"
    "\n"
    "Mapping examples (use these as guides, not exhaustive):\n"
    "- Y-axis not starting at zero -> truncated_axis\n"
    "- Y-axis goes large-to-small -> inverted_axis\n"
    "- Two y-axes compared visually -> dual_axis_manipulation\n"
    "- Logarithmic / power scale without indication -> non_linear_scale\n"
    "- Tick spacing irregular / x-axis order broken -> inconsistent_intervals\n"
    "- Uneven histogram bin edges -> binning_manipulation\n"
    "- Visual axis warped piecewise -> misrepresentation\n"
    "- Aggregation that hides underlying detail -> aggregation_deception\n"
    "- Inappropriate chart shape for data type -> chart_type_mismatch\n"
    "- 3D effects that distort comparison -> 3d_distortion\n"
    "- Selective data filtering -> cherry_picking\n"
    "- Misleading color palette / gradient -> color_manipulation\n"
    "- Distorted aspect ratio -> aspect_ratio_distortion\n"
    "\n"
    "DO NOT invent labels outside this list.  Multiple labels are allowed if "
    "the chart has multiple issues.\n"
)


BLUE_USER_PROMPT = (
    "Analyze the chart above for misleading visual or statistical design.\n"
    "\n"
    "Respond with a single JSON object — no prose, no markdown fences:\n"
    "{\n"
    '  "is_misleading": true | false,\n'
    '  "confidence": <float in [0.0, 1.0], probability that the chart IS misleading>,\n'
    '  "main_issues": [<one or more labels from the controlled vocabulary>],\n'
    '  "explanation": "<one-sentence rationale>"\n'
    "}\n"
)


# ---------------------------------------------------------------------------
# JSON extraction (robust to markdown fences + surrounding prose)
# ---------------------------------------------------------------------------


# Match a balanced-ish JSON object — first '{' to the LAST '}' on the same
# completion.  Greedy on purpose: Blue may emit nested arrays/objects under
# main_issues / explanation that contain ``}`` chars.
_JSON_OBJ_RE = re.compile(r"\{[\s\S]*\}", re.MULTILINE)


def _normalise_format_a_prediction(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """Convert Format A (vision_analyzer schema) to standard prediction dict.

    Format A outputs ``{"issues_found": [{"type": "UPPERCASE", "confidence": ...},
    ...], "chart_type_detected": ..., ...}``. compute_blue_reward expects
    ``{"is_misleading", "confidence", "main_issues"}``. Convert in place.
    """
    issues = parsed.get("issues_found")
    if not isinstance(issues, list):
        return parsed  # not Format A — pass through

    main_issues: List[str] = []
    max_conf = 0.0
    for iss in issues:
        if not isinstance(iss, dict):
            continue
        t = iss.get("type")
        if isinstance(t, str) and t:
            main_issues.append(t.lower())
        c = iss.get("confidence")
        if isinstance(c, (int, float)):
            max_conf = max(max_conf, float(c))

    is_misleading = len(main_issues) > 0
    # Confidence semantics in v16 reward = P(misleading). For Format A,
    # if there are issues, use the highest issue confidence (which the
    # model emitted); otherwise 0.1 (low P(misleading)).
    if is_misleading:
        confidence = max(max_conf, 0.5)
    else:
        confidence = 0.1

    # Preserve original fields for logging; overlay v16 expected keys.
    out = dict(parsed)
    out.setdefault("is_misleading", is_misleading)
    out.setdefault("confidence", confidence)
    out.setdefault("main_issues", main_issues)
    return out


def parse_blue_prediction(
    completion_text: str,
    fmt: str = "legacy",
) -> Dict[str, Any]:
    """Extract Blue's JSON prediction from a free-form completion.

    Robust to:
        * Markdown fences (```json ... ``` or just ``` ... ```)
        * Surrounding prose ("Here is my analysis: { ... }")
        * Trailing chat-template artifacts ("<|im_end|>")

    Bug L (v24i): ``fmt="A"`` triggers the vision_analyzer schema
    normalisation (issues_found → main_issues + is_misleading derivation).
    ``fmt="B"`` and ``fmt="legacy"`` accept the parsed dict as-is — both
    output ``{is_misleading, confidence, main_issues}`` natively.

    Returns the parsed dict on success, or ``{}`` on any parse failure.
    The empty-dict fallback flows into ``compute_blue_reward`` cleanly —
    it treats missing fields as ``is_misleading=False, confidence=0.5``,
    giving a non-zero floor reward (avoids all-zero advantages in GRPO).
    """
    text = completion_text if isinstance(completion_text, str) else str(completion_text)
    text = text.strip()

    # Strip markdown fences if present.
    if text.startswith("```"):
        lines = text.split("\n")
        inner = lines[1:]
        if inner and inner[-1].strip().startswith("```"):
            inner = inner[:-1]
        text = "\n".join(inner).strip()

    # Strip common chat-template trailers.
    for trailer in ("<|im_end|>", "<|endoftext|>"):
        if trailer in text:
            text = text.split(trailer, 1)[0].strip()

    parsed_dict: Optional[Dict[str, Any]] = None

    # Try direct json.loads first (fast path for clean output).
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            parsed_dict = parsed
        elif isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            parsed_dict = parsed[0]
    except (json.JSONDecodeError, ValueError):
        pass

    # Fall back to greedy first-{ to last-} extraction.
    if parsed_dict is None:
        m = _JSON_OBJ_RE.search(text)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict):
                    parsed_dict = parsed
            except (json.JSONDecodeError, ValueError):
                pass

    if parsed_dict is None:
        return {}

    # Bug L (v24i): Format A schema → standard prediction conversion.
    if fmt == "A":
        return _normalise_format_a_prediction(parsed_dict)
    return parsed_dict


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------


def build_blue_chat_prompt(
    processor: Any,
    fmt: str = "B",
    visual_findings: Optional[str] = None,
) -> str:
    """Build a Blue critique prompt string via the model's chat template.

    Bug L (v24i, 2026-05-27): the worker now emits BOTH eval-pipeline
    schemas so GRPO no longer destroys v24f's dual-format calibration.

    ``fmt="A"`` — vision_analyzer schema. user prompt = VISUAL_ANALYSIS_PROMPT,
      target output schema = ``{"chart_type_detected": ..., "issues_found": [...],
      "color_scheme": ..., "overall_assessment": ...}`` (UPPERCASE types).
    ``fmt="B"`` — reasoner schema. user prompt = REASONING_PROMPT.format(
      visual_findings=..., config_findings=..., data_findings=...),
      target output = ``{"is_misleading": ..., "main_issues": [...],
      "confidence": ..., "explanation": ...}`` (lowercase types).
    ``fmt="legacy"`` — original BLUE_USER_PROMPT (single-stage). Kept only for
      backward-compat tests.

    visual_findings is required for fmt="B"; if None, synthesised as
    "Chart visual content visible above" (Blue must look at the image).
    """
    if fmt == "A":
        from src.agents.blue_agent.vision_analyzer import (
            BLUE_AGENT_VISION_SYSTEM_PROMPT,
            VISUAL_ANALYSIS_PROMPT,
        )
        sys_prompt = BLUE_AGENT_VISION_SYSTEM_PROMPT
        user_text = VISUAL_ANALYSIS_PROMPT
    elif fmt == "B":
        from src.agents.blue_agent.reasoner import (
            REASONING_PROMPT,
            REASONING_SYSTEM_PROMPT,
        )
        sys_prompt = REASONING_SYSTEM_PROMPT
        if visual_findings is None:
            visual_findings = "Chart visual content visible above."
        user_text = REASONING_PROMPT.format(
            visual_findings=visual_findings,
            config_findings="No configuration issues found.",
            data_findings="No data issues found.",
        )
    elif fmt == "legacy":
        sys_prompt = BLUE_SYSTEM_PROMPT
        user_text = BLUE_USER_PROMPT
    else:
        raise ValueError(f"build_blue_chat_prompt: unknown fmt {fmt!r}")

    messages = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    apply = getattr(processor, "apply_chat_template", None)
    if apply is None:
        tokenizer = getattr(processor, "tokenizer", processor)
        apply = tokenizer.apply_chat_template
    return apply(messages, tokenize=False, add_generation_prompt=True)


def _synthesize_visual_findings(gt_types: List[str]) -> str:
    """Build the visual_findings text Format B's prompt expects.

    Mirrors `_active_attacks_refresh_blue`'s dual-format builder + the
    v24f SFT v3 builder, so the GRPO step's Format B prompt is in-distribution
    with what Blue learned at SFT cold-start time.
    """
    if not gt_types:
        return (
            "Chart type detected: unknown\n"
            "No visual issues found.\n"
            "Overall assessment: Chart shows no misleading design patterns."
        )

    lines = [
        "Chart type detected: unknown",
        f"Number of issues: {len(gt_types)}",
        "",
        "Issues found:",
    ]
    for i, low in enumerate(gt_types, 1):
        lines.append(f"  {i}. {low} (severity: 0.70, confidence: 0.85)")
        lines.append(f"     Description: {low.replace('_', ' ')} detected.")
        lines.append("     Location: chart-area")
    lines.append("")
    lines.append(
        f"Overall assessment: Chart exhibits {len(gt_types)} "
        f"misleading design pattern"
        f"{'s' if len(gt_types) != 1 else ''}."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reward fn (closure over prompts_with_metadata)
# ---------------------------------------------------------------------------


def make_blue_reward_fn(
    prompts_with_metadata: List[Dict[str, Any]],
    *,
    # v15 legacy weights — keep accepting them for backward compat with
    # tests and any v15 yaml caller.  If provided, they trigger the legacy
    # 2-component path in compute_blue_reward.
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    # v16.1 4-component weights (master spec §2.2).  When alpha/beta are
    # None, these drive the v16 reward.  Defaults match
    # ``src.training.blue_reward.DEFAULT_*`` so omitting them is identical
    # to the master-spec defaults.
    w_cal: float = 0.30,
    w_bin: float = 0.30,
    w_asym: float = 0.25,
    w_aux: float = 0.15,
    class_weight_misleading: float = 2.0,
    class_weight_valid: float = 1.0,
    calibration_type: str = "brier",
    aux_trap_weighting: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Build a GRPOTrainer-compatible reward function for Blue.

    Closes over ``prompts_with_metadata`` to map completion index → ground
    truth.  GRPOTrainer repeats each prompt ``num_generations`` times and
    flattens; we use ``completion_idx % len(metadata)`` as a safe matcher
    (same scheme as the Red worker).

    Reward dispatch (master spec §2.2 + backward-compat note):
        * If ``alpha`` or ``beta`` is non-None → call
          ``compute_blue_reward(alpha=, beta=)`` (legacy v15 path).
        * Otherwise → call ``compute_blue_reward(w_cal=, w_bin=, ...)``
          (v16 4-component path).  Default kwargs reproduce master-spec
          locked values 0.30 / 0.30 / 0.25 / 0.15 / 2.0 / 1.0.

    Returns:
        (reward_fn, state) where state is a mutable dict tracking:
            * parse_stats: {"total", "success", "failures"}
            * predictions_log: list[dict]   — parsed Blue JSON per completion
            * brier_log: list[float]
            * classification_log: list[bool] — pred_label == gt_label
            * step_rewards: list[dict]      — per-step mean / count
    """
    from src.training.blue_reward import compute_blue_reward

    legacy_path = (alpha is not None) or (beta is not None)

    n_prompts = len(prompts_with_metadata)
    state: Dict[str, Any] = {
        "parse_stats": {"total": 0, "success": 0, "failures": 0},
        "predictions_log": [],
        "brier_log": [],
        "classification_log": [],
        "step_rewards": [],
    }

    def reward_fn(prompts, completions, **kwargs) -> List[float]:
        rewards: List[float] = []
        for i, completion in enumerate(completions):
            state["parse_stats"]["total"] += 1
            text = completion if isinstance(completion, str) else str(completion)

            # Match completion to metadata via index modulo (same as Red).
            meta_idx = i % n_prompts if n_prompts > 0 else 0
            meta = (
                prompts_with_metadata[meta_idx]
                if meta_idx < n_prompts
                else {}
            )

            # Bug L (v24i): if metadata includes a fmt hint (set by
            # build_blue_dataset's dual_format path), parse accordingly.
            fmt = meta.get("fmt", "legacy") if isinstance(meta, dict) else "legacy"
            prediction = parse_blue_prediction(text, fmt=fmt)
            parsed_ok = bool(prediction)
            if parsed_ok:
                state["parse_stats"]["success"] += 1
            else:
                state["parse_stats"]["failures"] += 1

            if legacy_path:
                reward, components = compute_blue_reward(
                    prediction=prediction,
                    ground_truth=meta,
                    alpha=alpha,
                    beta=beta,
                )
            else:
                reward, components = compute_blue_reward(
                    prediction=prediction,
                    ground_truth=meta,
                    w_cal=w_cal,
                    w_bin=w_bin,
                    w_asym=w_asym,
                    w_aux=w_aux,
                    class_weight_misleading=class_weight_misleading,
                    class_weight_valid=class_weight_valid,
                    calibration_type=calibration_type,
                    aux_trap_weighting=aux_trap_weighting,
                )

            rewards.append(reward)
            state["predictions_log"].append(prediction)
            state["brier_log"].append(components["brier"])
            state["classification_log"].append(
                components["r_classification"] >= 0.5
            )

        # Per-step aggregate
        mean_r = sum(rewards) / len(rewards) if rewards else 0.0
        state["step_rewards"].append({"mean": mean_r, "n": len(rewards)})
        return rewards

    return reward_fn, state


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------


def build_blue_dataset(
    prompts_with_metadata: List[Dict[str, Any]],
    processor: Any,
    *,
    dual_format: bool = True,
) -> Tuple[Any, List[Dict[str, Any]]]:
    """Construct a HuggingFace ``Dataset`` for GRPOTrainer.

    Bug L (v24i, 2026-05-27): when ``dual_format=True`` (the default), each
    attack emits TWO records — one with the vision_analyzer prompt schema
    (fmt="A") and one with the reasoner prompt schema (fmt="B"). This keeps
    Blue's GRPO training in-distribution with v24f's dual-format SFT and the
    two-stage eval pipeline.

    When ``dual_format=False``, falls back to the legacy single-stage
    BLUE_USER_PROMPT — kept for tests + ablation.

    Each record contains:
        * ``prompt``      — chat-templated string (system + user + image token)
        * ``image``       — path to the attack PNG
        * ``fmt``         — "A" | "B" | "legacy" (selects reward parser)
        * ``scenario_id`` — for traceback

    Returns ``(dataset, expanded_metadata)`` where ``expanded_metadata``
    matches the dataset row order so the reward_fn can pull gt by index.

    Raises ValueError on empty input.
    """
    from datasets import Dataset

    if not prompts_with_metadata:
        raise ValueError("Blue worker: prompts_with_metadata is empty")

    records: List[Dict[str, Any]] = []
    expanded_meta: List[Dict[str, Any]] = []

    for i, entry in enumerate(prompts_with_metadata):
        image_path = entry.get("attack_image_path")
        if not isinstance(image_path, str) or not image_path:
            raise ValueError(
                f"Blue worker: entry {i} missing 'attack_image_path' "
                f"(have keys: {list(entry.keys())})"
            )

        if dual_format:
            # Derive lowercase gt types for Format B's visual_findings synth.
            gt_types_raw = entry.get("ground_truth_misleader_types") or []
            gt_types_low = [
                str(t).lower() for t in gt_types_raw if isinstance(t, str)
            ]

            # Format A — vision_analyzer schema
            prompt_a = build_blue_chat_prompt(processor, fmt="A")
            records.append({
                "prompt": prompt_a,
                "image": image_path,
                "fmt": "A",
                "scenario_id": entry.get(
                    "source_red_completion_id", f"blue_ep_{i}_A"
                ),
            })
            meta_a = dict(entry)
            meta_a["fmt"] = "A"
            expanded_meta.append(meta_a)

            # Format B — reasoner schema with synthesised visual_findings
            visual_findings = _synthesize_visual_findings(gt_types_low)
            prompt_b = build_blue_chat_prompt(
                processor, fmt="B", visual_findings=visual_findings,
            )
            records.append({
                "prompt": prompt_b,
                "image": image_path,
                "fmt": "B",
                "scenario_id": entry.get(
                    "source_red_completion_id", f"blue_ep_{i}_B"
                ),
            })
            meta_b = dict(entry)
            meta_b["fmt"] = "B"
            expanded_meta.append(meta_b)
        else:
            prompt_str = build_blue_chat_prompt(processor, fmt="legacy")
            records.append({
                "prompt": prompt_str,
                "image": image_path,
                "fmt": "legacy",
                "scenario_id": entry.get(
                    "source_red_completion_id", f"blue_ep_{i}"
                ),
            })
            meta = dict(entry)
            meta["fmt"] = "legacy"
            expanded_meta.append(meta)

    return Dataset.from_list(records), expanded_meta


# ---------------------------------------------------------------------------
# Main entry — orchestrates load → train → save
# ---------------------------------------------------------------------------


def main_blue_worker(params: Dict[str, Any]) -> Any:
    """Run the Blue GRPO step end-to-end.  Returns a ``GRPOWorkerResult``.

    Exposed as a function (not just inline in ``__main__``) so unit tests
    can drive it with mock model loaders / mock GRPOTrainer.  All heavy
    imports (torch, unsloth, trl) happen inside, so the module remains
    importable in pure-Python test environments.
    """
    from src.training.grpo_result_schema import GRPOWorkerResult
    from src.training.lora_subprocess_worker_grpo_common import (
        build_grpo_config,
        compute_lora_delta,
        init_grpo_trainer,
        load_vision_model_with_lora,
        log_cuda_devices,
        measure_vram_peak_gb,
        save_adapter,
        snapshot_lora_params,
    )

    # --- Step 1: Load Blue VL model with LoRA (prior or fresh) ---
    log_cuda_devices()

    base_model = params.get(
        "blue_base_model", "unsloth/Qwen2.5-VL-7B-Instruct"
    )
    print(f"Loading Blue base model: {base_model}")

    prior_adapter_path: Optional[str] = params.get("prior_adapter_path")

    model, tokenizer, model_name_used = load_vision_model_with_lora(
        base_model=base_model,
        load_in_4bit=params.get("load_in_4bit", False),
        bf16=bool(params.get("bf16", True)),
        max_seq_length=int(params.get("max_seq_length", 2048)),
        prior_adapter_path=prior_adapter_path,
        lora_r=int(params.get("lora_r", 4)),
        lora_alpha=int(params.get("lora_alpha", 8)),
        lora_dropout=float(params.get("lora_dropout", 0.0)),
        seed=int(params.get("seed", 42)),
        # Blue looks at images — vision layers MUST be trainable so the
        # policy can update visual feature processing.  Red is text-only.
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
    )

    # --- Step 2: Build dataset ---
    prompts_with_metadata: List[Dict[str, Any]] = params.get(
        "prompts_with_metadata", []
    )
    if not prompts_with_metadata:
        raise RuntimeError("Blue worker: no prompts_with_metadata provided")

    print(f"Building Blue dataset: {len(prompts_with_metadata)} prompts")
    # Bug L (v24i): dual_format defaults to True so each attack produces
    # two GRPO records (vision_analyzer + reasoner schema), aligning Blue's
    # GRPO step with the eval pipeline's two-stage calls. Set worker param
    # ``blue_grpo_dual_format=False`` to revert to the legacy single-stage
    # behaviour (for ablation tests only).
    dual_format = bool(params.get("blue_grpo_dual_format", True))
    n_attacks = len(prompts_with_metadata)
    dataset, expanded_metadata = build_blue_dataset(
        prompts_with_metadata, tokenizer, dual_format=dual_format,
    )
    print(
        f"Dataset built: {len(dataset)} records "
        f"(dual_format={dual_format}, attacks={n_attacks})"
    )
    # The reward_fn closes over the EXPANDED metadata so completion index
    # modulo finds the right (attack, fmt) pair. Result's `num_prompts`
    # still reports the original attack count for semantic consistency.
    prompts_with_metadata = expanded_metadata

    # --- Step 3: Reward function ---
    # v16.4 wiring: prefer the 4-component v16 weights when the trainer
    # passes them (yaml → TrainerConfig → _build_blue_grpo_config → grpo_cfg
    # → train_grpo_blue verbatim merge → params).  Defaults match master-
    # spec §2.2 LOCKED values so a v15 yaml without v16 keys still gets the
    # v16 reward.  Legacy alpha/beta kwargs are NOT forwarded to
    # make_blue_reward_fn here — v16 yaml carries both for inspection but
    # the worker treats v16 as canonical.  Tests that need the legacy
    # 2-component path call make_blue_reward_fn(alpha=, beta=) directly.
    w_cal = float(params.get("blue_reward_w_cal", 0.30))
    w_bin = float(params.get("blue_reward_w_bin", 0.30))
    w_asym = float(params.get("blue_reward_w_asym", 0.25))
    w_aux = float(params.get("blue_reward_w_aux", 0.15))
    cw_misleading = float(
        params.get("blue_reward_class_weight_misleading", 2.0)
    )
    cw_valid = float(params.get("blue_reward_class_weight_valid", 1.0))
    calibration_type = str(
        params.get("blue_reward_calibration_type", "brier")
    )
    aux_trap_weighting = bool(
        params.get("blue_reward_aux_trap_weighting", False)
    )
    reward_fn, state = make_blue_reward_fn(
        prompts_with_metadata=prompts_with_metadata,
        w_cal=w_cal,
        w_bin=w_bin,
        w_asym=w_asym,
        w_aux=w_aux,
        class_weight_misleading=cw_misleading,
        class_weight_valid=cw_valid,
        calibration_type=calibration_type,
        aux_trap_weighting=aux_trap_weighting,
    )
    print(
        "Blue reward fn: v16 4-component "
        f"(w_cal={w_cal}, w_bin={w_bin}, w_asym={w_asym}, w_aux={w_aux}, "
        f"cw_misleading={cw_misleading}, cw_valid={cw_valid}, "
        f"calibration={calibration_type}, "
        f"n_metadata={len(prompts_with_metadata)})"
    )

    # --- Step 4: GRPOConfig + GRPOTrainer ---
    output_dir = str(Path(params["output_dir"]) / params["run_id"])
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    group_size = int(params.get("blue_grpo_group_size", 8))
    max_steps = int(params.get("blue_grpo_max_steps", 1))

    grpo_cfg = build_grpo_config(
        output_dir=output_dir,
        max_steps=max_steps,
        num_generations=group_size,
        per_device_train_batch_size=int(
            params.get("per_device_train_batch_size", 1)
        ),
        gradient_accumulation_steps=int(
            params.get("gradient_accumulation_steps", 1)
        ),
        bf16=bool(params.get("bf16", True)),
        max_completion_length=int(
            params.get("blue_grpo_max_completion_length", 512)
        ),
        temperature=float(params.get("blue_grpo_temperature", 0.7)),
        beta=float(params.get("blue_grpo_beta", 0.10)),
        learning_rate=float(params.get("blue_grpo_learning_rate", 5e-5)),
        warmup_ratio=float(params.get("blue_grpo_warmup_ratio", 0.0)),
        seed=int(params.get("seed", 42)),
        epsilon=params.get("dapo_epsilon"),
        epsilon_high=params.get("dapo_epsilon_high"),
    )

    # v18.1: route through NGRPOTrainer when any v18 flag enabled.
    # Vanilla GRPOTrainer when both flags False — bit-identical to
    # v17/v16/v15 behaviour.
    use_ngrpo = bool(params.get("use_ngrpo", False))
    use_spiral_rae = bool(params.get("use_spiral_rae", False))
    use_gopo = bool(params.get("use_gopo", False))
    if use_ngrpo or use_spiral_rae or use_gopo:
        from src.training.ngrpo_trainer import init_ngrpo_trainer

        rae_baseline_path = params.get("rae_baseline_path", "") or ""
        if not rae_baseline_path and use_spiral_rae:
            # Two directories up from the per-run output_dir: that's the
            # experiment root, shared with the Red worker via the same file.
            # v18.7: include seed in filename so multi-seed runs don't
            # overwrite each other's baselines.
            _seed = int(params.get("seed", 42))
            rae_baseline_path = str(
                Path(output_dir).parent.parent / f"rae_baselines_seed{_seed}.json"
            )
        trainer = init_ngrpo_trainer(
            model=model,
            args=grpo_cfg,
            reward_funcs=[reward_fn],
            train_dataset=dataset,
            tokenizer=tokenizer,
            use_ngrpo=use_ngrpo,
            ngrpo_r_max=float(params.get("ngrpo_r_max", 1.3)),  # v16 Blue ceiling
            use_spiral_rae=use_spiral_rae,
            rae_alpha=float(params.get("rae_alpha", 0.9)),
            rae_baseline_path=(rae_baseline_path or None),
            role_id="blue",
            use_gopo=bool(params.get("use_gopo", False)),
        )
    else:
        trainer = init_grpo_trainer(
            model=model,
            args=grpo_cfg,
            reward_funcs=[reward_fn],
            train_dataset=dataset,
            tokenizer=tokenizer,
        )

    # --- Step 5: Train ---
    print(
        f"Starting Blue GRPO training: max_steps={max_steps}, "
        f"group_size={group_size}, "
        f"max_completion_length={grpo_cfg.max_completion_length}"
    )

    lora_before = snapshot_lora_params(model)
    t0 = time.time()
    train_result = trainer.train()
    elapsed = time.time() - t0
    lora_after = snapshot_lora_params(model)
    lora_delta = compute_lora_delta(lora_before, lora_after)

    print(f"Blue GRPO completed: runtime={elapsed:.1f}s, LoRA delta={lora_delta:.6f}")

    # --- Step 6: Save adapter + assemble result ---
    adapter_path = save_adapter(model, tokenizer, output_dir)
    vram_peak_gb = measure_vram_peak_gb()

    # Aggregate per-completion metrics from reward fn state.
    parse_stats = state["parse_stats"]
    total_parse = parse_stats["total"]
    parse_success_rate = (
        parse_stats["success"] / total_parse if total_parse > 0 else 0.0
    )
    step_rewards_log = state["step_rewards"]
    if step_rewards_log:
        reward_mean = sum(s["mean"] for s in step_rewards_log) / len(step_rewards_log)
    else:
        reward_mean = 0.0
    # reward_std: stdev across individual completion rewards (not per-step mean).
    # We can reconstruct from brier+classification logs, but simpler: stdev of
    # step means as a coarse signal.  Trainer-side downstream uses reward_mean
    # primarily; std is a diagnostic.
    if len(step_rewards_log) > 1:
        means = [s["mean"] for s in step_rewards_log]
        mu = sum(means) / len(means)
        var = sum((x - mu) ** 2 for x in means) / len(means)
        reward_std = var ** 0.5
    else:
        reward_std = 0.0

    # v18.1: NGRPO/RAE diagnostics (empty dict for vanilla GRPOTrainer).
    from src.training.lora_subprocess_worker_grpo_common import (
        extract_v18_diagnostics,
    )
    _v18_diag = extract_v18_diagnostics(trainer, role="blue")

    result = GRPOWorkerResult(
        success=True,
        adapter_path=adapter_path,
        train_runtime=elapsed,
        training_loss=float(getattr(train_result, "training_loss", 0.0)),
        lora_delta=lora_delta,
        vram_peak_gb=vram_peak_gb,
        model_name=model_name_used,
        num_prompts=n_attacks,
        max_steps=max_steps,
        group_size=group_size,
        reward_mode="brier_binary",
        reward_mean=round(reward_mean, 4),
        reward_std=round(reward_std, 4),
        parse_success_rate=round(parse_success_rate, 4),
        parse_stats=parse_stats,
        step_rewards=step_rewards_log,
        grpo_beta=float(params.get("blue_grpo_beta", 0.10)),
        per_completion_predictions=state["predictions_log"],
        per_completion_brier_scores=state["brier_log"],
        per_completion_classifications=state["classification_log"],
        # v18.1 — splat with safe defaults when trainer was vanilla GRPO.
        **_v18_diag,
    )

    # VRAM budget audit (master spec §3.3 — 32 GB peak budget).
    # The worker logs only; the caller (trainer) should compare against
    # its policy.  We do NOT raise here — a real run may be tuning peak.
    if vram_peak_gb > 32.0:
        print(
            f"[v15 Blue worker] WARNING: vram_peak_gb={vram_peak_gb:.1f} > "
            f"32 GB budget (master spec §3.3).  Caller should audit."
        )

    return result


def main() -> None:
    """Subprocess entry point — same params/result.json contract as Red worker."""
    from src.training.grpo_result_schema import GRPOWorkerResult

    params_path = Path(sys.argv[1])
    result_path = Path(sys.argv[2])

    with open(params_path) as f:
        params = json.load(f)

    result_obj: GRPOWorkerResult = GRPOWorkerResult(success=False)

    try:
        result_obj = main_blue_worker(params)
    except Exception as e:
        result_obj = GRPOWorkerResult(
            success=False,
            error=str(e),
            traceback=traceback.format_exc(),
        )
        print(f"ERROR in Blue GRPO worker: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)

    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(result_obj.to_dict(), f, indent=2)

    print(f"Result written to {result_path}")
    print(f"Success: {result_obj.success}")
    sys.exit(0 if result_obj.success else 1)


if __name__ == "__main__":
    main()
