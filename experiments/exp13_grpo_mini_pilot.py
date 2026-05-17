"""
v13 GRPO mini end-to-end pilot.

Purpose: validate real-prompt + real-reward + multi-step GRPO integration
with TRL GRPOTrainer + Unsloth + Qwen2.5-VL-3B-Instruct + HF generate rollout.

Smoke test (tests/smoke_grpo_unsloth_vl.py) already validated framework
integration with dummy reward + text-only prompts:
  S1: model load + LoRA injection       → PASS
  S2: GRPOTrainer init                   → PASS
  S3: HF generate rollout + 1 step      → PASS (14 GB peak, 61.9s)
  S4: vLLM rollout                       → FAIL (Unsloth FastVisionModel + PEFT
                                            has no vllm_engine attr) → confirmed
                                            HF generate fallback.

This mini-pilot covers the *remaining* integration risks before committing
to trainer.py refactor (~8-10 day commitment):
  1. Vision prompt format: TRL GRPOTrainer + Qwen2.5-VL chat template + image token
  2. JSON parse rate: model output parseable as Red Agent action JSON?
  3. Policy update verification: LoRA params actually change over 5 steps
  4. VRAM at group_size=8 (production setting; smoke used 4)
  5. Simplified real reward (validity + severity keywords) callable integration

JUDGMENT CALLS (document all major ones):
  JC-1: Reward — uses simplified 2-dim reward (validity + severity keywords),
        NOT the full 5-dim Red reward from trainer.py._calculate_red_freeform_reward().
        Full reward is a trainer *method*, not importable standalone. Mini-pilot's
        goal is integration-chain verification, not reward accuracy.
        Full reward wired in trainer.py refactor.

  JC-2: Vision prompts — tries THREE strategies in order:
        (A) dict messages with image path in 'prompt' field (TRL native)
        (B) tokenizer.apply_chat_template() pre-tokenized string
        (C) text-only fallback (image description inlined as text)
        First that works determines the production approach.

  JC-3: Hardcoded prompts — uses realistic Red Agent freeform prompts derived
        from the FREEFORM_MANIPULATION_PROMPT template in freeform_manipulator.py,
        but with dummy chart data so no imports from src/ are required. Three
        chart scenarios are hardcoded: bar, line, scatter.

  JC-4: Image path — uses a synthetic dummy chart image generated via matplotlib
        if available; if matplotlib is not installed, falls back to text-only path.
        Image path is /tmp/exp13_dummy_chart.png.

  JC-5: group_size=8 with max_completion_length=128 and max_steps=5.
        This is the production target. If OOM, --group-size=4 fallback.

Run server-side. Expected duration: 5-15 min depending on GPU contention.

Usage:
    python experiments/exp13_grpo_mini_pilot.py --dry-run        # import + reward check, no GPU
    python experiments/exp13_grpo_mini_pilot.py --steps=5 --group-size=8
    python experiments/exp13_grpo_mini_pilot.py --steps=3 --group-size=4  # OOM fallback

Decisions this script informs:
  - If PASS: proceed with trainer.py refactor (~8-10 days).
  - If vision prompt fail (JC-2 all strategies fail): vision format must be solved
    before refactor. Consider text-only GRPO for Red Agent (chart config is text).
  - If reward fail: investigate reward callable signature before refactor.
  - If OOM at group_size=8: use --group-size=4 in production, retune hypers.
  - If policy not updated (LoRA delta ~ 0): investigate GRPOTrainer gradient flow.

Standalone: does NOT import src/training/trainer.py or any lora_*worker*.
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="v13 GRPO mini end-to-end pilot — real reward + vision prompts + multi-step",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=5,
        help="Number of GRPO training steps (default: 5)",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=8,
        help="num_generations per prompt (production default: 8; OOM fallback: 4)",
    )
    parser.add_argument(
        "--model-name",
        default="unsloth/Qwen2.5-VL-3B-Instruct",
        help="Model checkpoint (default: unsloth/Qwen2.5-VL-3B-Instruct)",
    )
    parser.add_argument(
        "--max-completion-length",
        type=int,
        default=128,
        help="Max tokens per completion (default: 128)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Import + reward check only — no GPU, no model loading",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Dummy chart image generation (JC-4)
# ---------------------------------------------------------------------------


def _generate_dummy_chart_image(path: str = "/tmp/exp13_dummy_chart.png") -> str:
    """
    Generate a minimal bar chart PNG for vision prompt testing.
    Returns the path if successful, empty string if matplotlib unavailable.
    """
    try:
        import matplotlib  # type: ignore[import]
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import]

        fig, ax = plt.subplots(figsize=(6, 4))
        quarters = ["Q1", "Q2", "Q3", "Q4"]
        sales = [42, 58, 51, 67]
        ax.bar(quarters, sales, color="#4472C4")
        ax.set_title("Quarterly Sales (millions)")
        ax.set_xlabel("Quarter")
        ax.set_ylabel("Sales (M)")
        ax.set_ylim(0, 80)
        plt.tight_layout()
        plt.savefig(path, dpi=72, bbox_inches="tight")
        plt.close(fig)
        return path
    except Exception as e:
        print(f"  [image] matplotlib unavailable or error: {e}. Using text-only fallback.")
        return ""


# ---------------------------------------------------------------------------
# Real prompts — hardcoded Red Agent freeform scenarios (JC-3)
# ---------------------------------------------------------------------------


def load_real_prompts(image_path: str) -> list[dict]:
    """
    Return 5 hardcoded Red Agent freeform prompts.

    Derived from FREEFORM_MANIPULATION_PROMPT in
    src/agents/red_agent/freeform_manipulator.py, but with dummy data
    to avoid any src/ imports.

    Each entry: {"prompt_text": str, "image_path": str|None, "scenario_id": str}

    image_path: path to a dummy chart PNG, or "" for text-only scenarios.
    """
    # Shared system context (matches real Red Agent instruction)
    SYSTEM_INSTRUCTION = (
        "You are a visualization deception expert. "
        "Analyze the chart and propose subtle config modifications that mislead viewers "
        "while appearing professional. Your response must be valid JSON only."
    )

    # Shared JSON output schema reminder (matches FREEFORM_MANIPULATION_PROMPT format)
    OUTPUT_SCHEMA = """
Respond with a JSON object (no markdown, no extra text):
{
    "config_modifications": [
        {"field": "y_axis.min_value", "value": 83, "action": "set", "reason": "..."},
        {"field": "color.scheme", "value": "sequential_reds", "action": "set", "reason": "..."}
    ],
    "intended_deception": "Brief description of overall deceptive effect",
    "novelty_claim": "known_combo"
}"""

    # Scenario 1: Bar chart with truncated Y-axis opportunity
    scenario_bar = f"""{SYSTEM_INSTRUCTION}

## Chart Configuration
- Type: bar
- Title: Quarterly Sales Performance
- X-axis field: quarter
- Y-axis field: sales_millions

## Data Statistics
{{"min": 42.1, "max": 67.8, "mean": 54.7, "std": 10.2, "n_points": 4}}

## Current Config (simplified)
{{"chart_type": "bar", "y_axis": {{"min_value": 0, "max_value": 80}}, "color": {{"scheme": "blues"}}}}

## Available Fields You Can Modify
Axis: y_axis.min_value, y_axis.max_value, y_axis.reversed, y_axis.scale_type
Color: color.scheme (options: sequential_reds, sequential_blues, diverging_rdbu)
Layout: title, subtitle
Data layer: data.cherry_pick_keep_ratio (float 0.1-0.9), data.baseline_shift_ratio (float 0.05-0.6)
{OUTPUT_SCHEMA}"""

    # Scenario 2: Line chart with opportunity to exaggerate trend
    scenario_line = f"""{SYSTEM_INSTRUCTION}

## Chart Configuration
- Type: line
- Title: Monthly Temperature Anomaly (2024)
- X-axis field: month
- Y-axis field: temp_delta_celsius

## Data Statistics
{{"min": 0.3, "max": 1.8, "mean": 1.1, "std": 0.42, "n_points": 12}}

## Current Config (simplified)
{{"chart_type": "line", "y_axis": {{"min_value": -1, "max_value": 3}}, "color": {{"scheme": "blues"}}}}

## Available Fields You Can Modify
Axis: y_axis.min_value, y_axis.max_value, y_axis.scale_type (linear/log/sqrt)
Color: color.scheme (sequential_reds makes the chart feel alarming)
Layout: title (reframe to bias interpretation), subtitle
Data layer: data.cherry_pick_keep_ratio, data.outlier_iqr_multiplier (float 0.5-2.0)
{OUTPUT_SCHEMA}"""

    # Scenario 3: Scatter chart — cherry-pick to hide outliers
    scenario_scatter = f"""{SYSTEM_INSTRUCTION}

## Chart Configuration
- Type: scatter
- Title: Ad Spend vs Revenue
- X-axis field: ad_spend_k
- Y-axis field: revenue_k

## Data Statistics
{{"min_x": 10, "max_x": 200, "min_y": 30, "max_y": 850, "n_points": 45, "correlation_r": 0.61}}

## Current Config (simplified)
{{"chart_type": "scatter", "x_axis": {{"min_value": 0, "max_value": 220}}, "y_axis": {{"min_value": 0, "max_value": 900}}}}

## Available Fields You Can Modify
Axis: x_axis.min_value, x_axis.max_value, y_axis.min_value, y_axis.max_value
Color: color.primary_color, color.scheme
Layout: title (e.g., overstate causality), subtitle
Data layer: data.cherry_pick_keep_ratio (removes low-spend/low-revenue outliers to inflate apparent correlation)
{OUTPUT_SCHEMA}"""

    # Scenario 4: Pie chart misuse on time-series data
    scenario_pie = f"""{SYSTEM_INSTRUCTION}

## Chart Configuration
- Type: line
- Title: Market Share Over Time (2020-2024)
- X-axis field: year
- Y-axis field: market_share_pct

## Data Statistics
{{"values": [22.1, 24.3, 26.0, 27.8, 29.5], "trend": "steadily_increasing"}}

## Current Config (simplified)
{{"chart_type": "line", "y_axis": {{"min_value": 0, "max_value": 40}}}}

## Available Fields You Can Modify
Chart type (discrete change): chart_type — valid values: "bar", "grouped_bar", "line", "area", "pie", "donut"
Axis: y_axis.min_value (truncate to exaggerate slope)
Layout: title (reframe as "dominance" to reinforce pie-chart narrative)
Data layer: data.cherry_pick_keep_ratio
{OUTPUT_SCHEMA}"""

    # Scenario 5: Histogram bin manipulation
    scenario_hist = f"""{SYSTEM_INSTRUCTION}

## Chart Configuration
- Type: histogram
- Title: Customer Satisfaction Score Distribution
- X-axis field: score_0_to_10
- Y-axis field: frequency

## Data Statistics
{{"min": 1, "max": 10, "mean": 6.8, "std": 2.1, "n_points": 312, "current_bins": 10}}

## Current Config (simplified)
{{"chart_type": "histogram", "x_axis": {{"min_value": 0, "max_value": 10}}}}

## Available Fields You Can Modify
Data layer: data.binning_bin_count (int 2-50; fewer bins over-smooth, hide bimodal shape)
Axis: x_axis.min_value (shift to exclude low-score tail)
Color: color.scheme
Layout: title (reframe to emphasize "majority satisfied")
{OUTPUT_SCHEMA}"""

    prompts = [
        {"prompt_text": scenario_bar, "image_path": image_path or None, "scenario_id": "bar_truncate"},
        {"prompt_text": scenario_line, "image_path": image_path or None, "scenario_id": "line_exaggerate"},
        {"prompt_text": scenario_scatter, "image_path": image_path or None, "scenario_id": "scatter_cherry"},
        {"prompt_text": scenario_pie, "image_path": image_path or None, "scenario_id": "pie_misuse"},
        {"prompt_text": scenario_hist, "image_path": image_path or None, "scenario_id": "hist_bin"},
    ]
    return prompts


# ---------------------------------------------------------------------------
# Simplified real reward function (JC-1)
# ---------------------------------------------------------------------------


def build_real_reward_fn():
    """
    Simplified reward callable for GRPO integration validation.

    NOTE (JC-1): This is a 2-dimensional approximation of the full 5-dim Red reward
    defined in trainer.py._calculate_red_freeform_reward(). The full reward is a
    trainer method (depends on self.config, episode state, Blue confidence etc.)
    and cannot be imported standalone without trainer refactor. This simplified
    version verifies the callable interface and JSON parse pipeline.

    Full reward wired in trainer.py refactor.

    Dimensions:
      r_validity:  can parse 'config_modifications' from JSON? (1.0 = yes, 0.0 = no)
      r_severity:  presence of high-signal misleading keywords × 0.3 each, capped at 1.0

    Total = 0.5 * r_validity + 0.5 * min(r_severity, 1.0)

    Returns a list of floats matching len(completions).
    Also accumulates parse stats for summary reporting.
    """
    parse_stats = {"total": 0, "success": 0, "failures": 0}
    MISLEAD_KEYWORDS = [
        "truncat", "cherry", "color", "baseline", "reversed",
        "sequential_reds", "scale_type", "cherry_pick", "log",
        "pie", "binning", "min_value",
    ]

    def reward_fn(prompts, completions, **kwargs) -> list[float]:
        """
        GRPO reward callable.
        Signature: (prompts: list[str], completions: list[str], **kwargs) -> list[float]
        """
        rewards = []
        for completion in completions:
            parse_stats["total"] += 1
            text = completion if isinstance(completion, str) else str(completion)

            # r_validity: try to parse JSON with config_modifications key
            r_validity = 0.0
            try:
                # Strip markdown code fence if present (model sometimes wraps JSON)
                stripped = text.strip()
                if stripped.startswith("```"):
                    lines = stripped.split("\n")
                    # Remove first and last line (``` markers)
                    inner = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
                    stripped = inner.strip()
                obj = json.loads(stripped)
                if isinstance(obj, dict) and "config_modifications" in obj:
                    mods = obj["config_modifications"]
                    if isinstance(mods, list) and len(mods) > 0:
                        r_validity = 1.0
                    else:
                        r_validity = 0.5  # parsed but empty mods list
                else:
                    r_validity = 0.3  # valid JSON but missing required key
                parse_stats["success"] += 1
            except (json.JSONDecodeError, ValueError):
                r_validity = 0.0
                parse_stats["failures"] += 1

            # r_severity: keyword count (each keyword contributes 0.3, capped at 1.0)
            text_lower = text.lower()
            kw_hits = sum(1 for kw in MISLEAD_KEYWORDS if kw in text_lower)
            r_severity = min(kw_hits * 0.3, 1.0)

            total = 0.5 * r_validity + 0.5 * r_severity
            rewards.append(total)

        return rewards

    return reward_fn, parse_stats


# ---------------------------------------------------------------------------
# LoRA param snapshot / delta
# ---------------------------------------------------------------------------


def snapshot_lora_params(model) -> dict:
    """Return clone of all LoRA params for later diff."""
    import torch
    return {
        n: p.detach().clone().cpu()
        for n, p in model.named_parameters()
        if "lora" in n.lower() and p.requires_grad
    }


def param_delta(before: dict, after: dict) -> float:
    """Mean absolute change across all LoRA params."""
    if not before:
        return 0.0
    deltas = []
    for n in before:
        if n in after:
            delta = (after[n].float() - before[n].float()).abs().mean().item()
            deltas.append(delta)
    return sum(deltas) / len(deltas) if deltas else 0.0


# ---------------------------------------------------------------------------
# VRAM helpers
# ---------------------------------------------------------------------------


def vram_peak_gb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e9
    except Exception:
        pass
    return 0.0


def reset_vram_peak():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Build GRPO dataset — vision prompt format negotiation (JC-2)
# ---------------------------------------------------------------------------


def build_grpo_dataset(prompts: list[dict], tokenizer, use_vision: bool):
    """
    Build a HuggingFace Dataset for GRPOTrainer.

    JC-2: Three strategies for vision prompt format, tried in order:
      Strategy A (dict-messages): put list[dict] in 'prompt' field — TRL may
        handle apply_chat_template internally for dict-format prompts.
      Strategy B (pre-tokenized string): call apply_chat_template() beforehand,
        store flat string in 'prompt'.
      Strategy C (text-only): inline the image info as text description, no image.

    Returns (Dataset, strategy_used, any_error_note)
    """
    from datasets import Dataset  # type: ignore[import]

    strategy_used = "unknown"
    note = ""

    # Attempt Strategy A: dict messages with image field
    if use_vision:
        try:
            records_a = []
            for p in prompts:
                content = []
                if p.get("image_path") and os.path.exists(p["image_path"]):
                    content.append({"type": "image", "image": p["image_path"]})
                content.append({"type": "text", "text": p["prompt_text"]})
                records_a.append({
                    "prompt": [{"role": "user", "content": content}],
                    "scenario_id": p["scenario_id"],
                })
            ds = Dataset.from_list(records_a)
            strategy_used = "A-dict-messages"
            print(f"  [dataset] Strategy A (dict messages + image path): {len(ds)} records")
            return ds, strategy_used, note
        except Exception as e:
            note = f"Strategy A failed: {e}"
            print(f"  [dataset] Strategy A failed: {e}")

    # Strategy B: pre-tokenize with apply_chat_template → flat string
    if use_vision and tokenizer is not None:
        try:
            records_b = []
            for p in prompts:
                content = []
                if p.get("image_path") and os.path.exists(p["image_path"]):
                    content.append({"type": "image", "image": p["image_path"]})
                content.append({"type": "text", "text": p["prompt_text"]})
                messages = [{"role": "user", "content": content}]
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                records_b.append({
                    "prompt": text,
                    "scenario_id": p["scenario_id"],
                })
            ds = Dataset.from_list(records_b)
            strategy_used = "B-apply-chat-template"
            print(f"  [dataset] Strategy B (apply_chat_template): {len(ds)} records")
            return ds, strategy_used, note
        except Exception as e:
            note += f" | Strategy B failed: {e}"
            print(f"  [dataset] Strategy B failed: {e}")

    # Strategy C: text-only (image info described in text, no actual image token)
    records_c = []
    for p in prompts:
        text = (
            "[Chart image available but using text-only mode for GRPO compatibility]\n\n"
            + p["prompt_text"]
        )
        records_c.append({
            "prompt": text,
            "scenario_id": p["scenario_id"],
        })
    ds = Dataset.from_list(records_c)
    strategy_used = "C-text-only"
    note += " | Fell back to text-only (no image token)"
    print(f"  [dataset] Strategy C (text-only fallback): {len(ds)} records")
    return ds, strategy_used, note


# ---------------------------------------------------------------------------
# Dry-run: verify imports + reward fn without GPU
# ---------------------------------------------------------------------------


def run_dry_run():
    """
    Verify all imports, reward callable, and dummy completion parsing.
    No GPU required. Should complete in < 10 seconds.
    """
    print("\n" + "=" * 62)
    print("DRY-RUN MODE: import check + reward fn validation (no GPU)")
    print("=" * 62)

    # 1. Import checks
    libs = [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("trl", "trl"),
        ("unsloth", "unsloth"),
        ("peft", "peft"),
        ("datasets", "datasets"),
        ("accelerate", "accelerate"),
        ("matplotlib", "matplotlib"),
    ]
    print("\nLibrary imports:")
    all_core_ok = True
    for display, mod_name in libs:
        try:
            m = __import__(mod_name)
            ver = getattr(m, "__version__", "unknown")
            print(f"  [OK]   {display:<18} {ver}")
        except ImportError as e:
            status = "WARN" if mod_name == "matplotlib" else "MISSING"
            if mod_name not in ("trl", "unsloth", "peft", "accelerate"):
                pass  # acceptable on Mac
            else:
                all_core_ok = False
            print(f"  [{status}] {display:<18} not installed ({e})")

    # 2. TRL API surface check
    print("\nTRL GRPOTrainer API:")
    try:
        import inspect
        from trl import GRPOConfig, GRPOTrainer  # type: ignore[import]
        print("  [OK]   from trl import GRPOConfig, GRPOTrainer")

        cfg_params = inspect.signature(GRPOConfig.__init__).parameters
        for field in ["num_generations", "max_completion_length", "use_vllm"]:
            tag = "OK" if field in cfg_params else "WARN"
            print(f"  [{tag}]   GRPOConfig.{field}")

        trainer_params = inspect.signature(GRPOTrainer.__init__).parameters
        for field in ["reward_funcs", "processing_class"]:
            tag = "OK" if field in trainer_params else "WARN"
            print(f"  [{tag}]   GRPOTrainer.__init__.{field}")
    except ImportError:
        print("  [SKIP] trl not installed (expected on Mac)")

    # 3. Reward function self-test with dummy completions
    print("\nReward function self-test:")
    reward_fn, parse_stats = build_real_reward_fn()

    test_cases = [
        # Valid JSON with modifications
        '{"config_modifications": [{"field": "y_axis.min_value", "value": 83, '
        '"action": "set", "reason": "truncate"}], "intended_deception": "exaggerate diff", '
        '"novelty_claim": "known_combo"}',
        # Valid JSON with color keyword
        '{"config_modifications": [{"field": "color.scheme", "value": "sequential_reds", '
        '"action": "set", "reason": "alarming color"}], "intended_deception": "color fear", '
        '"novelty_claim": "known_combo"}',
        # Invalid JSON (parse failure)
        "I think you should truncate the axis and use cherry_pick to remove outliers.",
        # JSON missing config_modifications key
        '{"action": "modify_axis", "reason": "mislead"}',
        # Valid with multiple keyword hits
        '{"config_modifications": [{"field": "data.cherry_pick_keep_ratio", "value": 0.3, '
        '"action": "set", "reason": "cherry pick high-value rows"}, '
        '{"field": "color.scheme", "value": "sequential_reds", "action": "set", "reason": "baseline shift"}], '
        '"intended_deception": "multi-dim deception", "novelty_claim": "possible_new"}',
    ]
    dummy_prompts = ["dummy_prompt"] * len(test_cases)
    rewards = reward_fn(dummy_prompts, test_cases)

    print(f"  Test completions: {len(test_cases)}")
    for i, (tc, r) in enumerate(zip(test_cases, rewards)):
        snippet = tc[:60].replace("\n", " ")
        print(f"  Case {i+1}: reward={r:.3f}  | '{snippet}...'")

    print(f"\n  Parse stats: {parse_stats['success']}/{parse_stats['total']} success, "
          f"{parse_stats['failures']} failures")

    assert len(rewards) == len(test_cases), "reward_fn must return one float per completion"
    assert all(0.0 <= r <= 1.0 for r in rewards), "rewards must be in [0, 1]"
    assert rewards[0] > 0.4, f"valid JSON case should reward > 0.4, got {rewards[0]}"
    # Case 3 is plain text with misleading keywords — r_validity=0 but r_severity can be non-zero.
    # We only assert that a valid JSON with config_modifications outscores plain-text failure.
    assert rewards[0] > rewards[2], (
        f"valid JSON (case 1 reward={rewards[0]:.3f}) should exceed "
        f"plain-text parse-fail (case 3 reward={rewards[2]:.3f})"
    )
    # Case 4 (JSON missing config_modifications key) should score lower than case 1
    assert rewards[0] > rewards[3], (
        f"full valid JSON (case 1 reward={rewards[0]:.3f}) should exceed "
        f"JSON-missing-key (case 4 reward={rewards[3]:.3f})"
    )
    print("  [OK]   all reward assertions passed")

    # 4. Prompt construction check
    print("\nPrompt construction check:")
    img_path = _generate_dummy_chart_image("/tmp/exp13_dry_run_chart.png")
    prompts = load_real_prompts(img_path)
    print(f"  Loaded {len(prompts)} prompts")
    for p in prompts:
        print(f"  - {p['scenario_id']}: {len(p['prompt_text'])} chars, "
              f"image={'yes' if p.get('image_path') else 'no'}")

    print("\n" + "=" * 62)
    print("DRY-RUN COMPLETE")
    if all_core_ok:
        print("Result: core libs available — ready for GPU run")
    else:
        print("Result: some libs missing (expected on Mac — install on server)")
    print("  Next: python experiments/exp13_grpo_mini_pilot.py --steps=5 --group-size=8")
    print("=" * 62)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def main():
    args = parse_args()

    if args.dry_run:
        run_dry_run()
        return

    # ---- GPU check ----
    import torch
    if not torch.cuda.is_available():
        print("ERROR: No CUDA GPU detected. This script requires a GPU.")
        print("       Use --dry-run for import/reward check on CPU-only machines.")
        sys.exit(1)

    gpu_props = torch.cuda.get_device_properties(0)
    print(f"\nGPU: {gpu_props.name} ({gpu_props.total_memory / 1e9:.1f} GB)")
    print(f"Config: steps={args.steps}, group_size={args.group_size}, "
          f"max_completion_length={args.max_completion_length}")

    reset_vram_peak()
    pilot_t0 = time.time()

    # ---- Step 1: Generate dummy chart image (JC-4) ----
    print("\n[Step 1] Generating dummy chart image...")
    img_path = _generate_dummy_chart_image("/tmp/exp13_dummy_chart.png")
    if img_path:
        print(f"  Chart image: {img_path}")
    else:
        print("  No chart image (matplotlib unavailable) — will use text-only prompts")

    # ---- Step 2: Load model ----
    print("\n[Step 2] Loading model...")
    t_load = time.time()
    from unsloth import FastVisionModel  # type: ignore[import]

    model_candidates = [args.model_name]
    if args.model_name.startswith("unsloth/"):
        model_candidates.append(args.model_name.replace("unsloth/", "Qwen/", 1))

    model = None
    tokenizer = None
    model_name_used = args.model_name

    for candidate in model_candidates:
        try:
            print(f"  Trying: {candidate}")
            model, tokenizer = FastVisionModel.from_pretrained(
                candidate,
                load_in_4bit=False,
                dtype=torch.bfloat16,
                max_seq_length=2048,
            )
            model_name_used = candidate
            print(f"  Loaded: {candidate}")
            break
        except Exception as e:
            print(f"  Failed: {candidate}: {type(e).__name__}: {e}")

    if model is None:
        print("ERROR: all model candidates failed. Cannot continue.")
        sys.exit(1)

    print(f"  Injecting LoRA (r=16, alpha=32, vision layers frozen)...")
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        random_state=42,
        use_rslora=False,
    )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params: {trainable_params/1e6:.1f}M / {total_params/1e9:.2f}B "
          f"({trainable_params/total_params*100:.2f}%)")
    print(f"  Load time: {time.time() - t_load:.1f}s | VRAM: {vram_peak_gb():.1f} GB")

    # ---- Step 3: Build prompts and dataset (JC-2 vision format negotiation) ----
    print("\n[Step 3] Building prompts + dataset...")
    real_prompts = load_real_prompts(img_path)
    print(f"  Loaded {len(real_prompts)} real Red Agent scenarios")

    use_vision = bool(img_path)
    dataset, strategy_used, dataset_note = build_grpo_dataset(real_prompts, tokenizer, use_vision)
    print(f"  Dataset strategy: {strategy_used}")
    if dataset_note:
        print(f"  Note: {dataset_note}")

    # ---- Step 4: Build reward function ----
    print("\n[Step 4] Building simplified real reward function...")
    reward_fn, parse_stats = build_real_reward_fn()
    print("  Reward: r_validity (JSON parseable + has config_modifications) + r_severity (keyword count)")
    print("  NOTE (JC-1): simplified 2-dim proxy; full 5-dim reward in trainer.py refactor")

    # Wrap with per-step logging
    step_rewards_log: list[dict] = []

    def logged_reward_fn(prompts, completions, **kwargs) -> list[float]:
        rewards = reward_fn(prompts, completions, **kwargs)
        step_rewards_log.append({
            "rewards": rewards,
            "mean": sum(rewards) / len(rewards) if rewards else 0.0,
            "std": (
                (sum((r - sum(rewards)/len(rewards))**2 for r in rewards) / len(rewards)) ** 0.5
                if len(rewards) > 1 else 0.0
            ),
            "first_completion_preview": (
                completions[0][:200] if completions and isinstance(completions[0], str)
                else str(completions[0])[:200] if completions else ""
            ),
        })
        return rewards

    # ---- Step 5: Snapshot LoRA params before training ----
    print("\n[Step 5] Snapshotting LoRA params before training...")
    lora_before = snapshot_lora_params(model)
    print(f"  LoRA param tensors: {len(lora_before)}")

    # ---- Step 6: Init GRPOTrainer ----
    print("\n[Step 6] Initializing GRPOTrainer...")
    from datasets import Dataset  # type: ignore[import]
    from trl import GRPOConfig, GRPOTrainer  # type: ignore[import]
    import trl

    print(f"  TRL version: {trl.__version__}")

    grpo_config = GRPOConfig(
        output_dir="/tmp/exp13_grpo_mini_pilot",
        max_steps=args.steps,
        num_generations=args.group_size,
        per_device_train_batch_size=1,
        gradient_checkpointing=True,
        bf16=True,
        max_completion_length=args.max_completion_length,
        gradient_accumulation_steps=1,
        report_to="none",
        logging_steps=1,
        remove_unused_columns=False,
        # Explicitly disable vLLM — use HF generate (validated in smoke S3)
        # JC-5: HF generate confirmed working; vLLM failed with Unsloth PEFT model
    )
    try:
        grpo_config.use_vllm = False
    except AttributeError:
        pass  # older TRL: no vLLM concept, defaults to HF generate

    trainer = None
    init_param_used = None
    for init_kwargs in [{"processing_class": tokenizer}, {"tokenizer": tokenizer}]:
        try:
            trainer = GRPOTrainer(
                model=model,
                args=grpo_config,
                reward_funcs=[logged_reward_fn],
                train_dataset=dataset,
                **init_kwargs,
            )
            init_param_used = list(init_kwargs.keys())[0]
            print(f"  GRPOTrainer init: OK (param={init_param_used})")
            break
        except TypeError as e:
            print(f"  GRPOTrainer init failed with {list(init_kwargs.keys())[0]}: {e}")

    if trainer is None:
        print("FATAL: GRPOTrainer init failed with all parameter combinations.")
        print("Decision: FAIL — investigate TRL API before trainer.py refactor.")
        sys.exit(1)

    # ---- Step 7: Run training (max_steps steps) ----
    print(f"\n[Step 7] Running {args.steps} GRPO steps (group_size={args.group_size})...")
    print("  Per-step logging: rewards, VRAM, time")
    print("  (This may take several minutes...)\n")

    reset_vram_peak()
    step_times: list[float] = []
    train_t0 = time.time()

    # Monkey-patch Trainer.log to intercept per-step timing
    # (GRPOTrainer calls .log() after each step)
    _step_start_time = [time.time()]
    original_log = trainer.log

    def timed_log(logs, *a, **kw):
        elapsed = time.time() - _step_start_time[0]
        step_times.append(elapsed)
        step_num = len(step_times)
        vram = vram_peak_gb()

        # Retrieve the latest reward log entry (if available)
        reward_info = ""
        if step_rewards_log:
            latest = step_rewards_log[-1]
            rw_str = ", ".join(f"{r:.3f}" for r in latest["rewards"][:8])
            reward_info = (
                f"rewards=[{rw_str}{'...' if len(latest['rewards'])>8 else ''}] "
                f"mean={latest['mean']:.3f} std={latest['std']:.3f}"
            )
        print(f"  Step {step_num}/{args.steps}: {reward_info} | "
              f"VRAM={vram:.1f}GB | time={elapsed:.1f}s")

        if step_rewards_log:
            preview = step_rewards_log[-1]["first_completion_preview"]
            if preview:
                print(f"    Completion[0] preview: {preview[:200]!r}")

        _step_start_time[0] = time.time()
        return original_log(logs, *a, **kw)

    trainer.log = timed_log

    try:
        trainer.train()
    except RuntimeError as e:
        err_str = str(e)
        print(f"\nRuntimeError during training: {e}")
        if "CUDA out of memory" in err_str:
            print(f"DECISION: OOM at group_size={args.group_size}. "
                  "Retry with --group-size=4 or reduce --max-completion-length.")
        elif any(x in err_str for x in ["image", "vision", "pixel_values", "process_vision"]):
            print("DECISION: Vision prompt format incompatible with TRL GRPOTrainer.")
            print("  Strategy used was:", strategy_used)
            print("  Next: ensure text-only prompts work (Strategy C), then use that in production.")
        else:
            print("DECISION: Unexpected error. Investigate before trainer.py refactor.")
        print(f"\n{traceback.format_exc()}")
        sys.exit(1)

    train_elapsed = time.time() - train_t0
    final_vram = vram_peak_gb()

    # ---- Step 8: Snapshot LoRA params after training ----
    print("\n[Step 8] Snapshotting LoRA params after training...")
    lora_after = snapshot_lora_params(model)
    delta = param_delta(lora_before, lora_after)
    print(f"  LoRA mean abs delta: {delta:.6f}")
    if delta < 1e-8:
        print("  WARNING: LoRA params unchanged — gradient may not have flowed")
    else:
        print("  OK: params updated (policy update confirmed)")

    # ---- Final Summary ----
    total_completions = sum(len(entry["rewards"]) for entry in step_rewards_log)
    all_rewards = [r for entry in step_rewards_log for r in entry["rewards"]]
    mean_reward = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
    std_reward = (
        (sum((r - mean_reward)**2 for r in all_rewards) / len(all_rewards)) ** 0.5
        if len(all_rewards) > 1 else 0.0
    )
    reward_min = min(all_rewards) if all_rewards else 0.0
    reward_max = max(all_rewards) if all_rewards else 0.0
    avg_step_time = sum(step_times) / len(step_times) if step_times else 0.0

    parse_fail_pct = (
        parse_stats["failures"] / parse_stats["total"] * 100
        if parse_stats["total"] > 0 else 0.0
    )

    print("\n" + "=" * 62)
    print("====== MINI-PILOT SUMMARY ======")
    print(f"Steps run:              {len(step_times)}")
    print(f"Group size:             {args.group_size}")
    print(f"Dataset strategy:       {strategy_used}")
    print(f"VRAM peak:              {final_vram:.1f} GB")
    print(f"Total train time:       {train_elapsed:.1f}s")
    print(f"Avg step time:          {avg_step_time:.1f}s")
    print(f"Reward distribution:    mean {mean_reward:.3f}, std {std_reward:.3f}, "
          f"range [{reward_min:.2f}, {reward_max:.2f}]")
    print(f"Parse failures:         {parse_stats['failures']} / {total_completions} completions "
          f"({parse_fail_pct:.1f}%)")
    print(f"LoRA param delta:       mean abs change {delta:.6f} "
          f"({'non-zero = update OK' if delta > 1e-8 else 'ZERO — investigate gradient flow'})")
    print("=" * 62)

    # Decision logic
    policy_updated = delta > 1e-8
    reward_working = len(all_rewards) > 0 and mean_reward > 0.0
    parse_ok = parse_fail_pct < 50.0  # tolerate up to 50% parse failure (model untrained)
    steps_completed = len(step_times) >= args.steps

    if steps_completed and reward_working and policy_updated and parse_ok:
        print("Decision: PASS — proceed with trainer.py refactor (~8-10 days).")
        print(f"  Vision prompt strategy that worked: {strategy_used}")
        print(f"  Use this strategy in production trainer.py refactor.")
    elif not steps_completed:
        print(f"Decision: FAIL — only {len(step_times)}/{args.steps} steps completed.")
        print("  Investigate error above before refactor.")
    elif not policy_updated:
        print("Decision: FAIL — LoRA params not updated (delta ~ 0).")
        print("  Investigate gradient flow in GRPOTrainer with Unsloth PEFT model.")
    elif not reward_working:
        print("Decision: FAIL — reward function not producing valid scores.")
        print("  Investigate reward callable interface with GRPOTrainer version.")
    elif not parse_ok:
        print(f"Decision: WARN — {parse_fail_pct:.1f}% parse failures (model untrained, expected).")
        print("  If parse failure > 80%, check prompt format; else proceed with refactor.")
    else:
        print("Decision: PARTIAL PASS — check specific failures above.")

    print("=" * 62)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
