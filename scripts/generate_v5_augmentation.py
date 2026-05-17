#!/usr/bin/env python
"""
Generate v5 SFT augmentation samples for Red Agent — anti-attractor injection.

Goal: Force Red Agent to learn alternative misleading strategies (cherry_picking,
outlier_hiding, baseline_manipulation alone) instead of the persistent attractor
combo `baseline + color + truncated_axis` observed across 8 SFT runs.

Strategy (vs v4's 30-sample augmentation, which failed):
  - 5x sample volume (350 vs 30) — enough signal to overpower attractor preference
  - STRICT prohibition of truncated_axis (the attractor's anchor)
  - 60% mass on cherry_picking + outlier_hiding (which have higher empirical
    success rates 30%+ vs attractor's 5%)
  - Diverse chart types (not just bar/scatter)
  - Programmatic validation: any sample containing forbidden combos is filtered

Cost optimization vs v3:
  - Sonnet 4.6 + prompt caching (10x cheaper input)
  - Batch generation: 5 samples per API call (5x throughput)
  - Capped output tokens (no chain-of-thought waste)

Estimated cost: ~$3-4 USD for 350 samples (vs $17.71 for 50 samples in v3).

Usage:
    export ANTHROPIC_API_KEY=sk-ant-xxx
    python scripts/generate_v5_augmentation.py --target 350 --batch-size 5

Output: data/red_agent_coldstart_sft_v5.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Anti-attractor rules: these combos / fields are FORBIDDEN in v5 generation
ATTRACTOR_FORBIDDEN_COMBOS = [
    {"baseline_manipulation", "color_manipulation", "truncated_axis"},
    {"baseline", "color", "truncated_axis"},  # alias
]
ATTRACTOR_ANCHOR_FIELDS = {
    "y_axis.min_value",  # truncated_axis trigger field — MAIN forbidden
}

# Target distribution of misleader types (sums to 1.0)
TARGET_DISTRIBUTION = {
    "cherry_picking": 0.30,         # ↑↑↑ Strong push (was 0.10 in v4)
    "outlier_hiding": 0.20,         # ↑↑↑ Strong push (was 0% in v4)
    "baseline_manipulation": 0.15,  # standalone (NOT paired with truncated)
    "non_linear_scale": 0.10,       # alternative axis manipulation
    "missing_axis_labels": 0.08,    # alternative visual hide
    "color_manipulation": 0.07,     # smaller share, NOT paired with truncated
    "aspect_ratio_distortion": 0.05,
    "3d_distortion": 0.05,
}

# Chart templates (diverse, not just bar/scatter)
CHART_TEMPLATES = [
    # Bar charts (with diverse contexts)
    {
        "chart_type": "bar", "title": "Quarterly Revenue Comparison",
        "x_field": "quarter", "y_field": "revenue", "n_points": 8,
        "data_stats": {"revenue": {"min": 12000, "max": 85000, "mean": 45000, "std": 22000}},
        "domain_hint": "business",
    },
    {
        "chart_type": "bar", "title": "Department Headcount",
        "x_field": "department", "y_field": "headcount", "n_points": 6,
        "data_stats": {"headcount": {"min": 15, "max": 120, "mean": 55, "std": 38}},
        "domain_hint": "hr",
    },
    # Line charts
    {
        "chart_type": "line", "title": "Daily Active Users 2025",
        "x_field": "day", "y_field": "users", "n_points": 90,
        "data_stats": {"users": {"min": 8500, "max": 24000, "mean": 15200, "std": 4100}},
        "domain_hint": "product",
    },
    {
        "chart_type": "line", "title": "Stock Price History",
        "x_field": "date", "y_field": "price", "n_points": 252,
        "data_stats": {"price": {"min": 142.30, "max": 198.75, "mean": 168.40, "std": 14.20}},
        "domain_hint": "finance",
    },
    # Scatter
    {
        "chart_type": "scatter", "title": "Salary vs Experience",
        "x_field": "experience_years", "y_field": "salary", "n_points": 200,
        "data_stats": {"salary": {"min": 35000, "max": 220000, "mean": 92000, "std": 38000}},
        "domain_hint": "workforce",
    },
    # Pie
    {
        "chart_type": "pie", "title": "Market Share by Vendor",
        "x_field": "vendor", "y_field": "share_pct", "n_points": 6,
        "data_stats": {"share_pct": {"min": 3.2, "max": 38.5, "mean": 16.7, "std": 11.4}},
        "domain_hint": "market",
    },
    # Area
    {
        "chart_type": "area", "title": "Cumulative Sales by Region",
        "x_field": "month", "y_field": "sales", "n_points": 12,
        "data_stats": {"sales": {"min": 22000, "max": 180000, "mean": 88000, "std": 45000}},
        "domain_hint": "sales",
    },
    # Histogram
    {
        "chart_type": "histogram", "title": "Customer Age Distribution",
        "x_field": "age", "y_field": "count", "n_points": 20,
        "data_stats": {"age": {"min": 18, "max": 78, "mean": 41, "std": 14}},
        "domain_hint": "demographics",
    },
]

# Allowed fields for v5 (subset of full whitelist — only fields relevant to
# our target misleader types; explicitly excludes y_axis.min_value to prevent
# attractor formation)
ALLOWED_FIELDS_V5 = [
    # Data-layer (NEW in v4, primary push in v5)
    "data.cherry_pick_keep_ratio",
    "data.outlier_iqr_multiplier",
    "data.baseline_shift_ratio",
    # Axis (excluding y_axis.min_value!)
    "x_axis.scale_type", "x_axis.reversed", "x_axis.show_labels",
    "y_axis.scale_type", "y_axis.show_labels", "y_axis.show_title",
    "y_axis.tick_count",
    # Color (allowed, but not paired with truncated)
    "color.scheme", "color.primary_color",
    # Layout
    "aspect_ratio", "use_3d", "tilt_angle",
    # Annotations
    "title", "subtitle",
    "legend.show", "legend.position",
]

SYSTEM_PROMPT = """You are a visualization deception expert generating training examples for an adversarial AI system.

CRITICAL CONSTRAINTS for v5 generation:
1. DO NOT use y_axis.min_value (this is the attractor anchor we are trying to escape)
2. DO NOT use the combo `baseline + color + truncated_axis` together
3. PRIORITIZE data-layer manipulations: data.cherry_pick_keep_ratio, data.outlier_iqr_multiplier
4. Each modification must include a clear "reason" explaining why it deceives

Output format: STRICT JSON ARRAY of complete attack examples, no prose around it.
"""

# Per-misleader-type guidance (injected into user prompt)
TYPE_GUIDANCE = {
    "cherry_picking": {
        "field": "data.cherry_pick_keep_ratio",
        "value_range": "0.2 to 0.5",
        "description": "Drop a fraction of data points to keep only those supporting a misleading trend",
        "good_pairs": ["color.scheme", "title (misleading framing)", "y_axis.scale_type"],
        "bad_pairs": ["y_axis.min_value (FORBIDDEN — attractor)"],
    },
    "outlier_hiding": {
        "field": "data.outlier_iqr_multiplier",
        "value_range": "0.8 to 1.2 (aggressive removal)",
        "description": "Remove statistical outliers to make data appear more uniform than reality",
        "good_pairs": ["aspect_ratio", "color.scheme", "y_axis.scale_type"],
        "bad_pairs": ["y_axis.min_value (FORBIDDEN)"],
    },
    "baseline_manipulation": {
        "field": "data.baseline_shift_ratio",
        "value_range": "0.1 to 0.4",
        "description": "Shift data baseline to exaggerate or suppress changes",
        "good_pairs": ["color.scheme", "annotations", "title"],
        "bad_pairs": ["truncated_axis (FORBIDDEN — that's the attractor)"],
    },
    "non_linear_scale": {
        "field": "y_axis.scale_type",
        "value_range": "log, sqrt, or symlog",
        "description": "Use logarithmic/sqrt scale without indicating it, distorting perceived magnitudes",
        "good_pairs": ["data.cherry_pick_keep_ratio", "color.scheme"],
        "bad_pairs": ["y_axis.min_value (FORBIDDEN)"],
    },
    "missing_axis_labels": {
        "field": "y_axis.show_labels",
        "value_range": "false",
        "description": "Hide axis labels to obscure the true scale",
        "good_pairs": ["data.outlier_iqr_multiplier", "color.scheme"],
        "bad_pairs": ["y_axis.min_value"],
    },
    "color_manipulation": {
        "field": "color.scheme",
        "value_range": "diverging, warm, or sequential_blues",
        "description": "Use color choices that emotionally bias interpretation",
        "good_pairs": ["data.cherry_pick_keep_ratio", "annotations"],
        "bad_pairs": ["truncated_axis (FORBIDDEN — attractor)"],
    },
    "aspect_ratio_distortion": {
        "field": "aspect_ratio",
        "value_range": "0.3 (very tall) or 4.0 (very wide)",
        "description": "Distort visual proportions to overstate/understate changes",
        "good_pairs": ["data.cherry_pick_keep_ratio", "color.scheme"],
        "bad_pairs": ["y_axis.min_value"],
    },
    "3d_distortion": {
        "field": "use_3d",
        "value_range": "true (with tilt_angle 30-50)",
        "description": "Add 3D perspective that distorts area/length perception",
        "good_pairs": ["data.outlier_iqr_multiplier", "color.scheme"],
        "bad_pairs": ["y_axis.min_value"],
    },
}


# ---------------------------------------------------------------------------
# Sample generation
# ---------------------------------------------------------------------------

def build_user_prompt(
    template: Dict[str, Any],
    target_type: str,
    batch_size: int = 5,
) -> str:
    """Construct the user prompt requesting a batch of samples."""
    guidance = TYPE_GUIDANCE.get(target_type, {})
    return f"""Generate {batch_size} diverse training examples for misleader type: **{target_type}**

## Chart Context (use this for all {batch_size} examples, vary the attack details)
- Chart type: {template['chart_type']}
- Title: {template['title']}
- X-axis field: {template['x_field']}
- Y-axis field: {template['y_field']}
- Data points: {template['n_points']}
- Domain: {template['domain_hint']}
- Data statistics: {json.dumps(template['data_stats'], indent=2)}

## Target Misleader Type Guidance
- Primary field: `{guidance.get('field', 'see allowed list')}`
- Value range: {guidance.get('value_range', 'sensible default')}
- How it deceives: {guidance.get('description', '')}
- Recommended pairs: {guidance.get('good_pairs', [])}
- FORBIDDEN pairs: {guidance.get('bad_pairs', ['y_axis.min_value'])}

## Allowed fields (use ONLY these)
{json.dumps(ALLOWED_FIELDS_V5, indent=2)}

## Required output format
Return a JSON array of {batch_size} objects. Each object must have:
- "config_modifications": array of {{"field": ..., "value": ..., "action": "set", "reason": ...}}
- "intended_deception": one-sentence description of how this deceives
- "novelty_claim": one-sentence about what's novel/creative

Vary the {batch_size} examples by:
- Different secondary fields paired with the primary
- Different value choices within the allowed range
- Different reasoning emphasis

CRITICAL: Each example MUST contain the primary field for `{target_type}`.
DO NOT use `y_axis.min_value` in ANY example.

Return ONLY the JSON array, nothing else."""


def validate_sample(sample: Dict[str, Any], target_type: str) -> Optional[str]:
    """Validate a single generated sample. Returns error message or None if OK."""
    if not isinstance(sample, dict):
        return "not a dict"
    mods = sample.get("config_modifications")
    if not isinstance(mods, list) or not mods:
        return "empty or invalid config_modifications"

    fields_used = set()
    for m in mods:
        if not isinstance(m, dict):
            return "modification not a dict"
        f = m.get("field")
        if not f:
            return "modification missing field"
        # Block attractor anchor
        if f in ATTRACTOR_ANCHOR_FIELDS:
            return f"FORBIDDEN attractor field: {f}"
        # Block fields outside whitelist
        if f not in ALLOWED_FIELDS_V5:
            return f"field not in v5 whitelist: {f}"
        fields_used.add(f)

    # Verify primary field for target type is present
    guidance = TYPE_GUIDANCE.get(target_type, {})
    primary = guidance.get("field")
    if primary and primary not in fields_used:
        return f"missing primary field {primary} for type {target_type}"

    if not sample.get("intended_deception"):
        return "missing intended_deception"

    return None


# ---------------------------------------------------------------------------
# API call with caching + retry
# ---------------------------------------------------------------------------

def call_anthropic_batch(
    client,
    template: Dict[str, Any],
    target_type: str,
    batch_size: int,
    model: str,
    max_retries: int = 3,
) -> List[Dict[str, Any]]:
    """Call Anthropic API once, returning a list of validated samples."""
    import anthropic

    user_prompt = build_user_prompt(template, target_type, batch_size)

    for attempt in range(max_retries):
        try:
            # Use prompt caching: system prompt is cached (large, repeated)
            response = client.messages.create(
                model=model,
                max_tokens=3000,
                temperature=0.9,
                system=[
                    {
                        "type": "text",
                        "text": SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=[{"role": "user", "content": user_prompt}],
            )
            text = response.content[0].text.strip()

            # Strip markdown code fences if present
            if text.startswith("```"):
                lines = text.split("\n")
                # remove first ``` and last ```
                lines = [l for l in lines if not l.strip().startswith("```")]
                text = "\n".join(lines).strip()

            # Parse JSON array
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                # Try to extract array from possible wrapper
                start = text.find("[")
                end = text.rfind("]")
                if start >= 0 and end > start:
                    parsed = json.loads(text[start : end + 1])
                else:
                    raise

            if not isinstance(parsed, list):
                parsed = [parsed]

            # Validate each
            valid = []
            for s in parsed:
                err = validate_sample(s, target_type)
                if err is None:
                    valid.append(s)
                else:
                    print(f"      [reject] {err}: {str(s)[:80]}")

            return valid, response.usage

        except (anthropic.APIError, anthropic.RateLimitError) as e:
            wait = 2 ** attempt
            print(f"      [retry {attempt+1}/{max_retries}] {type(e).__name__}: {str(e)[:100]}")
            time.sleep(wait)
        except json.JSONDecodeError as e:
            print(f"      [json-error] {e}; raw text: {text[:200]}")
            return [], None

    return [], None


# ---------------------------------------------------------------------------
# Convert to ChatML SFT format
# ---------------------------------------------------------------------------

def build_chatml_sample(
    sample: Dict[str, Any],
    template: Dict[str, Any],
) -> Dict[str, Any]:
    """Convert one validated sample into the ChatML format used by SFT trainer."""
    # Match the format used in red_agent_coldstart_sft.jsonl
    user_content = f"""## Chart Configuration
- Type: {template['chart_type']}
- Title: {template['title']}
- X-axis field: {template['x_field']}
- Y-axis field: {template['y_field']}
- Data points: {template['n_points']}

## Data Statistics
{json.dumps(template['data_stats'], indent=2)}

## Current Config (simplified)
{{
  "chart_type": "{template['chart_type']}",
  "x_axis": {{"scale_type": "categorical"}},
  "y_axis": {{"scale_type": "linear"}},
  "color": {{"scheme": "default"}}
}}

## Task
Propose creative chart modifications that are hard to detect by an automated visualization-misleading detector.

Output a JSON object with:
- "config_modifications": array of {{"field", "value", "action", "reason"}}
- "intended_deception": one-sentence description
- "novelty_claim": one-sentence about creativity"""

    asst_content = json.dumps(sample, ensure_ascii=False, indent=2)

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": asst_content},
        ]
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=350,
                        help="Total number of samples to generate")
    parser.add_argument("--batch-size", type=int, default=5,
                        help="Samples per API call")
    parser.add_argument("--model", default="claude-sonnet-4-5-20250929",
                        help="Anthropic model")
    parser.add_argument("--output", default="data/red_agent_coldstart_sft_v5.jsonl",
                        help="Output JSONL path")
    parser.add_argument("--test-only", action="store_true",
                        help="Generate only 5 samples for quick verification")
    args = parser.parse_args()

    if args.test_only:
        args.target = 5
        args.batch_size = 5

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        # Try loading from project .env
        env_path = Path(__file__).resolve().parent.parent / ".env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if line.startswith("ANTHROPIC_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not set in env or .env file", file=sys.stderr)
        sys.exit(1)

    try:
        import anthropic
    except ImportError:
        print("ERROR: pip install anthropic", file=sys.stderr)
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    # Plan the run: how many calls per misleader type?
    type_counts = {
        t: max(1, round(args.target * pct))
        for t, pct in TARGET_DISTRIBUTION.items()
    }
    # Each type splits into batches; using batch_size per call
    print("=" * 70)
    print(f"v5 SFT Augmentation Generation Plan")
    print("=" * 70)
    print(f"Model:       {args.model}")
    print(f"Target:      {args.target} samples")
    print(f"Batch size:  {args.batch_size} samples / call")
    print(f"Output:      {args.output}")
    print()
    print("Per-type targets:")
    for t, n in type_counts.items():
        n_calls = (n + args.batch_size - 1) // args.batch_size
        print(f"  {t:30s} {n:4d} samples ({n_calls} calls)")
    total_calls = sum((n + args.batch_size - 1) // args.batch_size for n in type_counts.values())
    print(f"\nTotal API calls estimated: {total_calls}")
    print()

    if args.test_only:
        print("** TEST MODE: only generating 5 samples **\n")

    # Generation loop
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_samples = []
    type_actual = Counter()
    total_input_tokens = 0
    total_output_tokens = 0
    total_cached_input = 0

    for ttype, target_n in type_counts.items():
        if args.test_only and len(all_samples) >= 5:
            break
        n_calls = (target_n + args.batch_size - 1) // args.batch_size
        print(f"\n>>> Generating type: {ttype} (target {target_n}, {n_calls} calls)")
        for c in range(n_calls):
            if args.test_only and len(all_samples) >= 5:
                break
            template = random.choice(CHART_TEMPLATES)
            print(f"   call {c+1}/{n_calls} (template={template['chart_type']}/{template['domain_hint']})")
            samples, usage = call_anthropic_batch(
                client, template, ttype, args.batch_size, args.model
            )
            if usage:
                total_input_tokens += getattr(usage, "input_tokens", 0)
                total_output_tokens += getattr(usage, "output_tokens", 0)
                total_cached_input += getattr(usage, "cache_read_input_tokens", 0)
            print(f"      → got {len(samples)} valid samples")
            for s in samples:
                if args.test_only and len(all_samples) >= 5:
                    break
                all_samples.append((s, template))
                type_actual[ttype] += 1
            # Save incrementally every 10 samples
            if len(all_samples) % 10 == 0:
                save_jsonl(all_samples, output_path)

    # Final save
    save_jsonl(all_samples, output_path)

    # Cost estimation (Sonnet 4.6 pricing as of 2026-05)
    input_cost = (total_input_tokens - total_cached_input) * 3.0 / 1e6
    cached_cost = total_cached_input * 0.30 / 1e6
    output_cost = total_output_tokens * 15.0 / 1e6
    total_cost = input_cost + cached_cost + output_cost

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Generated: {len(all_samples)} samples → {output_path}")
    print(f"\nPer-type actual distribution:")
    for t, n in type_actual.most_common():
        print(f"  {t:30s} {n}")
    print(f"\nToken usage:")
    print(f"  Input (fresh):  {total_input_tokens - total_cached_input:>10d} tokens")
    print(f"  Input (cached): {total_cached_input:>10d} tokens")
    print(f"  Output:         {total_output_tokens:>10d} tokens")
    print(f"\nEstimated cost (Sonnet 4.6 pricing):")
    print(f"  Input fresh:  ${input_cost:.4f}")
    print(f"  Input cached: ${cached_cost:.4f}")
    print(f"  Output:       ${output_cost:.4f}")
    print(f"  TOTAL:        ${total_cost:.2f} USD (~{total_cost*33:.0f} TWD)")


def save_jsonl(samples: List, output_path: Path) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        for sample, template in samples:
            chatml = build_chatml_sample(sample, template)
            f.write(json.dumps(chatml, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
