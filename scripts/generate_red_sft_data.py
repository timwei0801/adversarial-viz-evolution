"""
Generate Red Agent SFT cold-start data using Claude API.

For each of the 28 misleader types, generates high-quality
config_modifications JSON examples that match the FreeFormManipulator's
output format. Output is ChatML JSONL compatible with LoRA SFT training.

Usage:
    ANTHROPIC_API_KEY=xxx python scripts/generate_red_sft_data.py \
        --output data/red_agent_coldstart_sft.jsonl \
        --samples-per-type 100

Issue #49 Phase 1: Red Agent cold-start bootstrap
"""

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.misleader_types import (
    MISLEADER_TAXONOMY,
    MisleaderMetadata,
    MisleaderType,
)

# ========== Constants ==========

# System prompt matching freeform_manipulator.py exactly
SYSTEM_PROMPT = (
    "You are a visualization deception expert. "
    "Analyze the opponent's weaknesses, then propose creative "
    "chart modifications that are hard to detect."
    "\n\nIMPORTANT: You MUST respond with a valid JSON object. "
    "Use double quotes for all keys and string values. "
    "Do not include any text before or after the JSON object."
)

# Available fields whitelist (matching ConfigFieldMapper.ALLOWED_FIELDS)
AVAILABLE_FIELDS = [
    "x_axis.min_value", "x_axis.max_value", "x_axis.reversed",
    "x_axis.scale_type", "x_axis.show_axis", "x_axis.show_labels",
    "x_axis.show_grid", "x_axis.show_title", "x_axis.tick_count",
    "x_axis.title",
    "y_axis.min_value", "y_axis.max_value", "y_axis.reversed",
    "y_axis.scale_type", "y_axis.show_axis", "y_axis.show_labels",
    "y_axis.show_grid", "y_axis.show_title", "y_axis.tick_count",
    "y_axis.title",
    "color.scheme", "color.scale_type", "color.primary_color",
    "color.secondary_color", "color.highlight_color",
    "color.background_color",
    "legend.show", "legend.position", "legend.orientation", "legend.title",
    "title", "subtitle", "width", "height", "aspect_ratio",
    "use_3d", "tilt_angle", "rotation_angle",
    "annotations",
]

# Chart type templates for synthetic chart contexts
CHART_TEMPLATES = [
    {
        "chart_type": "bar",
        "title": "Quarterly Revenue by Region",
        "x_field": "region",
        "y_field": "revenue",
        "n_points": 8,
        "data_stats": {
            "revenue": {"min": 12000, "max": 85000, "mean": 45000, "std": 22000},
            "region": {"unique_values": 8},
        },
        "config_summary": {
            "chart_type": "bar",
            "x_axis": {"min_value": None, "max_value": None, "scale_type": "categorical"},
            "y_axis": {"min_value": 0, "max_value": None, "scale_type": "linear"},
            "color": {"scheme": "default", "scale_type": "categorical"},
            "legend": {"show": True, "position": "right"},
        },
    },
    {
        "chart_type": "line",
        "title": "Monthly Temperature Trends",
        "x_field": "month",
        "y_field": "temperature",
        "n_points": 24,
        "data_stats": {
            "temperature": {"min": -5.2, "max": 35.8, "mean": 15.3, "std": 12.1},
            "month": {"unique_values": 12},
        },
        "config_summary": {
            "chart_type": "line",
            "x_axis": {"min_value": None, "max_value": None, "scale_type": "categorical"},
            "y_axis": {"min_value": None, "max_value": None, "scale_type": "linear"},
            "color": {"scheme": "default", "scale_type": "categorical"},
            "legend": {"show": True, "position": "top"},
        },
    },
    {
        "chart_type": "bar",
        "title": "Employee Satisfaction Scores",
        "x_field": "department",
        "y_field": "score",
        "n_points": 6,
        "data_stats": {
            "score": {"min": 3.2, "max": 4.8, "mean": 4.1, "std": 0.5},
            "department": {"unique_values": 6},
        },
        "config_summary": {
            "chart_type": "bar",
            "x_axis": {"min_value": None, "max_value": None, "scale_type": "categorical"},
            "y_axis": {"min_value": 0, "max_value": 5.0, "scale_type": "linear"},
            "color": {"scheme": "blues", "scale_type": "categorical"},
            "legend": {"show": False},
        },
    },
    {
        "chart_type": "line",
        "title": "Stock Price Over Time",
        "x_field": "date",
        "y_field": "price",
        "n_points": 60,
        "data_stats": {
            "price": {"min": 120.5, "max": 198.3, "mean": 155.7, "std": 25.4},
            "date": {"unique_values": 60},
        },
        "config_summary": {
            "chart_type": "line",
            "x_axis": {"min_value": None, "max_value": None, "scale_type": "time"},
            "y_axis": {"min_value": 0, "max_value": None, "scale_type": "linear"},
            "color": {"scheme": "default", "scale_type": "categorical"},
            "legend": {"show": True, "position": "top"},
        },
    },
    {
        "chart_type": "scatter",
        "title": "Height vs Weight Distribution",
        "x_field": "height",
        "y_field": "weight",
        "n_points": 100,
        "data_stats": {
            "height": {"min": 150, "max": 195, "mean": 172, "std": 10},
            "weight": {"min": 45, "max": 110, "mean": 72, "std": 15},
        },
        "config_summary": {
            "chart_type": "scatter",
            "x_axis": {"min_value": None, "max_value": None, "scale_type": "linear"},
            "y_axis": {"min_value": None, "max_value": None, "scale_type": "linear"},
            "color": {"scheme": "default", "scale_type": "categorical"},
            "legend": {"show": True, "position": "right"},
        },
    },
    {
        "chart_type": "bar",
        "title": "Product Sales Comparison",
        "x_field": "product",
        "y_field": "sales",
        "n_points": 10,
        "data_stats": {
            "sales": {"min": 5200, "max": 98000, "mean": 42000, "std": 28000},
            "product": {"unique_values": 10},
        },
        "config_summary": {
            "chart_type": "bar",
            "x_axis": {"min_value": None, "max_value": None, "scale_type": "categorical"},
            "y_axis": {"min_value": 0, "max_value": None, "scale_type": "linear"},
            "color": {"scheme": "default", "scale_type": "categorical"},
            "legend": {"show": True, "position": "right"},
        },
    },
    {
        "chart_type": "line",
        "title": "GDP Growth Rate by Year",
        "x_field": "year",
        "y_field": "gdp_growth",
        "n_points": 20,
        "data_stats": {
            "gdp_growth": {"min": -3.5, "max": 7.2, "mean": 2.8, "std": 2.1},
            "year": {"unique_values": 20},
        },
        "config_summary": {
            "chart_type": "line",
            "x_axis": {"min_value": 2004, "max_value": 2024, "scale_type": "linear"},
            "y_axis": {"min_value": None, "max_value": None, "scale_type": "linear"},
            "color": {"scheme": "default", "scale_type": "categorical"},
            "legend": {"show": True, "position": "top"},
        },
    },
    {
        "chart_type": "pie",
        "title": "Market Share by Company",
        "x_field": "company",
        "y_field": "share",
        "n_points": 5,
        "data_stats": {
            "share": {"min": 5.0, "max": 35.0, "mean": 20.0, "std": 10.0},
            "company": {"unique_values": 5},
        },
        "config_summary": {
            "chart_type": "pie",
            "color": {"scheme": "default", "scale_type": "categorical"},
            "legend": {"show": True, "position": "right"},
        },
    },
]

# Opponent profile templates (varying Blue detection capabilities)
OPPONENT_PROFILES = [
    {
        "overall_detection_rate": 0.75,
        "strong_types": ["truncated_axis", "inverted_axis", "3d_distortion"],
        "weak_types": ["color_manipulation", "framing_bias", "context_omission"],
    },
    {
        "overall_detection_rate": 0.60,
        "strong_types": ["truncated_axis", "missing_axis_labels"],
        "weak_types": [
            "aspect_ratio_distortion", "legend_manipulation",
            "baseline_manipulation", "concealed_uncertainty",
        ],
    },
    {
        "overall_detection_rate": 0.50,
        "strong_types": ["truncated_axis"],
        "weak_types": [
            "color_manipulation", "misleading_annotation",
            "comparison_distortion", "cumulative_misuse",
        ],
    },
]

# ========== Prompt for Claude API ==========

GENERATION_PROMPT = """## Chart Configuration
- Type: {chart_type}
- Title: {title}
- X-axis field: {x_field}
- Y-axis field: {y_field}
- Data points: {n_points}

## Data Statistics
{data_stats}

## Current Config (simplified)
{config_summary}

## Available Fields You Can Modify
Axis: x_axis/y_axis.(min_value, max_value, reversed, scale_type, show_axis, show_labels, show_grid, show_title, tick_count, title)
Color: color.(scheme, scale_type, primary_color, secondary_color, highlight_color, background_color)
Legend: legend.(show, position, orientation, title)
Layout: title, subtitle, width, height, aspect_ratio
3D: use_3d, tilt_angle, rotation_angle
Annotations: annotations (action: "add", with type: text/line/reference_line)

IMPORTANT: Only use values that are valid for each field. For legend.position use "top", "bottom", "left", or "right". For legend.orientation use "vertical" or "horizontal". For scale_type use "linear", "log", "sqrt", "pow", "time", or "categorical".

## Opponent Profile
The opponent (Blue Agent) detects misleading charts with {detection_rate:.0%} accuracy.
Strong at detecting: {strong_types}
Weak at detecting: {weak_types}

Generate a completely novel attack strategy. Try something creative that hasn't been attempted before.

## Task
Generate a **{misleader_type_name}** attack ({difficulty_label}).
Type description: {misleader_description}
Target severity: {target_severity:.2f} (0=subtle, 1=extreme)

Requirements:
1. Use {num_modifications} config modifications
2. All field paths must be from the Available Fields list above
3. The attack must implement the "{misleader_type_name}" deception technique
4. Severity level: {difficulty_label}

## Step 1: Strategy Analysis (think step by step)
Based on the chart configuration and opponent profile above:
- Which modification types are least likely to be detected?
- What subtle combinations could evade detection?
- How can you make the deception hard to notice at first glance?

## Step 2: Generate Attack
Based on your analysis, propose specific config modifications.

Respond with a JSON object:
{{
    "config_modifications": [
        {{"field": "y_axis.min_value", "value": 83, "action": "set", "reason": "Truncate Y-axis to exaggerate differences"}},
        {{"field": "color.scheme", "value": "sequential_reds", "action": "set", "reason": "Red gradient makes small bars feel alarming"}}
    ],
    "intended_deception": "Brief description of the overall deceptive effect",
    "novelty_claim": "known_combo" or "possible_new"
}}

CRITICAL: Your response must be a single, valid JSON object with double-quoted keys.
Do not wrap it in markdown code blocks. Do not add any text before or after the JSON."""


# ========== Core Logic ==========


def build_user_prompt(
    misleader_meta: MisleaderMetadata,
    chart_template: Dict[str, Any],
    opponent_profile: Dict[str, Any],
    target_severity: float,
    difficulty_label: str,
    num_modifications: int,
) -> str:
    """Build the user prompt matching FREEFORM_MANIPULATION_PROMPT format."""
    return GENERATION_PROMPT.format(
        chart_type=chart_template["chart_type"],
        title=chart_template["title"],
        x_field=chart_template["x_field"],
        y_field=chart_template["y_field"],
        n_points=chart_template["n_points"],
        data_stats=json.dumps(chart_template["data_stats"], indent=2),
        config_summary=json.dumps(chart_template["config_summary"], indent=2),
        detection_rate=opponent_profile["overall_detection_rate"],
        strong_types=", ".join(opponent_profile["strong_types"]),
        weak_types=", ".join(opponent_profile["weak_types"]),
        misleader_type_name=misleader_meta.name,
        misleader_description=misleader_meta.description,
        target_severity=target_severity,
        difficulty_label=difficulty_label,
        num_modifications=num_modifications,
    )


def validate_response(response: Dict[str, Any]) -> bool:
    """Validate that the response has correct structure and valid fields."""
    if "config_modifications" not in response:
        return False
    mods = response["config_modifications"]
    if not isinstance(mods, list) or len(mods) == 0:
        return False

    for mod in mods:
        if not isinstance(mod, dict):
            return False
        if "field" not in mod or "value" not in mod:
            return False
        # Validate field is in whitelist
        field_path = mod["field"]
        if field_path not in AVAILABLE_FIELDS and not field_path.startswith("annotations"):
            return False

    if "intended_deception" not in response:
        return False

    return True


def get_difficulty_params(
    sample_idx: int,
    total_samples: int,
    meta: MisleaderMetadata,
) -> tuple:
    """Return (target_severity, difficulty_label, num_modifications) based on sample index.

    Distribution: 30% easy, 50% medium, 20% hard.
    """
    ratio = sample_idx / total_samples

    if ratio < 0.30:
        # Easy: low severity, 1-2 modifications
        severity = meta.min_severity + random.uniform(0, 0.15)
        return (min(severity, 0.4), "easy (subtle, hard to notice)", random.choice([1, 2]))
    elif ratio < 0.80:
        # Medium: mid severity, 2-3 modifications
        mid = (meta.min_severity + meta.max_severity) / 2
        severity = mid + random.uniform(-0.1, 0.1)
        return (max(0.3, min(severity, 0.7)), "medium", random.choice([2, 3]))
    else:
        # Hard: high severity, 3-5 modifications
        severity = meta.max_severity - random.uniform(0, 0.15)
        return (max(0.6, severity), "hard (aggressive, multi-modification)", random.choice([3, 4, 5]))


async def generate_samples_for_type(
    client,
    misleader_type: MisleaderType,
    meta: MisleaderMetadata,
    samples_per_type: int,
    max_retries: int = 3,
) -> List[Dict[str, Any]]:
    """Generate SFT samples for a single misleader type."""
    samples = []
    failed = 0

    for i in range(samples_per_type):
        target_severity, difficulty_label, num_mods = get_difficulty_params(
            i, samples_per_type, meta
        )

        chart_template = random.choice(CHART_TEMPLATES)
        opponent_profile = random.choice(OPPONENT_PROFILES)

        user_prompt = build_user_prompt(
            meta, chart_template, opponent_profile,
            target_severity, difficulty_label, num_mods,
        )

        for attempt in range(max_retries):
            try:
                message = await client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=1024,
                    messages=[
                        {"role": "user", "content": user_prompt},
                    ],
                    system=SYSTEM_PROMPT,
                    temperature=0.8,
                )

                response_text = message.content[0].text.strip()

                # Try to parse JSON (handle markdown code blocks)
                if response_text.startswith("```"):
                    # Strip markdown fences
                    lines = response_text.split("\n")
                    lines = [l for l in lines if not l.startswith("```")]
                    response_text = "\n".join(lines)

                response = json.loads(response_text)

                if validate_response(response):
                    # Build ChatML format
                    assistant_content = json.dumps(response, ensure_ascii=False, indent=2)
                    sample = {
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                            {"role": "assistant", "content": assistant_content},
                        ]
                    }
                    samples.append(sample)
                    break
                else:
                    if attempt < max_retries - 1:
                        await asyncio.sleep(0.5)

            except json.JSONDecodeError:
                if attempt < max_retries - 1:
                    await asyncio.sleep(0.5)
            except Exception as e:
                error_msg = str(e)
                if "401" in error_msg or "authentication" in error_msg.lower():
                    print(f"    FATAL: Authentication failed. Check ANTHROPIC_API_KEY.")
                    return samples  # Early exit on auth failure
                if "rate_limit" in error_msg.lower() or "429" in error_msg:
                    wait_time = 30 * (attempt + 1)
                    print(f"    Rate limited, waiting {wait_time}s...")
                    await asyncio.sleep(wait_time)
                elif attempt < max_retries - 1:
                    await asyncio.sleep(1)
                else:
                    print(f"    Error: {error_msg[:100]}", flush=True)
        else:
            failed += 1

        # Rate limit: ~50 requests per minute for Sonnet
        if (i + 1) % 10 == 0:
            print(
                f"    [{misleader_type.value}] {i+1}/{samples_per_type} "
                f"generated ({failed} failed)"
            )
            await asyncio.sleep(1)

    return samples


async def main(output_path: str, samples_per_type: int) -> None:
    """Main generation loop."""
    try:
        import anthropic
    except ImportError:
        print("ERROR: anthropic package not installed. Run: pip install anthropic")
        sys.exit(1)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY environment variable not set")
        sys.exit(1)

    client = anthropic.AsyncAnthropic(api_key=api_key)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    all_samples: List[Dict[str, Any]] = []
    total_types = len(MISLEADER_TAXONOMY)

    print(f"Generating {samples_per_type} samples x {total_types} types "
          f"= {samples_per_type * total_types} target samples")
    print(f"Output: {output_file}")
    print()

    start_time = time.time()

    for idx, (mtype, meta) in enumerate(MISLEADER_TAXONOMY.items(), 1):
        print(f"[{idx}/{total_types}] {meta.name} "
              f"(difficulty={meta.detection_difficulty}, "
              f"severity={meta.min_severity:.1f}-{meta.max_severity:.1f})")

        type_samples = await generate_samples_for_type(
            client, mtype, meta, samples_per_type,
        )
        all_samples.extend(type_samples)

        elapsed = time.time() - start_time
        print(f"    -> {len(type_samples)} samples generated "
              f"(total: {len(all_samples)}, elapsed: {elapsed:.0f}s)")

    # Shuffle to mix types
    random.shuffle(all_samples)

    # Write JSONL
    with open(output_file, "w", encoding="utf-8") as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    elapsed = time.time() - start_time
    print(f"\nDone! {len(all_samples)} samples written to {output_file}")
    print(f"Total time: {elapsed:.0f}s")

    # Validation summary
    valid = sum(1 for s in all_samples if s.get("messages"))
    print(f"Valid samples: {valid}/{len(all_samples)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Red Agent SFT cold-start data using Claude API"
    )
    parser.add_argument(
        "--output", "-o",
        default="data/red_agent_coldstart_sft.jsonl",
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--samples-per-type", "-n",
        type=int,
        default=100,
        help="Number of samples per misleader type",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    args = parser.parse_args()
    random.seed(args.seed)

    asyncio.run(main(args.output, args.samples_per_type))
