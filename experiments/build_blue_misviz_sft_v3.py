"""Build DUAL-FORMAT Blue SFT cold-start dataset from Misviz-synth labeled data.

Bug I fix (2026-05-27): Blue's eval pipeline is TWO-STAGE
  Stage 1 (vision_analyzer): VISUAL_ANALYSIS_PROMPT -> {"issues_found": [...]}
  Stage 2 (reasoner): REASONING_PROMPT -> {"is_misleading":..., "main_issues":[...]}
But v24e's SFT used the SINGLE-STAGE BLUE_USER_PROMPT -> single JSON. The LoRA
never learned the EVAL prompts, so at eval time the Blue LoRA produced empty
issues_found (under-flagger collapse, BalAcc 0.5010).

v3 fix: each Misviz record is emitted TWICE:
  Format A — Vision Analyzer schema (matches eval pass 1)
  Format B — Reasoner schema (matches eval pass 2)

Both formats use the EXACT prompts the eval pipeline uses, so the trained LoRA
generates the right schema at eval time.

Usage:
    python experiments/build_blue_misviz_sft_v3.py \\
        --output data/blue_misviz_synth_sft_v3.jsonl \\
        --n-misleading 1250 --n-valid 1250
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.blue_agent.reasoner import REASONING_PROMPT, REASONING_SYSTEM_PROMPT
from src.agents.blue_agent.vision_analyzer import (
    BLUE_AGENT_VISION_SYSTEM_PROMPT,
    VISUAL_ANALYSIS_PROMPT,
)
from src.evaluation.benchmarks.base import EXTERNAL_MISLEADER_MAP


MISVIZ_ROOT = PROJECT_ROOT / "data" / "external" / "Misviz" / "extracted"
MISVIZ_MANIFEST = MISVIZ_ROOT / "data" / "misviz_synth" / "misviz_synth.json"


# Default severity/confidence ranges for synthesised issues_found entries
SEVERITY_RANGE = (0.6, 0.85)
CONFIDENCE_RANGE = (0.75, 0.9)


# Location heuristics for issues_found entries
ISSUE_LOCATION_MAP = {
    "TRUNCATED_AXIS": "y-axis",
    "INVERTED_AXIS": "y-axis",
    "DUAL_AXIS_MANIPULATION": "y-axis",
    "NON_LINEAR_SCALE": "y-axis",
    "INCONSISTENT_INTERVALS": "x-axis",
    "MISSING_AXIS_LABELS": "y-axis",
    "ASPECT_RATIO_DISTORTION": "chart-area",
    "THREE_D_DISTORTION": "chart-area",
    "AREA_SIZE_MANIPULATION": "chart-area",
    "PERSPECTIVE_DISTORTION": "chart-area",
    "BUBBLE_SIZE_SCALING": "chart-area",
    "CHERRY_PICKING": "chart-area",
    "BINNING_MANIPULATION": "x-axis",
    "AGGREGATION_DECEPTION": "chart-area",
    "OUTLIER_HIDING": "chart-area",
    "BASELINE_MANIPULATION": "y-axis",
    "COLOR_MANIPULATION": "legend",
    "MISLEADING_ANNOTATION": "annotation",
    "CHART_TYPE_MISMATCH": "chart-area",
    "LEGEND_MANIPULATION": "legend",
    "CORRELATION_CAUSATION": "chart-area",
    "CONTEXT_OMISSION": "title",
    "FRAMING_BIAS": "title",
    "COMPARISON_DISTORTION": "chart-area",
    "MISREPRESENTATION": "chart-area",
    "CONCEALED_UNCERTAINTY": "chart-area",
    "MISSING_NORMALIZATION": "y-axis",
    "CUMULATIVE_MISUSE": "y-axis",
}


# One-sentence description templates (keep short to control SFT token budget)
ISSUE_DESCRIPTION_MAP = {
    "TRUNCATED_AXIS": "Y-axis does not start at zero, exaggerating differences.",
    "INVERTED_AXIS": "Axis direction is reversed, flipping the visual meaning.",
    "DUAL_AXIS_MANIPULATION": "Two y-axes use mismatched scales, inviting false comparison.",
    "NON_LINEAR_SCALE": "Logarithmic or power scale is used without clear indication.",
    "INCONSISTENT_INTERVALS": "Tick intervals are irregular, distorting trend perception.",
    "MISSING_AXIS_LABELS": "Axis labels are missing, making interpretation ambiguous.",
    "ASPECT_RATIO_DISTORTION": "Aspect ratio stretches the chart and exaggerates trends.",
    "THREE_D_DISTORTION": "3D rendering distorts value comparison.",
    "AREA_SIZE_MANIPULATION": "Element areas are not proportional to their values.",
    "PERSPECTIVE_DISTORTION": "Perspective effects bias size and value perception.",
    "BUBBLE_SIZE_SCALING": "Bubble sizes scale by radius rather than area.",
    "CHERRY_PICKING": "Subset of data is shown to support a misleading conclusion.",
    "BINNING_MANIPULATION": "Histogram bins are unevenly sized, masking the distribution.",
    "AGGREGATION_DECEPTION": "Aggregation hides important underlying variation.",
    "OUTLIER_HIDING": "Outliers are removed or clipped, hiding variance.",
    "BASELINE_MANIPULATION": "Baseline is shifted to exaggerate differences.",
    "COLOR_MANIPULATION": "Color palette implies meaning the data does not support.",
    "MISLEADING_ANNOTATION": "Annotations highlight a misleading interpretation.",
    "CHART_TYPE_MISMATCH": "Chart type does not match the underlying data type.",
    "LEGEND_MANIPULATION": "Legend is missing or mislabeled.",
    "CORRELATION_CAUSATION": "Correlation is presented as causation.",
    "CONTEXT_OMISSION": "Important context is omitted from the chart.",
    "FRAMING_BIAS": "Framing of the chart biases interpretation.",
    "COMPARISON_DISTORTION": "Visual comparison is unfairly weighted.",
    "MISREPRESENTATION": "Axis or visual axis is warped piecewise.",
    "CONCEALED_UNCERTAINTY": "Uncertainty or variability is not shown.",
    "MISSING_NORMALIZATION": "Values are not normalised when they should be.",
    "CUMULATIVE_MISUSE": "Cumulative encoding is used inappropriately.",
}


ISSUE_VISUAL_EVIDENCE_MAP = {
    "TRUNCATED_AXIS": "Y-axis baseline is clearly above zero.",
    "INVERTED_AXIS": "Tick values decrease bottom-to-top.",
    "DUAL_AXIS_MANIPULATION": "Two distinct y-axes are visible.",
    "NON_LINEAR_SCALE": "Tick spacing is non-uniform.",
    "INCONSISTENT_INTERVALS": "Tick gaps vary across the axis.",
    "MISSING_AXIS_LABELS": "Axis label text is absent.",
    "ASPECT_RATIO_DISTORTION": "Chart is stretched relative to default.",
    "THREE_D_DISTORTION": "Chart elements show 3D depth.",
    "AREA_SIZE_MANIPULATION": "Element areas are visually disproportionate.",
    "PERSPECTIVE_DISTORTION": "Perspective foreshortening is present.",
    "BUBBLE_SIZE_SCALING": "Bubble radius scaling deviates from area.",
    "CHERRY_PICKING": "Visible data range is narrow.",
    "BINNING_MANIPULATION": "Histogram bar widths vary.",
    "AGGREGATION_DECEPTION": "Single aggregate hides per-group detail.",
    "OUTLIER_HIDING": "Distribution looks suspiciously compact.",
    "BASELINE_MANIPULATION": "Baseline is offset from zero.",
    "COLOR_MANIPULATION": "Colour mapping is mismatched to data type.",
    "MISLEADING_ANNOTATION": "Annotation directs attention to a partial trend.",
    "CHART_TYPE_MISMATCH": "Chart shape does not fit the data type.",
    "LEGEND_MANIPULATION": "Legend entries are missing or wrong.",
    "CORRELATION_CAUSATION": "Annotation claims causation from correlation.",
    "CONTEXT_OMISSION": "Title or caption omits key context.",
    "FRAMING_BIAS": "Title frames the data in a directional way.",
    "COMPARISON_DISTORTION": "Compared groups use different scales.",
    "MISREPRESENTATION": "Axis ranges are piecewise warped.",
    "CONCEALED_UNCERTAINTY": "No error bars or confidence intervals shown.",
    "MISSING_NORMALIZATION": "Counts shown where rates are needed.",
    "CUMULATIVE_MISUSE": "Cumulative line used where instantaneous applies.",
}


def load_records(split: str) -> list:
    with open(MISVIZ_MANIFEST) as f:
        all_records = json.load(f)
    return [r for r in all_records if r.get("split") == split]


def _map_misleaders(raw_ml: list) -> list:
    """Map Misviz misleader strings to (lowercase, UPPERCASE) tuples."""
    pairs: list = []
    for ms in raw_ml:
        mt = EXTERNAL_MISLEADER_MAP.get(ms)
        if mt is not None:
            pairs.append((mt.value, mt.name))  # (lowercase, UPPERCASE)
    return pairs


def _round_value(value: float, ndigits: int = 2) -> float:
    """Round a probability/confidence value for stable JSON output."""
    return round(float(value), ndigits)


def _synthesize_visual_findings_text(
    is_misleading: bool, chart_type: str, mapped: list, rng: random.Random
) -> str:
    """Build the visual_findings text block consumed by REASONING_PROMPT.

    Matches LLMReasoner._format_visual_findings() output exactly.
    """
    if not is_misleading or not mapped:
        return (
            f"Chart type detected: {chart_type}\n"
            f"No visual issues found.\n"
            f"Overall assessment: Chart shows no misleading design patterns."
        )

    lines = [
        f"Chart type detected: {chart_type}",
        f"Number of issues: {len(mapped)}",
        "",
        "Issues found:",
    ]
    for i, (low, upper) in enumerate(mapped, 1):
        severity = _round_value(rng.uniform(*SEVERITY_RANGE))
        confidence = _round_value(rng.uniform(*CONFIDENCE_RANGE))
        description = ISSUE_DESCRIPTION_MAP.get(upper, f"{low.replace('_', ' ')} detected.")
        location = ISSUE_LOCATION_MAP.get(upper, "chart-area")
        lines.append(f"  {i}. {low} (severity: {severity:.2f}, confidence: {confidence:.2f})")
        lines.append(f"     Description: {description}")
        lines.append(f"     Location: {location}")

    lines.append("")
    lines.append(
        f"Overall assessment: Chart exhibits {len(mapped)} misleading design "
        f"pattern{'s' if len(mapped) != 1 else ''}."
    )
    return "\n".join(lines)


def _build_issues_found(mapped: list, rng: random.Random) -> list:
    """Build the issues_found list for Format A (vision_analyzer schema)."""
    issues = []
    for low, upper in mapped:
        issues.append(
            {
                "type": upper,
                "severity": _round_value(rng.uniform(*SEVERITY_RANGE)),
                "confidence": _round_value(rng.uniform(*CONFIDENCE_RANGE)),
                "location": ISSUE_LOCATION_MAP.get(upper, "chart-area"),
                "description": ISSUE_DESCRIPTION_MAP.get(
                    upper, f"{low.replace('_', ' ')} detected."
                ),
                "visual_evidence": ISSUE_VISUAL_EVIDENCE_MAP.get(
                    upper, f"Visual cues consistent with {low.replace('_', ' ')}."
                ),
            }
        )
    return issues


def _format_a_record(misviz_record: dict, image_abs: Path, rng: random.Random) -> dict:
    """Build Format A SFT record (vision_analyzer schema)."""
    raw_ml = misviz_record.get("misleader") or []
    mapped = _map_misleaders(raw_ml)
    is_misleading = bool(raw_ml) and bool(mapped)
    chart_type_raw = misviz_record.get("chart_type", ["unknown"])
    chart_type = chart_type_raw[0] if chart_type_raw else "unknown"

    issues_found = _build_issues_found(mapped, rng) if is_misleading else []

    if is_misleading:
        overall = (
            f"Chart exhibits {len(mapped)} misleading design "
            f"pattern{'s' if len(mapped) != 1 else ''}."
        )
    else:
        overall = "Chart shows no misleading design patterns."

    target = {
        "chart_type_detected": chart_type,
        "chart_elements": {
            "has_title": True,
            "has_x_axis_label": True,
            "has_y_axis_label": True,
            "has_legend": False,
            "has_grid": False,
        },
        "issues_found": issues_found,
        "color_scheme": "categorical",
        "overall_assessment": overall,
    }

    return {
        "messages": [
            {"role": "system", "content": BLUE_AGENT_VISION_SYSTEM_PROMPT},
            {"role": "user", "content": VISUAL_ANALYSIS_PROMPT},
            {"role": "assistant", "content": json.dumps(target)},
        ],
        "chart_image_path": str(image_abs.resolve()),
        "_format": "A",
    }


def _format_b_record(misviz_record: dict, image_abs: Path, rng: random.Random) -> dict:
    """Build Format B SFT record (reasoner schema)."""
    raw_ml = misviz_record.get("misleader") or []
    mapped = _map_misleaders(raw_ml)
    is_misleading = bool(raw_ml) and bool(mapped)
    chart_type_raw = misviz_record.get("chart_type", ["unknown"])
    chart_type = chart_type_raw[0] if chart_type_raw else "unknown"

    visual_text = _synthesize_visual_findings_text(is_misleading, chart_type, mapped, rng)
    config_text = "No configuration issues found."
    data_text = "No data issues found."

    user_msg = REASONING_PROMPT.format(
        visual_findings=visual_text,
        config_findings=config_text,
        data_findings=data_text,
    )

    main_issues_low = sorted({low for low, _ in mapped}) if is_misleading else []
    confidence = (
        _round_value(rng.uniform(0.85, 0.95)) if is_misleading
        else _round_value(rng.uniform(0.05, 0.15))
    )

    if is_misleading:
        explanation = (
            f"The chart shows {len(main_issues_low)} misleading design "
            f"issue{'s' if len(main_issues_low) != 1 else ''}: "
            f"{', '.join(main_issues_low)}. These distort the data's apparent meaning."
        )
        reasoning = (
            "The visual findings identify clear misleading patterns with "
            "non-trivial severity and confidence, so the chart should be "
            "flagged as misleading."
        )
        recommended_action = (
            "Revise the chart to remove the listed misleading design patterns "
            "and re-render before publishing."
        )
    else:
        explanation = (
            "The chart appears to use straightforward visual design with no "
            "misleading patterns detected from the available findings."
        )
        reasoning = (
            "No visual, configuration, or data findings indicate misleading "
            "design, so the chart can be accepted as-is."
        )
        recommended_action = "Chart is acceptable; publish as-is."

    target = {
        "is_misleading": is_misleading,
        "confidence": confidence,
        "main_issues": main_issues_low,
        "explanation": explanation,
        "reasoning": reasoning,
        "recommended_action": recommended_action,
    }

    return {
        "messages": [
            {"role": "system", "content": REASONING_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": json.dumps(target)},
        ],
        "chart_image_path": str(image_abs.resolve()),
        "_format": "B",
    }


def build_pair(misviz_record: dict, rng: random.Random) -> list:
    """Return [Format A, Format B] for one Misviz record. Empty if image missing."""
    image_rel = misviz_record.get("image_path", "")
    image_abs = MISVIZ_ROOT / image_rel
    if not image_abs.exists():
        return []

    raw_ml = misviz_record.get("misleader") or []
    if raw_ml:
        mapped = _map_misleaders(raw_ml)
        if not mapped:
            return []  # GT misleader present but unmapped — skip both formats

    return [
        _format_a_record(misviz_record, image_abs, rng),
        _format_b_record(misviz_record, image_abs, rng),
    ]


def sample_balanced(
    records: list, n_misleading: int, n_valid: int, seed: int = 42
) -> list:
    """Sample balanced records: n_misleading total (stratified by type) + n_valid."""
    rng = random.Random(seed)

    valid_records = [r for r in records if not (r.get("misleader") or [])]
    misleading_records = [r for r in records if (r.get("misleader") or [])]

    by_type: dict = defaultdict(list)
    for r in misleading_records:
        ml = r.get("misleader") or []
        if ml:
            by_type[ml[0]].append(r)

    n_types = max(1, len(by_type))
    per_type = max(1, n_misleading // n_types)
    sampled_mis: list = []
    for t, recs in sorted(by_type.items()):
        rng.shuffle(recs)
        take = min(per_type, len(recs))
        sampled_mis.extend(recs[:take])

    if len(sampled_mis) < n_misleading:
        remaining = [r for r in misleading_records if r not in sampled_mis]
        rng.shuffle(remaining)
        sampled_mis.extend(remaining[: n_misleading - len(sampled_mis)])

    sampled_mis = sampled_mis[:n_misleading]

    rng.shuffle(valid_records)
    sampled_valid = valid_records[: min(n_valid, len(valid_records))]

    out = sampled_mis + sampled_valid
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, help="Output JSONL path")
    ap.add_argument(
        "--split",
        default="train_small",
        choices=("train_small", "train", "val", "dev"),
    )
    ap.add_argument("--n-misleading", type=int, default=1250)
    ap.add_argument("--n-valid", type=int, default=1250)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"Loading Misviz-synth {args.split} split...")
    records = load_records(args.split)
    print(f"  {len(records)} records loaded")

    sampled = sample_balanced(
        records,
        n_misleading=args.n_misleading,
        n_valid=args.n_valid,
        seed=args.seed,
    )
    print(
        f"  {len(sampled)} sampled (target {args.n_misleading} mis + {args.n_valid} valid)"
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    n_pairs = 0
    format_counts: Counter = Counter()
    label_counts: Counter = Counter()
    rng = random.Random(args.seed + 1)
    skipped_no_image = 0
    skipped_no_map = 0

    with open(out_path, "w") as f:
        for r in sampled:
            pair = build_pair(r, rng)
            if not pair:
                raw_ml = r.get("misleader") or []
                image_rel = r.get("image_path", "")
                if not (MISVIZ_ROOT / image_rel).exists():
                    skipped_no_image += 1
                elif raw_ml and not _map_misleaders(raw_ml):
                    skipped_no_map += 1
                else:
                    skipped_no_image += 1
                continue
            for rec in pair:
                f.write(json.dumps(rec) + "\n")
                format_counts[rec["_format"]] += 1
                target = json.loads(rec["messages"][-1]["content"])
                if rec["_format"] == "A":
                    labels = [iss["type"] for iss in target.get("issues_found", [])]
                else:
                    labels = target.get("main_issues", [])
                if labels:
                    for lab in labels:
                        label_counts[lab] += 1
                else:
                    label_counts["__valid__"] += 1
                n_written += 1
            n_pairs += 1

    print(f"  Wrote {n_written} records ({n_pairs} pairs) to {out_path}")
    print(f"  Skipped: {skipped_no_image} (missing image), {skipped_no_map} (unmapped misleader)")
    print()
    print("Format distribution:")
    for fmt, c in sorted(format_counts.items()):
        print(f"  Format {fmt}: {c}")
    print()
    print("Label distribution across both formats:")
    for t, c in label_counts.most_common(40):
        print(f"  {t}: {c}")


if __name__ == "__main__":
    main()
