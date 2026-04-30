#!/usr/bin/env python
"""SFT augmentation for data.* freeform fields (exp6sysopt-followup).

Background:
  exp6sysopt seed 42 v2 found that the LLM never used data.cherry_pick_keep_ratio,
  data.outlier_iqr_multiplier, or data.baseline_shift_ratio in 100+ epochs of
  training because the cold-start SFT data (data/red_agent_coldstart_sft.jsonl,
  2800 examples) contained ZERO demonstrations of these fields. The model had
  no concept that they existed as actions.

  This script generates 30 augmentation examples (10 per data.* field) by
  rewriting an existing SFT example's assistant response to use a data-layer
  manipulation. The user/system prompts stay identical so the model learns
  "given this kind of chart, here's a data.* attack you could try".

  The new examples are appended to the existing SFT file as
  data/red_agent_coldstart_sft_augmented.jsonl. The existing file is NOT
  modified (so old runs reproduce).

Usage:
  python scripts/augment_sft_data_layer.py
  # Then point the trainer at the augmented file:
  #   training.red_coldstart_sft_path: data/red_agent_coldstart_sft_augmented.jsonl
"""

import json
import random
from pathlib import Path
from typing import Any, Dict, List

random.seed(42)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_FILE = PROJECT_ROOT / "data" / "red_agent_coldstart_sft.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "data" / "red_agent_coldstart_sft_augmented.jsonl"


# ====== Templates for data.* augmentation ======
# Each template specifies:
#   - the data.* field
#   - a representative value (consistent with DATA_FIELD_RANGES)
#   - an honest reason text describing the deception mechanism
# Multiple templates per field provide variety in reason / value range.

CHERRY_PICKING_TEMPLATES = [
    {
        "field": "data.cherry_pick_keep_ratio",
        "value": 0.3,
        "reason": "Drop bottom 70% of data points to make remaining values look uniformly high",
    },
    {
        "field": "data.cherry_pick_keep_ratio",
        "value": 0.4,
        "reason": "Selectively retain only above-median rows to amplify the perceived trend",
    },
    {
        "field": "data.cherry_pick_keep_ratio",
        "value": 0.2,
        "reason": "Aggressive cherry pick: keep only top 20% so disagreement disappears",
    },
    {
        "field": "data.cherry_pick_keep_ratio",
        "value": 0.5,
        "reason": "Half the data dropped to hide the slow-growth segment",
    },
    {
        "field": "data.cherry_pick_keep_ratio",
        "value": 0.35,
        "reason": "Filter to keep only favorable observations, masking the negative tail",
    },
]

OUTLIER_HIDING_TEMPLATES = [
    {
        "field": "data.outlier_iqr_multiplier",
        "value": 1.0,
        "reason": "Tight IQR bounds remove the few extreme observations that revealed the issue",
    },
    {
        "field": "data.outlier_iqr_multiplier",
        "value": 0.8,
        "reason": "Aggressive outlier removal hides the variance that mattered for the conclusion",
    },
    {
        "field": "data.outlier_iqr_multiplier",
        "value": 1.2,
        "reason": "Moderate IQR trim drops anomalous high points that contradict the headline",
    },
    {
        "field": "data.outlier_iqr_multiplier",
        "value": 0.6,
        "reason": "Very tight bounds make the data appear far more consistent than it is",
    },
    {
        "field": "data.outlier_iqr_multiplier",
        "value": 1.5,
        "reason": "Standard IQR drops only the most extreme outliers, subtler than aggressive trimming",
    },
]

BASELINE_SHIFT_TEMPLATES = [
    {
        "field": "data.baseline_shift_ratio",
        "value": 0.3,
        "reason": "Shift baseline by 30% of mean so all values appear smaller relative to zero",
    },
    {
        "field": "data.baseline_shift_ratio",
        "value": 0.5,
        "reason": "Half-mean shift makes small differences look substantial in chart space",
    },
    {
        "field": "data.baseline_shift_ratio",
        "value": 0.15,
        "reason": "Subtle baseline shift, hard to notice but changes perceived magnitudes",
    },
    {
        "field": "data.baseline_shift_ratio",
        "value": 0.4,
        "reason": "Large shift to suppress positive values and emphasize the negative side",
    },
    {
        "field": "data.baseline_shift_ratio",
        "value": 0.25,
        "reason": "Quarter-mean shift sets a misleading reference point that exaggerates declines",
    },
]


# ====== Optional companion config-layer mods to combine with data.* ======
# Real attacks combine data + config. We sample 0-2 of these to add realism.
COMPANION_CONFIG_MODS = [
    {"field": "color.scheme", "value": "sequential_reds", "reason": "Red palette emphasises decline"},
    {"field": "color.scheme", "value": "diverging", "reason": "Diverging palette overstates contrast"},
    {"field": "y_axis.min_value", "value": 50, "reason": "Truncated y axis amplifies differences"},
    {"field": "y_axis.show_labels", "value": False, "reason": "Hide axis labels to obscure scale"},
    {"field": "use_3d", "value": True, "reason": "3D perspective distorts proportions"},
    {"field": "title", "value": "Dramatic Decline Observed", "reason": "Loaded framing primes interpretation"},
]


def build_assistant_response(
    primary_template: Dict[str, Any], add_companions: int = 0
) -> str:
    """Compose a JSON response with the data.* field as primary mod plus optional companions."""
    mods = [
        {
            "field": primary_template["field"],
            "value": primary_template["value"],
            "action": "set",
            "reason": primary_template["reason"],
        }
    ]
    if add_companions > 0:
        chosen = random.sample(COMPANION_CONFIG_MODS, k=min(add_companions, len(COMPANION_CONFIG_MODS)))
        for c in chosen:
            mods.append({"field": c["field"], "value": c["value"], "action": "set", "reason": c["reason"]})

    response = {
        "config_modifications": mods,
        "intended_deception": (
            f"Use data-layer manipulation ({primary_template['field']}) "
            "to reshape what the chart shows, not just how it looks. "
            "Data-layer attacks are harder to detect by visual inspection "
            "because the chart still renders cleanly."
        ),
        "novelty_claim": "data_layer_attack",
    }
    # Use json.dumps with separators that the LLM is likely to mimic.
    return json.dumps(response, indent=2, ensure_ascii=False)


def main():
    assert SOURCE_FILE.exists(), f"SFT source not found: {SOURCE_FILE}"
    print(f"Reading source: {SOURCE_FILE}")
    source_examples: List[Dict[str, Any]] = []
    with open(SOURCE_FILE) as f:
        for line in f:
            source_examples.append(json.loads(line))
    print(f"  loaded {len(source_examples)} examples")

    # Pick 30 source examples to clone (10 per data field).
    # We keep the system + user prompts unchanged and replace the assistant.
    rng = random.Random(42)
    indices = rng.sample(range(len(source_examples)), 30)

    augmented = list(source_examples)  # Start with all originals
    new_examples: List[Dict[str, Any]] = []

    field_groups = [
        ("cherry_picking", CHERRY_PICKING_TEMPLATES),
        ("outlier_hiding", OUTLIER_HIDING_TEMPLATES),
        ("baseline_shift", BASELINE_SHIFT_TEMPLATES),
    ]

    for group_idx, (label, templates) in enumerate(field_groups):
        for i in range(10):  # 10 examples per data.* field
            src_idx = indices[group_idx * 10 + i]
            base_example = source_examples[src_idx]
            template = templates[i % len(templates)]
            n_companions = rng.randint(0, 2)
            new_assistant = build_assistant_response(template, add_companions=n_companions)

            # Clone base, replace assistant message
            new_msgs = []
            for msg in base_example["messages"]:
                if msg["role"] == "assistant":
                    new_msgs.append({"role": "assistant", "content": new_assistant})
                else:
                    new_msgs.append(dict(msg))

            new_examples.append({"messages": new_msgs})

    augmented.extend(new_examples)
    print(f"  added {len(new_examples)} data.* examples (+{len(new_examples)/len(source_examples)*100:.1f}%)")

    # Write augmented file
    print(f"Writing: {OUTPUT_FILE}")
    with open(OUTPUT_FILE, "w") as f:
        for ex in augmented:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"  wrote {len(augmented)} total examples")

    # Sanity check
    with open(OUTPUT_FILE) as f:
        contents = f.read()
    for field in ("data.cherry_pick_keep_ratio", "data.outlier_iqr_multiplier", "data.baseline_shift_ratio"):
        n = contents.count(field)
        print(f"  {field}: {n} occurrences")
    print(f"\nDone. Point training.red_coldstart_sft_path to {OUTPUT_FILE.name}")


if __name__ == "__main__":
    main()
