"""V25 Plan B — Step 0 smoke test.

Tests the new 28-dim multi-label score prompt design. Goal:
  1. Does the base Qwen2.5-VL-7B-Instruct follow the new prompt format?
  2. Does parsing extract 28 keys with values in [0, 1]?
  3. Are the values continuous (not collapsed to {0, 1} only)?
  4. Does it run without crash on 5 diverse Misviz test images?

If smoke passes, we know the prompt format is achievable at inference time
even before we train any v25 adapter. This is the precondition for v25f SFT.
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.misleader_types import MisleaderType
from src.llm.vllm_client import VLLMClient

# The 28 misleader type values, in stable order
TYPES_28 = [t.value for t in MisleaderType]
assert len(TYPES_28) == 28, f"Expected 28 types, got {len(TYPES_28)}"

# Brief description per type (one-liner from misleader_types.py)
TYPE_DESCRIPTIONS = {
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
assert set(TYPE_DESCRIPTIONS.keys()) == set(TYPES_28), "Description list mismatch"


def build_v25_system_prompt() -> str:
    type_lines = "\n".join(
        f"  - {t}: {TYPE_DESCRIPTIONS[t]}" for t in TYPES_28
    )
    return f"""You are an expert chart auditor. For each chart, you evaluate how LIKELY it is that each of 28 specific misleading techniques is present.

CRITICAL RULES:
1. Output a CONTINUOUS likelihood per technique on a 0.0-1.0 scale.
2. Use 0.0-0.2 when the technique is clearly absent.
3. Use 0.3-0.6 when the technique is ambiguous or partially present.
4. Use 0.7-1.0 when the technique is clearly present.
5. DO NOT collapse all scores to 0 or 1 — use the full range.
6. A chart may have zero, one, or multiple techniques present.
7. Output ONLY a JSON object. No prose.

The 28 misleader techniques:
{type_lines}

Output schema (exactly these keys, in this order):
{{
  "scores": {{
    "truncated_axis": <float 0..1>,
    "inverted_axis": <float 0..1>,
    "dual_axis_manipulation": <float 0..1>,
    "non_linear_scale": <float 0..1>,
    "inconsistent_intervals": <float 0..1>,
    "missing_axis_labels": <float 0..1>,
    "aspect_ratio_distortion": <float 0..1>,
    "3d_distortion": <float 0..1>,
    "area_size_manipulation": <float 0..1>,
    "perspective_distortion": <float 0..1>,
    "bubble_size_scaling": <float 0..1>,
    "cherry_picking": <float 0..1>,
    "binning_manipulation": <float 0..1>,
    "aggregation_deception": <float 0..1>,
    "outlier_hiding": <float 0..1>,
    "baseline_manipulation": <float 0..1>,
    "color_manipulation": <float 0..1>,
    "misleading_annotation": <float 0..1>,
    "chart_type_mismatch": <float 0..1>,
    "legend_manipulation": <float 0..1>,
    "correlation_causation": <float 0..1>,
    "context_omission": <float 0..1>,
    "framing_bias": <float 0..1>,
    "comparison_distortion": <float 0..1>,
    "misrepresentation": <float 0..1>,
    "concealed_uncertainty": <float 0..1>,
    "missing_normalization": <float 0..1>,
    "cumulative_misuse": <float 0..1>
  }},
  "explanation": "<one-sentence reason for the highest-scoring technique>"
}}"""


V25_USER_PROMPT = (
    "Analyze this chart for misleading techniques. Output the 28-dim score "
    "vector and a one-sentence explanation as specified."
)


def extract_json(text: str) -> Optional[dict]:
    """Extract the first JSON object from the model's response."""
    if not text:
        return None
    # Try direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # Find {…} block
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def validate_response(parsed: dict) -> tuple[bool, str, dict]:
    """Returns (is_valid, reason, normalised_scores_dict)."""
    if not isinstance(parsed, dict):
        return False, "not a dict", {}
    scores = parsed.get("scores")
    if not isinstance(scores, dict):
        return False, "no 'scores' key or not a dict", {}
    norm = {}
    missing = []
    out_of_range = []
    for t in TYPES_28:
        if t not in scores:
            missing.append(t)
            continue
        v = scores[t]
        if not isinstance(v, (int, float)):
            try:
                v = float(v)
            except Exception:
                missing.append(t)
                continue
        if v < 0.0 or v > 1.0:
            out_of_range.append((t, v))
            v = max(0.0, min(1.0, v))
        norm[t] = float(v)
    if missing:
        return False, f"missing keys: {missing[:5]}", norm
    if out_of_range:
        return True, f"WARN: clamped out-of-range: {out_of_range[:5]}", norm
    return True, "ok", norm


async def smoke_test_one(client: VLLMClient, image_path: Path, model: str, label_hint: str) -> dict:
    sys_prompt = build_v25_system_prompt()
    try:
        resp = await asyncio.wait_for(
            client.generate_with_vision(
                prompt=V25_USER_PROMPT,
                images=[image_path],
                system_prompt=sys_prompt,
                temperature=0.0,
                max_tokens=1024,
                model=model,
            ),
            timeout=120,
        )
    except Exception as e:
        return {"image": str(image_path), "label_hint": label_hint, "ok": False, "error": f"vllm call failed: {e}"}

    text = resp.content
    parsed = extract_json(text)
    if parsed is None:
        return {
            "image": str(image_path),
            "label_hint": label_hint,
            "ok": False,
            "error": "JSON parse failed",
            "raw_text_head": text[:500],
        }
    ok, reason, scores = validate_response(parsed)
    score_vals = list(scores.values())
    return {
        "image": image_path.name,
        "label_hint": label_hint,
        "ok": ok,
        "reason": reason,
        "n_scores": len(scores),
        "score_range": [min(score_vals), max(score_vals)] if score_vals else [None, None],
        "score_distinct_count": len(set(round(v, 2) for v in score_vals)),
        "top3_scores": sorted(scores.items(), key=lambda kv: -kv[1])[:3] if scores else [],
        "explanation": parsed.get("explanation", "")[:120] if isinstance(parsed.get("explanation"), str) else None,
    }


async def main() -> None:
    # Pick 5 diverse Misviz test images
    manifest_path = Path("data/external/Misviz/arxiv2025-misviz/data/misviz_synth/misviz_synth.json")
    img_root = Path("data/external/Misviz/extracted")
    manifest = json.loads(manifest_path.read_text())
    test = [r for r in manifest if r.get("split") == "test"]
    selections = [
        ("clean", lambda r: not r.get("misleader")),
        ("truncated_axis", lambda r: "TRUNCATED_AXIS" in r.get("image_path", "")),
        ("dual_axis", lambda r: "DUAL_AXIS" in r.get("image_path", "")),
        ("3d_distortion", lambda r: "THREE_D" in r.get("image_path", "")),
        ("inverted_choropleth", lambda r: "INVERTED_AXIS_CHOROPLETH" in r.get("image_path", "")),
    ]
    chosen = []
    for label, pred in selections:
        match = next((r for r in test if pred(r) and (img_root / r["image_path"]).exists()), None)
        if match:
            chosen.append((label, img_root / match["image_path"]))

    print(f"Selected {len(chosen)} samples for smoke test\n")
    client = VLLMClient(base_url="http://localhost:8001", model="Qwen/Qwen2.5-VL-7B-Instruct")
    model = "Qwen/Qwen2.5-VL-7B-Instruct"  # base model

    results = []
    for label, img in chosen:
        print(f"Running on {label}: {img.name}", flush=True)
        r = await smoke_test_one(client, img, model, label)
        results.append(r)
        print(f"  ok={r['ok']} reason={r.get('reason', r.get('error', ''))[:80]}", flush=True)
        if r["ok"]:
            print(f"  n_scores={r['n_scores']}  range={r['score_range']}  distinct_vals={r['score_distinct_count']}")
            print(f"  top3: {r['top3_scores']}")
            print(f"  explanation: {r['explanation']}")
        else:
            head = r.get("raw_text_head", "")
            if head:
                print(f"  raw head: {head[:200]}")
        print()

    # Summary
    n_ok = sum(1 for r in results if r["ok"])
    print(f"\n=== SMOKE TEST SUMMARY ===")
    print(f"Total: {len(results)}, OK: {n_ok}, FAILED: {len(results)-n_ok}")
    if n_ok == len(results):
        all_ranges = [r["score_range"] for r in results]
        all_distincts = [r["score_distinct_count"] for r in results]
        print(f"All score ranges: min/max across samples = "
              f"{min(r[0] for r in all_ranges):.3f} to "
              f"{max(r[1] for r in all_ranges):.3f}")
        print(f"Distinct value counts per sample: {all_distincts} "
              f"(higher = more continuous, target >= 6)")
    # Write full results
    out_path = Path("experiments/results/v25_smoke_test.json")
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nFull results: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
