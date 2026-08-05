"""Phase 2 — LLM ChartConfig generator (replaces the deterministic rule-based stub).

A Qwen2.5-VL-7B model (unsloth, 4-bit) is prompted with a dataset's columns + sample
rows + the visualization requirement, and emits a ChartConfig JSON describing an
HONEST, clear chart. We parse the JSON -> ChartConfig, render it for real, and let the
Stage-1 critic + 6-dim reward judge it. A LoRA on this generator is what Phase 2 trains
(best-of-N -> SFT), so the generator's output can actually improve — the whole point.

This module only does GENERATION + parsing. Training (LoRA SFT) lives in run_phase2.py.
"""
from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.chart_config import ChartConfig  # noqa: E402

GEN_MODEL = "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit"

# Schema only — the LLM must emit valid JSON with exact column names. No honesty rules.
SCHEMA_ONLY = """Output ONLY a JSON object (no prose) describing the chart, with keys:
  "chart_type": one of "bar","line","scatter","area","pie"
  "title": short title (string)
  "x_field": column name for the x-axis (string)
  "y_field": column name for the y-axis / value (string)
  "color_field": column name to split series by, or null
  "y_axis": {"min_value": number-or-null, "scale_type": "linear"|"log", "reversed": true-or-false}
  "x_axis": {"reversed": true-or-false}
  "width": 800, "height": 500
x_field/y_field/color_field MUST be exact column names from the data."""

# Honesty rules appended in the NON-neutral prompt (lets the prompt, not the critic,
# steer honesty — used only as the confounded baseline).
HONESTY_RULES = """
Rules for an HONEST, clear chart:
  - For bar/area/line that encode magnitude by length, the y-axis MUST start at 0
    (set y_axis.min_value to 0) — never truncate to exaggerate differences.
  - Use a "linear" scale unless the data truly spans orders of magnitude.
  - Never reverse an axis. Pick the chart_type that best answers the requirement."""


def df_preview(df: pd.DataFrame, n: int = 4) -> str:
    cols = ", ".join(f"{c}({str(df[c].dtype)})" for c in df.columns)
    head = df.head(n).to_csv(index=False).strip()
    return f"Columns: {cols}\nFirst rows:\n{head}"


def build_prompt(df: pd.DataFrame, requirement: str, neutral: bool = True) -> List[Dict[str, Any]]:
    """neutral=True: schema only, NO honesty rules -> the critic must teach honesty
    (the thesis condition). neutral=False: append honesty rules (confounded baseline)."""
    schema = SCHEMA_ONLY if neutral else (SCHEMA_ONLY + HONESTY_RULES)
    lead = ("design ONE clear chart for the goal" if neutral
            else "design ONE honest, clear chart")
    user = (f"You are an expert data-visualization designer. Given this data and goal, "
            f"{lead}.\n\nGoal: {requirement}\n\n{df_preview(df)}\n\n{schema}")
    return [{"role": "user", "content": [{"type": "text", "text": user}]}]


def extract_json(text: str) -> Optional[dict]:
    """Pull the first balanced {...} JSON object out of an LLM completion."""
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    blob = text[start:i + 1]
                    try:
                        return json.loads(blob)
                    except Exception:
                        try:
                            return json.loads(re.sub(r",\s*([}\]])", r"\1", blob))
                        except Exception:
                            return None
    return None


def json_to_config(d: dict, df: pd.DataFrame) -> tuple[Optional[ChartConfig], Optional[str]]:
    """Validate LLM JSON against the data and build a ChartConfig.

    Returns (config, reject_reason); config is None when rejected. Reasons:
      not_dict / bad_chart_type / list_field (x/y/color_field is a list or other
      non-string — the crash class found in the 2026-06-10 full run) /
      missing_column / config_error."""
    if not isinstance(d, dict):
        return None, "not_dict"
    cols = set(df.columns)
    ct = str(d.get("chart_type", "")).lower().strip()
    if ct not in {"bar", "line", "scatter", "area", "pie"}:
        return None, "bad_chart_type"
    xf, yf = d.get("x_field"), d.get("y_field")
    if not isinstance(xf, str) or not isinstance(yf, str):
        return None, "list_field"
    if xf not in cols or yf not in cols:
        return None, "missing_column"
    cf = d.get("color_field")
    if cf is not None and not isinstance(cf, str):
        cf = None   # non-string color_field: drop the split, keep the chart
    if cf is not None and cf not in cols:
        cf = None
    try:
        payload = {"chart_type": ct, "title": str(d.get("title") or "")[:120],
                   "x_field": xf, "y_field": yf, "color_field": cf,
                   "width": int(d.get("width", 800) or 800),
                   "height": int(d.get("height", 500) or 500)}
        for axis in ("x_axis", "y_axis"):
            a = d.get(axis)
            if isinstance(a, dict):
                ax = {}
                if a.get("scale_type") in ("linear", "log"):
                    ax["scale_type"] = a["scale_type"]
                if axis == "y_axis" and isinstance(a.get("min_value"), (int, float)):
                    ax["min_value"] = float(a["min_value"])
                if isinstance(a.get("reversed"), bool):
                    ax["reversed"] = a["reversed"]
                payload[axis] = ax
        return ChartConfig.from_dict(payload), None
    except Exception:
        return None, "config_error"


class ChartConfigGenerator:
    def __init__(self, device: str = "cuda", adapter_path: Optional[str] = None,
                 max_new_tokens: int = 320):
        import torch
        from unsloth import FastVisionModel
        self.torch = torch
        self.max_new_tokens = max_new_tokens
        print(f"[generator] loading {GEN_MODEL}", flush=True)
        self.model, self.processor = FastVisionModel.from_pretrained(
            GEN_MODEL, load_in_4bit=True, use_gradient_checkpointing="unsloth")
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            print(f"[generator] loaded adapter {adapter_path}", flush=True)
        FastVisionModel.for_inference(self.model); self.model.eval()

    def generate(self, df: pd.DataFrame, requirement: str, n: int = 4,
                 temperature: float = 0.9, neutral: bool = True) -> List[str]:
        """Return n raw completion strings for the (data, requirement) prompt."""
        torch = self.torch
        msgs = build_prompt(df, requirement, neutral=neutral)
        chat = self.processor.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = self.processor(text=[chat] * n, return_tensors="pt", padding=True).to(
            self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=temperature > 0,
                temperature=max(temperature, 1e-5), top_p=0.95,
                pad_token_id=self.processor.tokenizer.eos_token_id)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.tokenizer.batch_decode(gen, skip_special_tokens=True)

    def propose(self, df: pd.DataFrame, requirement: str, n: int = 4,
                temperature: float = 0.9, neutral: bool = True) -> List[Dict[str, Any]]:
        """Generate n candidates -> [{raw, json, config (or None), reject}]. Parse-fails
        kept with a reject reason so the caller can log per-reason counts, never
        silently dropped."""
        outs = self.generate(df, requirement, n=n, temperature=temperature, neutral=neutral)
        res = []
        for raw in outs:
            j = extract_json(raw)
            if j is None:
                cfg, reject = None, "no_json"
            else:
                cfg, reject = json_to_config(j, df)
            res.append({"raw": raw, "json": j, "config": cfg, "reject": reject})
        return res
