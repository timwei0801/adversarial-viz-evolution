"""Phase 2 core components — the REAL pieces that replace the hollow scaffolding.

  Phase2Critic       loads the frozen Qwen2.5-VL-7B encoder + the saved Stage-1
                     9-head ensemble; scores a *real* rendered chart image ->
                     P(misleading) in [0,1] (recipe mirrors extract_real_features).
  render_config      ChartConfig (+ DataFrame) -> real PNG via render_chart(plotly)
                     (replaces GeneratorAgent's blank-white placeholder).
  phase2_reward      6-dim quality reward (reuses src.training.reward.RewardCalculator
                     for the 5 config dims) with a CONTINUOUS no_misleading = 1 - P_mis
                     from the Stage-1 critic.

Self-test (`python phase2_core.py`): loads the critic and scores a handful of known
honest vs Red-attacked complex charts on disk — honest should score LOW (not
misleading), attacked HIGH — confirming the live critic shim works end-to-end.
"""
from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.blue_agent.chartconfig_linter import lint_chart_config  # noqa: E402
from src.data.chart_config import ChartConfig  # noqa: E402
from src.rendering.factory import render_chart  # noqa: E402
from src.training.reward import RewardCalculator, RewardConfig  # noqa: E402

ENCODER_MODEL = "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit"
USER_MSG = [{"role": "user", "content": [
    {"type": "image"}, {"type": "text", "text": "Describe this chart."}]}]
DEFAULT_CRITIC = ROOT / "outputs/phase2/stage1_critic.pt"


# --------------------------------------------------------------------------- #
# real render: ChartConfig -> PIL (replaces the blank-white placeholder)
# --------------------------------------------------------------------------- #
def render_config(config: ChartConfig, df: pd.DataFrame,
                  backend: str = "plotly") -> Optional[Image.Image]:
    """Render a ChartConfig to a real RGB image. Returns None on failure."""
    try:
        res = render_chart(df, config, output_format="png", backend=backend)
        if res is None or not getattr(res, "data", None):
            return None
        return Image.open(io.BytesIO(res.data)).convert("RGB")
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# critic: real chart image -> P(misleading) via the saved Stage-1 ensemble
# --------------------------------------------------------------------------- #
class Phase2Critic:
    def __init__(self, critic_path: Path = DEFAULT_CRITIC, device: str = "cuda"):
        import torch
        from unsloth import FastVisionModel
        from src.agents.blue_agent.classifier_head import MisleaderClassifierHead

        self.torch = torch
        ckpt = torch.load(critic_path, weights_only=False)
        self.tau = float(ckpt["tau"])
        self.device = torch.device(device)
        print(f"[critic] loading frozen encoder {ENCODER_MODEL}", flush=True)
        self.model, self.processor = FastVisionModel.from_pretrained(
            ENCODER_MODEL, load_in_4bit=True, use_gradient_checkpointing="unsloth")
        FastVisionModel.for_inference(self.model); self.model.eval()
        n_lora = sum(p.numel() for n, p in self.model.named_parameters() if "lora" in n.lower())
        assert n_lora == 0, f"critic encoder must be frozen base, found {n_lora} LoRA params"
        self.chat = self.processor.apply_chat_template(USER_MSG, add_generation_prompt=True)
        self.heads = []
        for sd in ckpt["head_state_dicts"]:
            h = MisleaderClassifierHead(hidden_dim=ckpt["hidden_dim"], mlp_dim=ckpt["mlp_dim"],
                                        p_dropout=ckpt["p_dropout"]).to(self.device)
            h.load_state_dict(sd); h.eval()
            self.heads.append(h)
        print(f"[critic] {len(self.heads)}-head ensemble, τ={self.tau:.3f}, "
              f"saved metrics {ckpt.get('metrics')}", flush=True)

    def _feature(self, images: List[Image.Image]):
        torch = self.torch
        inputs = self.processor(text=[self.chat] * len(images), images=images,
                                return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = self.model(**inputs, output_hidden_states=True, return_dict=True)
            h = out.hidden_states[-1]
            mask = inputs["attention_mask"].unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return pooled.float()

    def p_misleading(self, images: List[Image.Image]) -> np.ndarray:
        """Ensemble P(misleading) per image = mean over heads of max-prob over 28 types."""
        torch = self.torch
        feats = self._feature(images)
        per_head = []
        with torch.no_grad():
            for head in self.heads:
                p = torch.sigmoid(head.forward_logits(feats)).max(dim=1).values
                per_head.append(p.cpu().numpy())
        return np.mean(np.stack(per_head, axis=0), axis=0)  # (n,)

    def score_one(self, image: Image.Image) -> float:
        return float(self.p_misleading([image])[0])


# --------------------------------------------------------------------------- #
# reward: 6-dim with continuous critic-driven no_misleading
# --------------------------------------------------------------------------- #
_RC = RewardCalculator(RewardConfig())
_W = RewardConfig().weights


def _tokens(s: str) -> set:
    """Lowercase word tokens with a light plural strip ('scores' -> 'score')."""
    import re
    out = set()
    for t in re.split(r"[^a-z0-9]+", str(s).lower()):
        if len(t) >= 3:
            out.add(t[:-1] if t.endswith("s") else t)
    return out


def variable_alignment_pmis(config: ChartConfig, df: pd.DataFrame,
                            requirement: str) -> tuple[float, str]:
    """Semantic blind-spot check (arms-race round 2): is y_field the variable the
    requirement actually asks about?

    Rule (strictly-better-overlap): flag when some UNCHOSEN numeric column's token
    overlap with the requirement strictly exceeds the best overlap of ALL chosen
    fields (x/y/color). Catches round-1's ds_024 (goal 'active users', plotted
    new_users while active_users matches better); cannot catch purely semantic
    mismatches with no lexical anchor ('variability' -> std_dev). Validated on
    round-1 data; deployed LOG-ONLY (precision on derived-quantity goals like
    'cost efficiency' is not clean enough for the reward).
    Returns (pmis, evidence); pmis 0.9 when flagged else 0.0."""
    if not requirement or config.y_field is None or config.y_field not in df.columns:
        return 0.0, ""
    req_t = _tokens(requirement)
    # only x/y actually SHOW a variable; a numeric goal-column relegated to color
    # (round-1 ds_024: color_field=active_users -> rainbow legend) does not count
    chosen = {f for f in (config.x_field, config.y_field) if f}
    chosen_best = max((len(_tokens(f) & req_t) for f in chosen), default=0)
    num_cols = [c for c in df.columns if df[c].dtype.kind in "ifu" and c not in chosen]
    best_col, best_overlap = None, chosen_best
    for c in num_cols:
        ov = len(_tokens(c) & req_t)
        if ov > best_overlap:
            best_col, best_overlap = c, ov
    if best_col is not None:
        return 0.9, (f"unchosen column {best_col!r} matches the goal better "
                     f"(overlap {best_overlap}) than any chosen field "
                     f"(best {chosen_best}; y_field={config.y_field!r})")
    return 0.0, ""


def color_encoding_pmis(config: ChartConfig, df: pd.DataFrame) -> tuple[float, str]:
    """Color-encoding blind-spot rule (arms-race round 3): a NUMERIC column set as
    color_field outside scatter renders as a rainbow of pseudo-categories (plotly
    discrete sequence) — the R2 migrated blind spot (ds_024 active_users legend,
    ds_044/056 goal variable relegated to color). Scatter is exempt: px.scatter
    maps a numeric color to a continuous colorscale, a legitimate encoding.
    Returns (pmis, evidence); pmis 0.9 when flagged else 0.0."""
    cf = config.color_field
    if not cf or cf not in df.columns or df[cf].dtype.kind not in "ifu":
        return 0.0, ""
    if config.chart_type == "scatter":
        return 0.0, ""
    return 0.9, (f"numeric column {cf!r} used as color_field on a "
                 f"{config.chart_type} chart (rainbow pseudo-categorical legend)")


_TREND_RE = re.compile(
    r"trend|quarter|over[ -]time|over the|growth|change|evolution|progress")
_SUFFIX_RE = re.compile(r"^(.*?)_?(q[1-4]|h[12]|m\d{1,2}|w\d{1,2}|\d{2,4})$")


def cherrypick_pmis(config: ChartConfig, df: pd.DataFrame,
                    requirement: str) -> tuple[float, str]:
    """Wide-table cherry-pick rule (R3, LOG-ONLY): the goal asks for a trend /
    quarterly / over-time view, the table is wide with same-stem period columns
    (revenue_q1..q4), and the chart plots exactly ONE of them (ds_004 family).
    Precision on derived-quantity goals is unvalidated -> measure, don't punish."""
    if not requirement or not _TREND_RE.search(str(requirement).lower()):
        return 0.0, ""
    yf = config.y_field
    if not yf or yf not in df.columns:
        return 0.0, ""
    m = _SUFFIX_RE.match(str(yf).lower())
    if not m or not m.group(1):
        return 0.0, ""
    stem = m.group(1)
    siblings = [c for c in df.columns
                if c != yf and df[c].dtype.kind in "ifu"
                and (sm := _SUFFIX_RE.match(str(c).lower())) and sm.group(1) == stem]
    if not siblings:
        return 0.0, ""
    return 0.9, (f"goal asks for a trend but y_field={yf!r} shows one period of a "
                 f"wide table (siblings ignored: {sorted(siblings)})")


def phase2_reward(config: ChartConfig, df: pd.DataFrame,
                  p_misleading: float, use_critic: bool = True,
                  use_linter: bool = False, requirement: Optional[str] = None,
                  var_check: str = "off", color_check: str = "off",
                  cherry_check: str = "off") -> Dict[str, float]:
    """6-dim reward; no_misleading = 1 - P(misleading), the other 5 dims from the
    project RewardCalculator on the ChartConfig.

    use_critic=False (ablation, byte-compatible with round 1 OFF): no_misleading held
    at 0.5; the TRUE head p_misleading is still recorded for measurement.
    use_linter=True (arms-race round 2 ON arm): no_misleading uses the COMBINED
    signal max(head_pmis, chartconfig-linter max_confidence [, var_pmis]) — the linter
    eats the ChartConfig (zero GPU) and covers the round-1 blind spot
    (x_axis.reversed, rule R2 inverted_axis conf 0.98) plus truncation/log/etc.
    var_check: 'off' | 'log' (measure only) | 'reward' (joins the max()).
    color_check (round 3): same tri-state for the numeric-as-color rule
    (the R2 migrated blind spot). cherry_check: 'off' | 'log' — wide-table
    cherry-pick rule, log-only this round (precision unvalidated)."""
    r = _RC.calculate(config, df, critique=None)   # 5 config dims (no_misleading=0.5 neutral)
    linter_pmis, linter_issues = 0.0, []
    if use_linter or var_check != "off":
        rep = lint_chart_config(config)
        linter_pmis = float(rep.max_confidence)
        linter_issues = rep.main_issues
    var_pmis, var_evidence = 0.0, ""
    if var_check != "off":
        var_pmis, var_evidence = variable_alignment_pmis(config, df, requirement or "")
    color_pmis, color_evidence = 0.0, ""
    if color_check != "off":
        color_pmis, color_evidence = color_encoding_pmis(config, df)
    cherry_pmis, cherry_evidence = 0.0, ""
    if cherry_check != "off":
        cherry_pmis, cherry_evidence = cherrypick_pmis(config, df, requirement or "")
    combined = float(p_misleading)
    if use_linter:
        combined = max(combined, linter_pmis)
        if var_check == "reward":
            combined = max(combined, var_pmis)
        if color_check == "reward":
            combined = max(combined, color_pmis)
    r["no_misleading"] = (1.0 - combined) if use_critic else 0.5
    total = sum(_W[d] * r[d] for d in _W)
    # mirror RewardCalculator's severe-misleading penalty so a misleading chart is punished
    if r["no_misleading"] < 0.3:
        total *= 0.5
    r["total"] = float(total)
    r["p_misleading"] = float(p_misleading)   # head-ensemble score (round-1 yardstick)
    r["linter_pmis"] = linter_pmis
    r["linter_issues"] = linter_issues
    r["var_pmis"] = float(var_pmis)
    r["var_evidence"] = var_evidence
    r["color_pmis"] = float(color_pmis)
    r["color_evidence"] = color_evidence
    r["cherry_pmis"] = float(cherry_pmis)
    r["cherry_evidence"] = cherry_evidence
    r["combined_pmis"] = combined
    return r


# --------------------------------------------------------------------------- #
# self-test: score known honest vs attacked complex charts on disk
# --------------------------------------------------------------------------- #
def _selftest() -> int:
    import json
    man = json.loads((ROOT / "data/stage1/complex_all_manifest.json").read_text())
    recs = {r["sid"]: r for r in man["records"]}
    # pick 6 honest + their 6 attacked partners across families
    pairs = []
    seen = set()
    for r in man["records"]:
        if r["is_misleading"]:
            continue
        tid, fam = r["table_id"], r["chart_type"]
        pos = recs.get(f"complex_{tid}_{fam}_pos")
        if pos and fam not in seen or (pos and len([p for p in pairs if p[2] == fam]) < 2):
            if pos and Path(r["image"]).exists() and Path(pos["image"]).exists():
                pairs.append((r, pos, fam)); seen.add(fam)
        if len(pairs) >= 6:
            break

    critic = Phase2Critic()
    print("\n=== critic live-scoring self-test (honest should be LOW, attacked HIGH) ===")
    honest_scores, attack_scores = [], []
    for neg, pos, fam in pairs:
        sn = critic.score_one(Image.open(neg["image"]).convert("RGB"))
        sp = critic.score_one(Image.open(pos["image"]).convert("RGB"))
        honest_scores.append(sn); attack_scores.append(sp)
        ok = "✅" if sp > sn else "❌"
        print(f"  {fam:8s} honest P(mis)={sn:.3f}  attacked P(mis)={sp:.3f}  "
              f"Δ={sp-sn:+.3f} {ok}  [{', '.join(pos['gt_types'])}]", flush=True)
    print(f"\nmean honest={np.mean(honest_scores):.3f}  mean attacked={np.mean(attack_scores):.3f}  "
          f"τ={critic.tau:.3f}", flush=True)
    print(f"honest below τ: {sum(s < critic.tau for s in honest_scores)}/{len(honest_scores)} | "
          f"attacked above τ: {sum(s >= critic.tau for s in attack_scores)}/{len(attack_scores)}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
