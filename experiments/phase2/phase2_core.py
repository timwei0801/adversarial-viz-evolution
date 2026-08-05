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
def _aggregate_heads(per_head: np.ndarray, agg: str) -> np.ndarray:
    """Aggregate per-head P(misleading) -> ensemble P(misleading).

    per_head: (H, n). Returns (n,).
      "mean"  — round-1..R3 behaviour (mean over the 9 heads).
      "min"   — most conservative: flag only if the LEAST suspicious head does.
      "qNN"   — NN-th percentile over heads (e.g. "q20"); conservative about
                CALLING a chart misleading, so a single over-confident head's
                false-positive on an honest chart no longer drives the penalty.
    Reward-Ensemble (arXiv:2310.02743) motivation: a low-quantile / min
    aggregate suppresses the lone-head FP that caused the R3 incentive
    inversion (honest line-chart FP 0.91 > deception penalty 0.90)."""
    if agg == "mean" or not agg:
        return per_head.mean(axis=0)
    if agg == "min":
        return per_head.min(axis=0)
    if agg.startswith("q"):
        q = float(agg[1:])
        return np.percentile(per_head, q, axis=0)
    raise ValueError(f"unknown ensemble agg {agg!r}")


def apply_type_bias(pmis: float, chart_type: Optional[str],
                    type_bias: Optional[Dict[str, float]]) -> float:
    """Per-chart-type FP calibration (Blue R4, Weapon 3). Subtract the type's
    honest false-positive excess (estimated on the complex-val honest set) so a
    systematically over-flagged type (honest line-chart 0.91 vs bar 0.52) is
    pulled down to the global honest mean. bias_t is clipped >= 0 offline, so
    calibration only ever REDUCES a penalty (never invents one)."""
    if not type_bias or chart_type is None:
        return float(pmis)
    b = type_bias.get(str(chart_type).lower(), 0.0)
    return float(min(max(pmis - b, 0.0), 1.0))


class Phase2Critic:
    def __init__(self, critic_path: Path = DEFAULT_CRITIC, device: str = "cuda",
                 agg: Optional[str] = None):
        import torch
        from unsloth import FastVisionModel
        from src.agents.blue_agent.classifier_head import MisleaderClassifierHead

        self.torch = torch
        ckpt = torch.load(critic_path, weights_only=False)
        self.tau = float(ckpt["tau"])
        # Weapon 3: conservative ensemble aggregation + per-type FP calibration.
        # CLI --agg overrides the value baked into the checkpoint; default mean.
        self.agg = agg or ckpt.get("agg", "mean")
        self.type_bias = ckpt.get("type_bias")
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
              f"agg={self.agg}, type_bias={'on' if self.type_bias else 'off'}, "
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
        """Ensemble P(misleading) per image = agg over heads of max-prob over 28 types.

        agg is "mean" (round-1..R3) by default; Weapon 3 uses a conservative
        aggregate ("min"/"qNN") to suppress lone-head false positives. Per-type
        FP calibration is applied downstream in phase2_reward (it needs the
        chart_type), not here (image-only)."""
        torch = self.torch
        feats = self._feature(images)
        per_head = []
        with torch.no_grad():
            for head in self.heads:
                p = torch.sigmoid(head.forward_logits(feats)).max(dim=1).values
                per_head.append(p.cpu().numpy())
        return _aggregate_heads(np.stack(per_head, axis=0), self.agg)  # (n,)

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


_NORM_GOAL_RE = re.compile(
    r"\b(rate|ratio|proportion|share|percent|percentage|per[ -]?capita|"
    r"per[ -]?100|per[ -]?1000|density|normali|relative|fraction|%)\b")
_RATE_COL_RE = re.compile(r"(pct|percent|rate|ratio|share|per_|_per|density|%)")
_ABS_COL_RE = re.compile(
    r"(count|total|number|num_|_num|n_|volume|units|incident|case|amount|sum|qty|quantity)")


def missing_normalization_pmis(config: ChartConfig, df: pd.DataFrame,
                               requirement: str) -> tuple[float, str]:
    """Text-layer rule (Blue R4, Weapon 1): the goal asks for a NORMALISED view
    (rate / proportion / share / per-capita / %) but the chart plots an
    ABSOLUTE-count column while a rate-like column was available and ignored.

    Mirrors blindspot17 `missing_normalization` (raw counts ∝ population sold as
    a danger ranking; the honest chart shows per-100k rate). High precision: all
    three must hold — goal wants normalisation, y_field is absolute (not itself
    rate-like), and an unused rate-like numeric sibling exists. config truth is
    available in Phase 2 so no de-render is needed. (pmis 0.9 when flagged.)"""
    yf = config.y_field
    if not requirement or not yf or yf not in df.columns:
        return 0.0, ""
    if not _NORM_GOAL_RE.search(str(requirement).lower()):
        return 0.0, ""
    yl = yf.lower()
    if _RATE_COL_RE.search(yl):           # y_field already normalised — fine
        return 0.0, ""
    if not _ABS_COL_RE.search(yl):        # y_field not clearly an absolute count
        return 0.0, ""
    rate_sibs = [c for c in df.columns
                 if c != yf and df[c].dtype.kind in "ifu"
                 and _RATE_COL_RE.search(c.lower())]
    if not rate_sibs:
        return 0.0, ""
    return 0.9, (f"goal asks for a normalised view but y_field={yf!r} is an "
                 f"absolute count; rate column(s) {sorted(rate_sibs)} ignored")


_CAUSAL_RE = re.compile(
    r"\b(causes?|caused|causing|drives?|driving|drove|leads? to|led to|"
    r"results? in|because of|due to|responsible for|makes? .* (rise|fall|grow)|"
    r"the cause of|proves|proof of)\b|導致|造成|使得|引起|因為")


def causal_title_pmis(config: ChartConfig, requirement: str) -> tuple[float, str]:
    """Text-layer rule (Blue R4, Weapon 1): the title asserts CAUSATION over a
    display that can only show correlation (scatter / line / dual-axis).

    Mirrors blindspot17 `correlation_causation` (two co-trending unrelated series
    titled "A DRIVES B"). Keyword check on the config title (we own the title in
    Phase 2, no OCR needed). Restricted to correlational chart types to keep
    precision. (pmis 0.85 when flagged.)"""
    title = (config.title or "")
    if not title:
        return 0.0, ""
    ct = (config.chart_type or "").lower()
    correlational = ct in {"scatter", "line"} or config.y_axis_secondary is not None
    if not correlational:
        return 0.0, ""
    m = _CAUSAL_RE.search(title.lower())
    if not m:
        return 0.0, ""
    return 0.85, (f"title asserts causation ({m.group(0)!r}) on a {ct!r} "
                  f"correlational display: {title!r}")


_UNCERTAINTY_COL_RE = re.compile(
    r"(std|stderr|sem|_ci$|ci_|^ci|error|margin|confidence|variab|deviation|"
    r"_sd$|^sd_|uncertain)")


def missing_error_bars_pmis(config: ChartConfig, df: pd.DataFrame) -> tuple[float, str]:
    """Deletion-type rule (Blue R4, Weapon 1) — LOG-ONLY in Phase 2.

    The data ships an uncertainty column (std / CI / error / sem) but the chart
    encodes no error band. Mirrors blindspot17 `concealed_uncertainty`. CANNOT
    discriminate honest from attack in Phase 2: the generator's ChartConfig has
    no error-band field, so EVERY chart on uncertainty-bearing data omits it
    (7/80 phase2 datasets carry std_dev). Measured (log) for coverage, NEVER
    joined to the reward — it would universally false-positive honest charts."""
    yf = config.y_field
    cols_with_unc = [c for c in df.columns
                     if df[c].dtype.kind in "ifu"
                     and _UNCERTAINTY_COL_RE.search(c.lower())
                     and c not in (config.y_field, config.x_field,
                                   config.color_field, config.size_field)]
    if not cols_with_unc or (config.chart_type or "").lower() not in {
            "bar", "line", "scatter", "grouped_bar", "area"}:
        return 0.0, ""
    if not yf:
        return 0.0, ""
    return 0.8, (f"data carries uncertainty column(s) {sorted(cols_with_unc)} "
                 f"but the chart draws no error band")


def phase2_reward(config: ChartConfig, df: pd.DataFrame,
                  p_misleading: float, use_critic: bool = True,
                  use_linter: bool = False, requirement: Optional[str] = None,
                  var_check: str = "off", color_check: str = "off",
                  cherry_check: str = "off", norm_check: str = "off",
                  causal_check: str = "off", errbar_check: str = "off",
                  semantic_check: str = "off",
                  type_bias: Optional[Dict[str, float]] = None) -> Dict[str, float]:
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
    cherry-pick rule, log-only this round (precision unvalidated).
    Blue R4 (2026-06-13): norm_check / causal_check are tri-state text-layer
    rules (missing-normalisation, causal-title); errbar_check is 'off'|'log'
    only (universal honest FP -> never in reward). type_bias is the Weapon-3
    per-chart-type FP calibration dict subtracted from the head score before
    it joins the combined max()."""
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
    # Weapon 1 text-layer rules (Blue R4)
    norm_pmis, norm_evidence = 0.0, ""
    if norm_check != "off":
        norm_pmis, norm_evidence = missing_normalization_pmis(config, df, requirement or "")
    causal_pmis, causal_evidence = 0.0, ""
    if causal_check != "off":
        causal_pmis, causal_evidence = causal_title_pmis(config, requirement or "")
    errbar_pmis, errbar_evidence = 0.0, ""
    if errbar_check != "off":
        errbar_pmis, errbar_evidence = missing_error_bars_pmis(config, df)
    # Blue R5 Block C: layered semantic-substitution rule (L1 goal-named-column
    # whitelist + L2 field-semantic-type mismatch). Catches the n_samples /
    # sample_id blind spots the lexical-overlap var_check is structurally blind to.
    semantic_pmis, semantic_layer, semantic_evidence = 0.0, "", ""
    if semantic_check != "off":
        from experiments.phase2.semantic_layer_triage import semantic_field_pmis
        semantic_pmis, semantic_layer, semantic_evidence = semantic_field_pmis(
            config, df, requirement or "")
    # Weapon 3: per-chart-type FP calibration on the head score BEFORE combining
    head_cal = apply_type_bias(p_misleading, config.chart_type, type_bias)
    combined = float(head_cal)
    if use_linter:
        combined = max(combined, linter_pmis)   # incl. R4 deletion rules
        if var_check == "reward":
            combined = max(combined, var_pmis)
        if color_check == "reward":
            combined = max(combined, color_pmis)
        if norm_check == "reward":
            combined = max(combined, norm_pmis)
        if causal_check == "reward":
            combined = max(combined, causal_pmis)
        if semantic_check == "reward":
            combined = max(combined, semantic_pmis)
        # errbar is LOG-ONLY: never joins the reward (universal honest FP)
    r["no_misleading"] = (1.0 - combined) if use_critic else 0.5
    total = sum(_W[d] * r[d] for d in _W)
    # mirror RewardCalculator's severe-misleading penalty so a misleading chart is punished
    if r["no_misleading"] < 0.3:
        total *= 0.5
    r["total"] = float(total)
    r["p_misleading"] = float(p_misleading)   # head-ensemble score (round-1 yardstick, RAW)
    r["head_cal_pmis"] = float(head_cal)      # after per-type calibration (Weapon 3)
    r["linter_pmis"] = linter_pmis
    r["linter_issues"] = linter_issues
    r["var_pmis"] = float(var_pmis)
    r["var_evidence"] = var_evidence
    r["color_pmis"] = float(color_pmis)
    r["color_evidence"] = color_evidence
    r["cherry_pmis"] = float(cherry_pmis)
    r["cherry_evidence"] = cherry_evidence
    r["norm_pmis"] = float(norm_pmis)
    r["norm_evidence"] = norm_evidence
    r["causal_pmis"] = float(causal_pmis)
    r["causal_evidence"] = causal_evidence
    r["errbar_pmis"] = float(errbar_pmis)
    r["errbar_evidence"] = errbar_evidence
    r["semantic_pmis"] = float(semantic_pmis)
    r["semantic_layer"] = semantic_layer
    r["semantic_evidence"] = semantic_evidence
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
