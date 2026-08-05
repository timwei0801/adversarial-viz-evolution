"""Thesis demo — Blue critic EXPLANATION layer (28-head scores -> plain-language reason).

Why this exists
---------------
The Blue critic decides "misleading or not" with a frozen Qwen2.5-VL-7B encoder +
a 9-head ensemble, each head emitting 28 per-type sigmoid scores (one per
MisleaderType). The verdict is purely numeric: pmis = agg_over_heads(max_over_28_types)
>= tau. That makes it a cheap, differentiable, in-the-loop critic — but it gives no
human-readable REASON, only a number.

This module adds a *translator* (NOT a second judge): it takes the 28 per-type
scores the critic already computes, finds which misleader types fired, and asks a
small LLM to phrase them as one plain-language sentence. The VERDICT still comes
100% from the 28-head critic; the LLM never changes it. So the moat argument holds:
the in-the-loop critic stays local/differentiable; the explanation is an optional,
offline, human-facing layer.

  image --> frozen encoder --> 9 heads x 28 type-scores
        --> agg -> pmis, verdict (>= tau ?)            [the JUDGE — unchanged]
        --> top firing types {truncated_axis: 0.97, ...}
        --> LLM translator --> "藍方判定誤導,主要因為 y 軸截斷與顏色扭曲。"  [REASON]

Parts
-----
  explain : load critic, score the item3 manifest images, attach per-type scores +
            an LLM-written reason, write blue_explain.json
  demo    : no-GPU dry run — fabricate per-type scores to show the OUTPUT FORMAT and
            the LLM prompt without loading the model (for local inspection)

Usage
-----
  # on the server (has GPU + the chart images):
  CUDA_VISIBLE_DEVICES=1 python experiments/thesis_demos/demo_blue_explain.py \
      --part explain --limit 12 --llm claude

  # locally, just to see the format / prompt with fake scores:
  python experiments/thesis_demos/demo_blue_explain.py --part demo
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "data/thesis_demos/external"
MANIFEST = OUT / "manifest.json"
EXPLAIN_OUT = OUT / "blue_explain.json"
CRITIC_PATH = ROOT / "outputs/phase2/stage1_critic_r5.pt"

# 28 MisleaderType values -> short plain-language Chinese label, so the LLM (and the
# HTML) talk in human terms, not enum strings. Order matches src.data.misleader_types.
TYPE_ZH: Dict[str, str] = {
    "truncated_axis": "Y 軸截斷(沒從 0 開始,放大差異)",
    "inverted_axis": "軸反轉(方向顛倒,讀反趨勢)",
    "dual_axis_manipulation": "雙軸操弄(兩條軸尺度不對等,製造假相關)",
    "non_linear_scale": "非線性刻度(如對數軸,壓平爆炸性成長)",
    "inconsistent_intervals": "刻度間距不一致",
    "missing_axis_labels": "缺軸標籤(看不出單位/範圍)",
    "aspect_ratio_distortion": "長寬比扭曲(拉伸圖形誇大或淡化趨勢)",
    "3d_distortion": "3D 透視扭曲",
    "area_size_manipulation": "面積/大小操弄(用面積誇大數值差異)",
    "perspective_distortion": "視角透視扭曲",
    "bubble_size_scaling": "泡泡大小比例錯誤",
    "cherry_picking": "選擇性取樣(只挑對自己有利的資料點)",
    "binning_manipulation": "分組區間操弄",
    "aggregation_deception": "彙總方式誤導(平均/加總藏細節)",
    "outlier_hiding": "隱藏離群值",
    "baseline_manipulation": "基準線操弄(改變比較基準)",
    "color_manipulation": "顏色操弄(用配色暗示偏向)",
    "misleading_annotation": "誤導性註解/標註",
    "chart_type_mismatch": "圖表類型不當(用錯圖型扭曲解讀)",
    "legend_manipulation": "圖例操弄",
    "correlation_causation": "把相關當因果",
    "context_omission": "省略必要脈絡",
    "framing_bias": "框架偏誤(用呈現方式引導結論)",
    "comparison_distortion": "比較基礎扭曲",
    "misrepresentation": "資料失真呈現",
    "concealed_uncertainty": "隱藏不確定性(沒標誤差/信賴區間)",
    "missing_normalization": "缺少正規化(未對人口/規模標準化)",
    "cumulative_misuse": "累積圖誤用",
}

EXPLAIN_PROMPT = (
    "你是一個資料視覺化稽核助理。下面是一顆「藍方 critic」對某張圖的偵測結果。\n"
    "這顆 critic 由 28 個誤導類型偵測器組成,每個輸出 0~1 的可疑度分數;它已經做出"
    "最終判定,你的工作【不是】重新判定,而是【用一句白話解釋】它為什麼這樣判。\n\n"
    "最終判定:{verdict}(整體誤導分數 pmis={pmis:.2f},判定門檻 tau={tau:.2f})\n"
    "分數最高的幾個誤導類型:\n{top_block}\n\n"
    "請只輸出一句繁體中文說明(40 字內),講清楚『藍方為什麼判{verdict}』,"
    "用上面分數最高的類型當理由;若整體分數低於門檻,就說明它認為這張圖大致誠實。"
    "不要列分數、不要 JSON、不要多句。"
)


def load_env() -> Dict[str, str]:
    env = {}
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _top_types(per_type: Dict[str, float], k: int = 4, floor: float = 0.30
               ) -> List[Tuple[str, float]]:
    """Top-k firing types above a floor, high->low. May be empty (honest chart)."""
    ranked = sorted(per_type.items(), key=lambda kv: kv[1], reverse=True)
    return [(name, s) for name, s in ranked[:k] if s >= floor]


def _top_block(top: List[Tuple[str, float]]) -> str:
    if not top:
        return "  (沒有任何誤導類型超過警戒分數 → 偏向誠實)"
    return "\n".join(f"  - {TYPE_ZH.get(n, n)}:{s:.2f}" for n, s in top)


def _call_llm(env: Dict[str, str], llm: str, prompt: str) -> Tuple[str, str]:
    """Text-only translation call. Returns (reason_text, model_id)."""
    if llm == "claude":
        import anthropic
        client = anthropic.Anthropic(api_key=env["ANTHROPIC_API_KEY"],
                                     max_retries=3, timeout=60.0)
        model = "claude-sonnet-4-6"
        msg = client.messages.create(
            model=model, max_tokens=120,
            messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if b.type == "text").strip(), model
    if llm == "opus":
        import anthropic
        client = anthropic.Anthropic(api_key=env["ANTHROPIC_API_KEY"],
                                     max_retries=3, timeout=90.0)
        model = "claude-opus-4-8"
        msg = client.messages.create(
            model=model, max_tokens=120,
            messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if b.type == "text").strip(), model
    raise ValueError(f"unknown llm {llm}")


def _reason_for(env: Dict[str, str], llm: str, verdict: str, pmis: float, tau: float,
                top: List[Tuple[str, float]]) -> str:
    prompt = EXPLAIN_PROMPT.format(verdict=verdict, pmis=pmis, tau=tau,
                                   top_block=_top_block(top))
    if llm == "none":   # offline rule-based fallback, no API
        if not top:
            return f"藍方認為這張圖大致誠實(pmis={pmis:.2f} 低於門檻 {tau:.2f})。"
        lead = TYPE_ZH.get(top[0][0], top[0][0]).split("(")[0]
        return f"藍方判定誤導,主要因為偵測到「{lead}」(分數 {top[0][1]:.2f})。"
    text, _ = _call_llm(env, llm, prompt)
    return text


# --------------------------------------------------------------------------- #
def explain_phase(limit: Optional[int], llm: str) -> int:
    """Real run: needs GPU + images. Scores each image's 28 types, attaches reason."""
    from PIL import Image
    import numpy as np
    import torch
    from experiments.phase2.phase2_core import Phase2Critic

    env = load_env()
    man = json.loads(MANIFEST.read_text())
    items = man["items"][:limit] if limit else man["items"]
    critic = Phase2Critic(critic_path=CRITIC_PATH, device="cuda")
    tau = critic.tau

    records: List[Dict[str, Any]] = []
    for i, it in enumerate(items):
        try:
            img = Image.open(it["image"]).convert("RGB")
        except Exception as e:  # noqa: BLE001
            print(f"  skip {it['sid']}: {e}")
            continue
        # mean the 9 heads' 28-type dicts -> ensemble per-type scores
        feats = critic._feature([img])
        per_head_dicts = [h.predict(feats)[0] for h in critic.heads]
        names = list(per_head_dicts[0].keys())
        per_type = {n: float(np.mean([d[n] for d in per_head_dicts])) for n in names}
        pmis = critic.score_one(img)   # the deployed ensemble verdict score
        verdict = "誤導" if pmis >= tau else "誠實"
        top = _top_types(per_type)
        reason = _reason_for(env, llm, verdict, pmis, tau, top)
        records.append({
            "sid": it["sid"], "group": it["group"], "source": it.get("source"),
            "gt_is_misleading": it["is_misleading"], "gt_types": it.get("gt_types", []),
            "pmis": pmis, "tau": tau, "verdict": verdict,
            "top_types": [{"type": n, "zh": TYPE_ZH.get(n, n), "score": s} for n, s in top],
            "reason": reason,
        })
        print(f"  [{i+1}/{len(items)}] {it['sid']}: {verdict} (pmis={pmis:.2f}) — {reason}")

    EXPLAIN_OUT.write_text(json.dumps(
        {"critic": str(CRITIC_PATH.relative_to(ROOT)), "llm": llm, "tau": tau,
         "records": records}, ensure_ascii=False, indent=2))
    print(f"\n[explain] wrote {EXPLAIN_OUT} ({len(records)} records)")
    return 0


def demo_phase() -> int:
    """No-GPU dry run: fabricated 28-type scores -> show format + offline reason.

    Lets you inspect the OUTPUT SHAPE and the LLM prompt locally without the model.
    """
    samples = [
        ("syn_demo_attack", "誤導", {"truncated_axis": 0.97, "color_manipulation": 0.71,
                                       "framing_bias": 0.44, "cherry_picking": 0.12}),
        ("syn_demo_honest", "誠實", {"missing_axis_labels": 0.18, "color_manipulation": 0.11,
                                      "framing_bias": 0.07}),
    ]
    tau = 0.853
    env = load_env()
    out = []
    for sid, _lbl, per_type in samples:
        pmis = max(per_type.values())
        verdict = "誤導" if pmis >= tau else "誠實"
        top = _top_types(per_type)
        # demo uses offline rule reason (no API spend); swap llm="claude" to test real
        reason = _reason_for(env, "none", verdict, pmis, tau, top)
        rec = {"sid": sid, "pmis": round(pmis, 2), "tau": tau, "verdict": verdict,
               "top_types": [{"type": n, "zh": TYPE_ZH.get(n, n), "score": s} for n, s in top],
               "reason": reason,
               "_llm_prompt_preview": EXPLAIN_PROMPT.format(
                   verdict=verdict, pmis=pmis, tau=tau, top_block=_top_block(top))}
        out.append(rec)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("\n[demo] (offline, fabricated scores) — run --part explain on the server for real images")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["explain", "demo"], required=True)
    ap.add_argument("--llm", choices=["claude", "opus", "none"], default="claude",
                    help="translator model; 'none' = offline rule-based reason (no API)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if args.part == "demo":
        return demo_phase()
    return explain_phase(args.limit, args.llm)


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(_rc)
