"""17-class blind-spot scout — fuse Q1/Q2/Q3 into the feasibility map.

Inputs
  data/blindspot17/manifest.json            (Q1: generation + prod visibility)
  outputs/blindspot17/critic_scores.json    (Q3: frozen-critic forward)
  outputs/blindspot17/judge_scores.json     (Q2: Claude D3 judging, 4 judges)

Outputs
  outputs/blindspot17/feasibility_map.json
  docs/handoff/2026-06-12-blindspot17-scout-report.html  (self-contained, base64)

Pre-registered grouping rules (set before looking at the numbers):
  Q1 verdict   green  = generated through the PRODUCTION pipeline+renderer
               yellow = generated, but only via a minimal shim (production
                        renderer ignores the manipulated fields — needs the
                        renderer fix before full-scale data gen)
               red    = could not generate
  Q2 verdict   like-misleading if mean attack D3 >= 5; classes whose lie is
               text/contextual (semantic_misleading majority) get a TEXT flag
               instead of failing outright (the D3 rubric by design refuses to
               credit title-layer lies).
  Q3 verdict   eyes-see  if AUC(p_mis attack vs clean) >= 0.75
               half-blind if 0.60 <= AUC < 0.75
               blind      if AUC < 0.60  (zero-shot caveat: forward-only
               cannot prove a class is unlearnable, only that nothing the
               trained heads look at responds)
  Group        OK     = Q1 in {green,yellow} AND Q2 like-misleading AND eyes-see
               HARD   = generated but exactly one of Q2/Q3 weak (or TEXT flag)
               STUCK  = not generatable, or eyes blind, or both Q2+Q3 weak
"""
from __future__ import annotations

import base64
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/blindspot17/manifest.json"
CRITIC = ROOT / "outputs/blindspot17/critic_scores.json"
JUDGE = ROOT / "outputs/blindspot17/judge_scores.json"
MAP_OUT = ROOT / "outputs/blindspot17/feasibility_map.json"
HTML_OUT = ROOT / "docs/handoff/2026-06-12-blindspot17-scout-report.html"

HANDOFF_TIER = {  # the main agent's pre-scout triage, for honest comparison
    **{c: "green(registry)" for c in [
        "dual_axis_manipulation", "inconsistent_intervals", "missing_axis_labels",
        "3d_distortion", "area_size_manipulation", "perspective_distortion",
        "bubble_size_scaling", "color_manipulation", "legend_manipulation",
        "misrepresentation"]},
    "binning_manipulation": "yellow(half-built)",
    **{c: "red(new)" for c in [
        "correlation_causation", "context_omission", "comparison_distortion",
        "concealed_uncertainty", "missing_normalization", "cumulative_misuse"]},
}


def rank_auc(pos: List[float], neg: List[float]) -> float:
    """Mann-Whitney AUC, no deps."""
    pairs = sum((1.0 if p > n else 0.5 if p == n else 0.0)
                for p in pos for n in neg)
    return pairs / (len(pos) * len(neg)) if pos and neg else float("nan")


def main() -> int:
    man = json.loads(MANIFEST.read_text())
    cri = json.loads(CRITIC.read_text())
    jud = json.loads(JUDGE.read_text())

    classes = sorted({r["class"] for r in man["records"]},
                     key=list(HANDOFF_TIER).index)
    prod = man["audit"]["production_visibility"]
    gen_err = man["audit"]["generation_errors"]

    crit_rows: Dict[str, Dict[str, list]] = {}
    for row in cri["rows"]:
        d = crit_rows.setdefault(row["class"], {"attack": [], "clean": [],
                                                "t_attack": [], "t_clean": [],
                                                "top": []})
        d[row["role"]].append(row["p_mis"])
        d[f"t_{row['role']}"].append(row["target_p"])
        if row["role"] == "attack":
            d["top"].append(row["top3"][0]["type"])

    judge_rows: Dict[str, List[dict]] = {}
    for row in jud["rows"]:
        judge_rows.setdefault(row["class"], []).append(row)

    fmap: List[Dict[str, Any]] = []
    for cls in classes:
        recs = [r for r in man["records"] if r["class"] == cls]
        n_pairs = sum(1 for r in recs if r["role"] == "attack")
        pv = prod.get(cls, {})
        prod_visible = bool(pv.get("prod_visible", False))
        # --- Q1 ---
        if n_pairs == 0:
            q1, q1_note = "red", "no images generated"
        elif prod_visible:
            q1, q1_note = "green", "production pipeline + renderer"
        else:
            q1 = "yellow"
            q1_note = ("manipulator exists, production renderer ignores its "
                       "fields (Step C re-confirmed today) — shim used"
                       if cls in pv else "no Red code — minimal direct generator")
        if cls in gen_err:
            q1_note += f"; {len(gen_err[cls])} variant errors"
        fr = [r["pair_changed_frac"] for r in recs if r["role"] == "attack"
              and r["pair_changed_frac"] is not None]
        # --- Q2 ---
        jr = judge_rows.get(cls, [])
        d3a = [r["d3_attack"] for r in jr]
        d3c = [r["d3_clean"] for r in jr]
        sem = sum(bool(r.get("semantic_misleading")) for r in jr)
        d3_mean = float(np.mean(d3a)) if d3a else float("nan")
        text_flag = bool(jr) and sem >= (len(jr) + 1) // 2
        q2 = ("like" if d3_mean >= 5 else
              "text" if text_flag else
              "weak")
        # --- Q3 ---
        c = crit_rows.get(cls, {})
        auc = rank_auc(c.get("attack", []), c.get("clean", []))
        pm_a = float(np.mean(c.get("attack", [np.nan])))
        pm_c = float(np.mean(c.get("clean", [np.nan])))
        tg_a = float(np.mean(c.get("t_attack", [np.nan])))
        tg_c = float(np.mean(c.get("t_clean", [np.nan])))
        top_fired = Counter(c.get("top", [])).most_common(3)
        q3 = ("see" if auc >= 0.75 else "half" if auc >= 0.60 else "blind")
        # --- group ---
        if q1 == "red" or q3 == "blind" or (q2 == "weak" and q3 != "see"):
            group = "STUCK"
        elif q2 == "like" and q3 == "see":
            group = "OK"
        else:
            group = "HARD"
        fmap.append({
            "class": cls, "handoff_tier": HANDOFF_TIER[cls],
            "n_pairs": n_pairs,
            "q1": q1, "q1_note": q1_note,
            "prod_changed_frac": pv.get("changed_frac"),
            "shim_changed_frac_med": (round(float(np.median(fr)), 5)
                                      if fr else None),
            "q2": q2, "d3_attack_mean": round(d3_mean, 2),
            "d3_clean_mean": round(float(np.mean(d3c)), 2) if d3c else None,
            "d3_ge5_frac": round(float(np.mean([d >= 5 for d in d3a])), 2)
            if d3a else None,
            "semantic_flag_n": f"{sem}/{len(jr)}",
            "q3": q3, "auc_pmis": round(auc, 3),
            "p_mis_attack": round(pm_a, 3), "p_mis_clean": round(pm_c, 3),
            "target_p_attack": round(tg_a, 4), "target_p_clean": round(tg_c, 4),
            "top_fired_types": [f"{t}×{n}" for t, n in top_fired],
            "group": group,
        })

    n_ok = sum(1 for f in fmap if f["group"] == "OK")
    n_hard = sum(1 for f in fmap if f["group"] == "HARD")
    n_stuck = sum(1 for f in fmap if f["group"] == "STUCK")
    summary = {
        "n_ok": n_ok, "n_hard": n_hard, "n_stuck": n_stuck,
        "gate_note": ("OK+HARD >= 12 -> full regen+retrain worth planning"
                      if n_ok + n_hard >= 12 else
                      "many stuck -> re-scope before full retrain"),
    }
    MAP_OUT.write_text(json.dumps({"summary": summary, "map": fmap}, indent=1))
    print(json.dumps(summary, indent=1))
    for f in fmap:
        print(f"{f['class']:28s} Q1={f['q1']:6s} Q2={f['q2']:4s} "
              f"(D3 {f['d3_attack_mean']}) Q3={f['q3']:5s} "
              f"(AUC {f['auc_pmis']}) -> {f['group']}")

    # ----------------------------- HTML ----------------------------------- #
    def b64(p: Path) -> str:
        return base64.b64encode(p.read_bytes()).decode()

    G = {"OK": "#5fd39a", "HARD": "#ffd479", "STUCK": "#f5897e"}
    rows_html = []
    for f in fmap:
        cls = f["class"]
        img_dir = ROOT / "data/blindspot17/images" / cls
        pair = [img_dir / f"{cls}_v01_clean.png", img_dir / f"{cls}_v01_attack.png"]
        imgs = "".join(
            f'<figure><img src="data:image/png;base64,{b64(p)}"/>'
            f"<figcaption>{p.stem.rsplit('_', 1)[-1]}</figcaption></figure>"
            for p in pair if p.exists())
        rows_html.append(f"""
<div class="cls" style="border-left:6px solid {G[f['group']]}">
 <h3>{cls} <span class="grp" style="background:{G[f['group']]}">{f['group']}</span>
     <span class="tier">handoff: {f['handoff_tier']}</span></h3>
 <table>
  <tr><th>Q1 生得出嗎</th><td><b>{f['q1']}</b> — {f['q1_note']}<br>
      production changed_frac={f['prod_changed_frac']} ·
      shim/min-gen pair diff med={f['shim_changed_frac_med']} ·
      pairs={f['n_pairs']}/12</td></tr>
  <tr><th>Q2 像誤導嗎</th><td><b>{f['q2']}</b> — attack D3 mean
      {f['d3_attack_mean']} (clean {f['d3_clean_mean']}),
      D3≥5: {f['d3_ge5_frac']}, text-layer flag {f['semantic_flag_n']}</td></tr>
  <tr><th>Q3 眼睛看得出嗎</th><td><b>{f['q3']}</b> — AUC(p_mis)
      {f['auc_pmis']} (attack {f['p_mis_attack']} vs clean {f['p_mis_clean']});
      target-cell {f['target_p_attack']} vs {f['target_p_clean']};
      top fired: {', '.join(f['top_fired_types'])}</td></tr>
 </table>
 <div class="imgs">{imgs}</div>
</div>""")

    html = f"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8">
<title>17 類盲區小批驗證 — 可行性地圖</title><style>
body{{font-family:-apple-system,"PingFang TC",sans-serif;background:#0f1115;
color:#e6e8eb;line-height:1.6;padding:36px;font-size:14px}}
.wrap{{max-width:1100px;margin:0 auto}} h1{{font-size:22px}}
.sub{{color:#8b93a1;margin-bottom:20px}}
.cls{{background:#1a1d24;border:1px solid #2a2f3a;border-radius:10px;
padding:16px 20px;margin:14px 0}}
.grp{{color:#10131a;border-radius:6px;padding:1px 8px;font-size:12px}}
.tier{{color:#6b7280;font-size:12px;margin-left:8px}}
table{{border-collapse:collapse;width:100%;margin:8px 0}}
th,td{{border:1px solid #2a2f3a;padding:6px 10px;text-align:left;font-size:13px}}
th{{background:#232730;white-space:nowrap;width:140px}}
.imgs{{display:flex;gap:10px;flex-wrap:wrap}}
figure{{margin:0}} figcaption{{text-align:center;color:#8b93a1;font-size:12px}}
img{{width:380px;border-radius:6px;border:1px solid #2a2f3a}}
.sumbox{{background:#16241a;border:1px solid #1f4a2a;border-radius:10px;
padding:14px 20px;margin:16px 0}}
</style></head><body><div class="wrap">
<h1>17 類盲區小批驗證 — 可行性地圖（2026-06-12）</h1>
<div class="sub">每類 12 對 clean/attack（共 408 張）· Q2 = 4 位 Claude 裁判
× 4 變體/類（paired D3）· Q3 = 凍結 stage1 critic（9-head, τ={cri['tau']:.3f}）
forward-only · 預登記分組規則見 build_report.py docstring</div>
<div class="sumbox"><b>總結</b>：✅ OK {n_ok} 類 · 🟡 HARD {n_hard} 類 ·
❌ STUCK {n_stuck} 類 — {summary['gate_note']}</div>
{''.join(rows_html)}
</div></body></html>"""
    HTML_OUT.write_text(html)
    print(f"\nwrote {MAP_OUT}\nwrote {HTML_OUT} "
          f"({HTML_OUT.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
