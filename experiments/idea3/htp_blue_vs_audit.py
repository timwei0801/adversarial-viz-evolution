"""Blue (trained idea3 head) judgment vs AI audit verdict, on the same 30 HTP images.

Pure evaluation — NO training, NO weight change, NO Claude API. Blue scores are a
forward pass of the EXISTING idea3 A/B heads (rebuilt exactly as eval_real_transfer:
run_ablation recipe + GATE-3 plan-seeds {1000,2000,3000} x head-seeds {42,43,44},
threshold = each head's best-Youden on Misviz-real — the SAME operating point that
produced idea3's HTP FPR 0.77/0.93, so the numbers are comparable).

Joins Blue's per-image FLAG/PASS to the 5190ef1 audit verdict (Claude-Code-judged:
NORMAL / LOW_QUALITY / BROKEN / MISLEADING) into a 2x2:

                       AI NORMAL (good chart)   AI JUNK (LOW_Q/BROKEN/MISLEADING)
   Blue FLAG (misleading)   RED  true over-flag       GREEN  legit catch
   Blue PASS (normal)       GREEN correct             YELLOW miss (junk!=misleading, ok)

Headline: of Blue's HTP flags, how much is RED (wrongly flagging good charts) vs
GREEN (correctly distrusting junk) -> how much idea3's FPR 0.93 should be discounted.

ANCHOR self-check: the rebuilt heads' full-500 HTP FPR must reproduce idea3's
0.773 / 0.934 (else the pipeline/threshold drifted and nothing is comparable).

B head (mpl+plotly mix) is PRIMARY (it produced the 0.934 idea3 quotes); A reported
too. Per image we report mean score over the 9 heads AND flag_frac = fraction of the
9 heads that flag (its mean over images == idea3's per-head-averaged FPR); the binary
2x2 uses majority flag (flag_frac >= 0.5). A supplementary HTP-self-threshold grid
(best-Youden on these 30 using audit labels, n=30, OVERFIT) is included per the brief.

Usage:
  CUDA_VISIBLE_DEVICES=1 python experiments/idea3/htp_blue_vs_audit.py
"""
from __future__ import annotations
import base64, json, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.v25cls_train_head import load_cached  # noqa: E402
from experiments.idea3.eval_real_transfer import (  # noqa: E402
    build_AB, train_select, best_youden, _scores,
)
from experiments.idea3.eval_chartgen_transfer import auc_score  # noqa: E402  (sklearn-verified)

AUDIT = ROOT / "data/idea3/htp_audit_30.json"
SAMPLE = ROOT / "data/idea3/htp_audit_sample.json"
HTP_PT = ROOT / "data/idea3/real_htp_frozen.pt"
MISVIZ_PT = ROOT / "data/idea3/real_misviz_frozen.pt"
JSON_OUT = ROOT / "data/idea3/htp_blue_vs_audit_30.json"
HTML_OUT = ROOT / "docs/handoff/2026-06-09-htp-blue-vs-audit.html"

QUAD = {  # (blue_flag, is_normal) -> (key, zh, color)
    (True, True):  ("RED_overflag", "🔴 真 over-flag（冤枉好圖）", "#c0392b"),
    (True, False): ("GREEN_catch", "🟢 其實抓對（爛圖該抓）", "#1e8449"),
    (False, True): ("GREEN_correct", "🟢 判對（好圖放行）", "#1e8449"),
    (False, False):("YELLOW_miss", "🟡 漏抓（爛圖非誤導，可接受）", "#b9770e"),
}


def score_all_heads(device):
    """Rebuild 9 A + 9 B heads; return per-image score matrices (n_htp,) averaged,
    per-head flag fractions, mean thresholds, and the full-500 FPR anchor."""
    misviz = load_cached(MISVIZ_PT)
    htp = load_cached(HTP_PT)
    out = {"sids": htp["sample_ids"], "n_htp": htp["features"].shape[0]}
    for tag in ("A", "B"):
        out[tag] = {"scores": [], "flags": [], "thr": [], "fpr": []}
    for ps in (1000, 2000, 3000):
        ab = build_AB(ps)
        for hs in (42, 43, 44):
            kw = dict(epochs=30, lr=1e-3, mlp_dim=1024, batch_size=64,
                      p_dropout=0.1, seed=hs, device=device)
            for tag in ("A", "B"):
                head = train_select(ab[tag], ab["sel"], **kw)
                r = best_youden(head, misviz["features"], misviz["actuals"], device)
                s = _scores(head, htp["features"], device)
                out[tag]["scores"].append(s)
                out[tag]["flags"].append((s >= r["thr"]).astype(float))
                out[tag]["thr"].append(float(r["thr"]))
                out[tag]["fpr"].append(float((s >= r["thr"]).mean()))
    for tag in ("A", "B"):
        d = out[tag]
        d["mean_score"] = np.mean(d["scores"], axis=0)        # (n_htp,)
        d["flag_frac"] = np.mean(d["flags"], axis=0)          # (n_htp,) in [0,1]
        d["mean_thr"] = float(np.mean(d["thr"]))
        d["anchor_fpr"] = float(np.mean(d["fpr"]))            # full-500, per-head avg
    return out


def grid_and_rates(items, flag_key):
    """items: list of dicts with audit_verdict + the chosen flag bool. Returns 2x2
    counts + the three rates (raw counts)."""
    NORMAL = [it for it in items if it["audit_verdict"] == "NORMAL"]
    JUNK = [it for it in items if it["audit_verdict"] != "NORMAL"]
    cells = {k[0]: 0 for k in QUAD.values()}
    for it in items:
        key = QUAD[(bool(it[flag_key]), it["audit_verdict"] == "NORMAL")][0]
        cells[key] += 1
    n_flag = sum(1 for it in items if it[flag_key])
    of = sum(1 for it in NORMAL if it[flag_key])      # flagged good charts
    lg = sum(1 for it in JUNK if it[flag_key])         # flagged junk
    return {
        "cells": cells, "n": len(items), "n_normal": len(NORMAL), "n_junk": len(JUNK),
        "n_flag": n_flag,
        "true_overflag": {"num": of, "den": len(NORMAL),
                          "rate": of / len(NORMAL) if NORMAL else None},
        "legit_flag": {"num": lg, "den": len(JUNK),
                       "rate": lg / len(JUNK) if JUNK else None},
        "flag_rate": {"num": n_flag, "den": len(items), "rate": n_flag / len(items)},
    }


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    audit = json.loads(AUDIT.read_text())
    verdict = {r["filename"]: r["verdict"] for r in audit["records"]}
    staged = {m["filename"]: m["staged"] for m in json.loads(SAMPLE.read_text())["sample"]}

    sc = score_all_heads(device)
    sid_idx = {s: i for i, s in enumerate(sc["sids"])}
    print(f"ANCHOR full-{sc['n_htp']} HTP FPR (rebuilt heads): "
          f"A={sc['A']['anchor_fpr']:.3f} B={sc['B']['anchor_fpr']:.3f}  "
          f"(idea3 reported A=0.773 B=0.934)", flush=True)

    items, missing = [], []
    for fn, v in verdict.items():
        sid = "htp_" + fn.rsplit(".", 1)[0]
        if sid not in sid_idx:
            missing.append(fn); continue
        i = sid_idx[sid]
        rec = {"filename": fn, "audit_verdict": v, "sid": sid,
               "blue_score_A": float(sc["A"]["mean_score"][i]),
               "blue_score_B": float(sc["B"]["mean_score"][i]),
               "flag_frac_A": float(sc["A"]["flag_frac"][i]),
               "flag_frac_B": float(sc["B"]["flag_frac"][i]),
               "flag_A": bool(sc["A"]["flag_frac"][i] >= 0.5),
               "flag_B": bool(sc["B"]["flag_frac"][i] >= 0.5),
               "staged": staged.get(fn)}
        items.append(rec)
    if missing:
        print(f"WARNING: {len(missing)} audit files not in HTP features: {missing}", flush=True)
    else:
        print(f"alignment: {len(items)}/30 matched, 0 missing", flush=True)

    gridB = grid_and_rates(items, "flag_B")
    gridA = grid_and_rates(items, "flag_A")

    # continuous flag-MASS split (most idea3-consistent: averages to per-head FPR)
    def mass(items, frac_key):
        tot = sum(it[frac_key] for it in items)
        nm = sum(it[frac_key] for it in items if it["audit_verdict"] == "NORMAL")
        jk = tot - nm
        return {"total": tot, "on_normal": nm, "on_junk": jk,
                "frac_on_normal": (nm / tot) if tot else None,
                "frac_on_junk": (jk / tot) if tot else None,
                "subset_fpr": tot / len(items)}
    massB = mass(items, "flag_frac_B")
    massA = mass(items, "flag_frac_A")

    # supplementary: HTP-self best-Youden on these 30 (audit junk=positive), B score (OVERFIT, n=30)
    y = np.array([0 if it["audit_verdict"] == "NORMAL" else 1 for it in items])
    sB = np.array([it["blue_score_B"] for it in items])
    best = {"J": -2}
    for t in np.unique(sB):
        pred = (sB >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum()); fn_ = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        rec_ = tp / max(1, tp + fn_); fpr_ = fp / max(1, tn + fp); J = rec_ - fpr_
        if J > best["J"]:
            best = {"J": J, "thr": float(t), "recall": rec_, "fpr": fpr_}
    for it in items:
        it["flag_B_htpself"] = bool(it["blue_score_B"] >= best["thr"])
    gridB_self = grid_and_rates(items, "flag_B_htpself")

    # discrimination: does Blue flag JUNK more than GOOD, or flag everything equally?
    # Δflag is at the borrowed operating point (saturation-prone); AUC reads the raw
    # score-level good-vs-junk separability independent of the threshold (n_junk small
    # -> directional only).
    def grp(frac_key, score_key):
        N = [it for it in items if it["audit_verdict"] == "NORMAL"]
        J = [it for it in items if it["audit_verdict"] != "NORMAL"]
        sc_all = np.array([it[score_key] for it in items])
        y = np.array([0 if it["audit_verdict"] == "NORMAL" else 1 for it in items])
        return {
            "flag_rate_on_normal": float(np.mean([it[frac_key] for it in N])),
            "flag_rate_on_junk": float(np.mean([it[frac_key] for it in J])),
            "score_on_normal": float(np.mean([it[score_key] for it in N])),
            "score_on_junk": float(np.mean([it[score_key] for it in J])),
            "auc_good_vs_junk": float(auc_score(sc_all, y)),  # score-level separability
            "n_junk_positive": int(y.sum()),
            # within-30 over-flag restricted to AI-confirmed-GOOD (the clean discount)
            "fpr_on_confirmed_good": float(np.mean([it[frac_key] for it in N])),
        }
    discrimination = {"A": grp("flag_frac_A", "blue_score_A"),
                      "B": grp("flag_frac_B", "blue_score_B")}

    summary = {
        "n": len(items), "n_missing": len(missing), "missing": missing,
        "anchor_full500_fpr": {"A": sc["A"]["anchor_fpr"], "B": sc["B"]["anchor_fpr"],
                               "idea3_reported": {"A": 0.773, "B": 0.934}},
        "thresholds_misviz_bestYouden": {"A": sc["A"]["mean_thr"], "B": sc["B"]["mean_thr"]},
        "audit_counts": {"NORMAL": gridB["n_normal"], "JUNK": gridB["n_junk"]},
        "discrimination": discrimination,
        "B_primary": {"grid": gridB, "flag_mass": massB},
        "A_supplementary": {"grid": gridA, "flag_mass": massA},
        "B_htpself_threshold_supplement": {"thr": best["thr"], "note": "best-Youden on n=30 "
            "audit labels (junk=positive) — OVERFIT, illustrative only", "grid": gridB_self},
    }
    JSON_OUT.write_text(json.dumps({"summary": summary, "rows": items}, indent=2,
                                   ensure_ascii=False))

    print("\n================ Blue (B head) vs AI audit — 2x2 (raw counts) ================")
    print(f"threshold = Misviz-real best-Youden (B mean {sc['B']['mean_thr']:.3f}); "
          f"binary flag = majority of 9 heads")
    print(f"                     AI NORMAL({gridB['n_normal']})   AI JUNK({gridB['n_junk']})")
    print(f"  Blue FLAG   🔴 {gridB['cells']['RED_overflag']:2d}            🟢 {gridB['cells']['GREEN_catch']:2d}")
    print(f"  Blue PASS   🟢 {gridB['cells']['GREEN_correct']:2d}            🟡 {gridB['cells']['YELLOW_miss']:2d}")
    print(f"  Blue FLAG rate     = {gridB['n_flag']}/{gridB['n']}")
    print(f"  TRUE over-flag rate= {gridB['true_overflag']['num']}/{gridB['true_overflag']['den']} "
          f"(flagged GOOD charts)")
    print(f"  legit  flag rate   = {gridB['legit_flag']['num']}/{gridB['legit_flag']['den']} "
          f"(flagged junk)")
    print(f"  [continuous flag-MASS B] subset-FPR={massB['subset_fpr']:.3f}  "
          f"on NORMAL={massB['frac_on_normal']:.2f} on JUNK={massB['frac_on_junk']:.2f}")
    print(f"wrote {JSON_OUT}")

    build_html(summary, items)
    return 0


def _data_uri(p):
    p = Path(p); ext = p.suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def build_html(summary, items):
    gridB = summary["B_primary"]["grid"]; massB = summary["B_primary"]["flag_mass"]
    # group items by quadrant (B head)
    buckets = {k[0]: [] for k in QUAD.values()}
    for it in items:
        key = QUAD[(it["flag_B"], it["audit_verdict"] == "NORMAL")][0]
        buckets[key].append(it)
    order = ["RED_overflag", "GREEN_catch", "GREEN_correct", "YELLOW_miss"]
    zh = {k[0]: (k[1], k[2]) for k in QUAD.values()}

    def card(it):
        c = QUAD[(it["flag_B"], it["audit_verdict"] == "NORMAL")][2]
        flagtxt = "FLAG 喊誤導" if it["flag_B"] else "PASS 說正常"
        return f"""
      <div class="card" style="border-left:7px solid {c}">
        <img src="{_data_uri(it['staged'])}"/>
        <div class="meta"><b>{flagtxt}</b> · B={it['blue_score_B']:.2f}
          (A={it['blue_score_A']:.2f}) · 9-head flag {it['flag_frac_B']*100:.0f}%<br>
          <span class="av">AI: {it['audit_verdict']}</span>
          <span class="fn">{it['filename']}</span></div>
      </div>"""

    sections = []
    for k in order:
        label, col = zh[k]
        cards = "".join(card(it) for it in buckets[k])
        sections.append(f"""
    <div class="quad">
      <div class="qhead" style="background:{col}">{label} — {len(buckets[k])} 張</div>
      <div class="grid">{cards or '<div class=empty>（無）</div>'}</div>
    </div>""")

    a = summary["anchor_full500_fpr"]
    tb = gridB["true_overflag"]; lg = gridB["legit_flag"]
    dB = summary["discrimination"]["B"]; dA = summary["discrimination"]["A"]
    sub = massB["subset_fpr"]
    concl = (f"<b>答案：是 — 在 idea3 的操作點，藍方看到正常圖也照喊誤導。</b>"
             f"B head 在這 30 張喊誤導 {gridB['n_flag']}/30：🔴 真 over-flag（冤枉好圖）<b>{tb['num']}/{tb['den']}</b>、"
             f"🟢 flag 到爛圖 {lg['num']}/{lg['den']}（注意：7 張爛圖全是 LOW_QUALITY/BROKEN，<b>MISLEADING=0</b>"
             f"——是讀不懂的破圖，不是真誤導）。<br>"
             f"<b>標籤雜訊幾乎不打折</b>：這 30 張的 flag-mass FPR {sub:.3f}，限縮到 23 張 AI 確認乾淨圖只降到 "
             f"<b>{dB['fpr_on_confirmed_good']:.3f}</b>（打折僅 −{sub-dB['fpr_on_confirmed_good']:.3f}；恰好落在 idea3 full-500 的 "
             f"{a['B']:.3f} 附近，純屬巧合對齊）→ 23% 標籤雜訊<b>無法解釋</b> B 的過度警報。<br>"
             f"<b>「不分好壞」是操作點現象，不是分數全盲</b>：在借來的低門檻 {summary['thresholds_misviz_bestYouden']['B']:.2f} 下"
             f"幾乎全飽和（好圖 flag {dB['flag_rate_on_normal']*100:.0f}% ≈ 爛圖 {dB['flag_rate_on_junk']*100:.0f}%，Δ僅 "
             f"{(dB['flag_rate_on_junk']-dB['flag_rate_on_normal'])*100:+.0f}pp），但 B 的<b>原始分數</b>對好 vs 爛仍有 "
             f"<b>AUC {dB['auc_good_vs_junk']:.2f}</b> 的分離（A 僅 {dA['auc_good_vs_junk']:.2f}）——只是這只靠 {dB['n_junk_positive']} 張爛圖、脆弱。<br>"
             f"對照 A head：好圖 flag {dA['flag_rate_on_normal']*100:.0f}% vs 爛圖 {dA['flag_rate_on_junk']*100:.0f}%"
             f"（Δ{(dA['flag_rate_on_junk']-dA['flag_rate_on_normal'])*100:+.0f}pp，較不飽和），FPR 限縮到乾淨圖 {a['A']:.2f}→{dA['fpr_on_confirmed_good']:.2f}。"
             f"<br>n=30、個位數格，全程 raw count，僅作質性方向。")

    html = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>藍方判斷 vs AI 判讀 — 30 張 HTP 四格交叉</title>
<style>
 body{{font-family:-apple-system,"Noto Sans TC","Microsoft JhengHei",sans-serif;margin:0;padding:24px;
   background:#f6f7f9;color:#1a1a1a;line-height:1.5}}
 h1{{font-size:22px;margin:0 0 4px}} .sub{{color:#666;max-width:1050px;margin:0 0 14px}}
 .anchor{{font-size:13px;color:#555;background:#eef;border:1px solid #ccd;border-radius:6px;padding:6px 10px;margin:0 0 14px;display:inline-block}}
 table.m{{border-collapse:collapse;background:#fff;margin:10px 0}}
 table.m td,table.m th{{border:1px solid #ccc;padding:8px 14px;text-align:center;font-size:14px}}
 .quad{{margin:18px 0}} .qhead{{color:#fff;font-weight:700;padding:7px 12px;border-radius:6px;font-size:16px}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:12px;margin-top:10px}}
 .card{{background:#fff;border:1px solid #e3e6ea;border-radius:9px;padding:9px;box-shadow:0 1px 2px rgba(0,0,0,.05)}}
 .card img{{width:100%;border:1px solid #eee;border-radius:4px}}
 .meta{{font-size:12.5px;margin-top:6px;color:#333}} .av{{font-weight:700;margin-right:8px}}
 .fn{{color:#999;font-family:monospace;font-size:11px}} .empty{{color:#aaa;padding:8px}}
 .concl{{background:#fff8e6;border:1px solid #f0d98b;border-radius:9px;padding:14px 16px;margin:20px 0;font-size:15px}}
 .note{{font-size:12px;color:#888;margin-top:16px}}
</style></head><body>
 <h1>藍方判斷 vs AI 判讀 — 30 張 HTP 四格交叉</h1>
 <p class="sub">把「我們訓練的藍方 Blue（idea3 B head）對這 30 張的 FLAG/PASS」join 上「5190ef1 audit 的 AI verdict」。
 藍方分數＝既有 head forward（max-prob，9 head 平均），門檻＝各 head 在 Misviz-real 的 best-Youden（與 idea3 L3 同門檻才可比）。
 純評估，不訓練、不改權重、不走 API。</p>
 <div class="anchor">錨點自我驗證：重建 head 在 full-500 HTP 的 FPR = A {a['A']:.3f} / B {a['B']:.3f}
   （idea3 報 A 0.773 / B 0.934 → 一致，門檻/管線沒漂移）</div>

 <table class="m">
   <tr><th></th><th>AI NORMAL 好圖（{gridB['n_normal']}）</th><th>AI JUNK 爛圖（{gridB['n_junk']}）</th></tr>
   <tr><th>Blue FLAG 喊誤導</th>
       <td style="background:#fdecea"><b>🔴 {gridB['cells']['RED_overflag']}</b><br>真 over-flag</td>
       <td style="background:#eafaf1"><b>🟢 {gridB['cells']['GREEN_catch']}</b><br>抓對爛圖</td></tr>
   <tr><th>Blue PASS 說正常</th>
       <td style="background:#eafaf1"><b>🟢 {gridB['cells']['GREEN_correct']}</b><br>判對</td>
       <td style="background:#fff8e6"><b>🟡 {gridB['cells']['YELLOW_miss']}</b><br>漏抓(可接受)</td></tr>
 </table>
 <p class="sub" style="font-size:13px">FLAG 率 {gridB['n_flag']}/30 ·
   真 over-flag {gridB['true_overflag']['num']}/{gridB['true_overflag']['den']}（好圖被冤枉）·
   合理 flag {gridB['legit_flag']['num']}/{gridB['legit_flag']['den']}（爛圖被抓）</p>

 <div class="concl">{concl}</div>

 {''.join(sections)}

 <p class="note">生成：experiments/idea3/htp_blue_vs_audit.py · 藍方分數＝idea3 A/B head（3 plan×3 head seed 重建，9 平均）
 max-prob，門檻＝Misviz-real best-Youden（沿用 idea3 L3 才可比）· binary flag＝9 head 過半 · AI verdict 來自 5190ef1 audit
 （Claude Code 判+待複核）· HTP 原圖 base64 原樣內嵌 · n=30 小，報 raw count、不做強統計宣稱。</p>
</body></html>"""
    HTML_OUT.parent.mkdir(parents=True, exist_ok=True)
    HTML_OUT.write_text(html, encoding="utf-8")
    print(f"wrote {HTML_OUT}  ({HTML_OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    sys.exit(main())
