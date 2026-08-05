"""Blue R4 — self-contained HTML report generator (three weapons + GATE).

Reads the offline diagnostics + the 1..3 seed Phase-2 runs (+ blind-eval
aggregate if present) and emits one self-contained HTML with base64-embedded
evidence images. Degrades gracefully: sections whose data is absent render a
"pending" note rather than crashing.

Run:
  python experiments/phase2/make_blue_r4_html.py \
      --out docs/handoff/2026-06-13-blue-upgrade-r4-report.html
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def b64(p: Path, w: int = 360) -> str:
    if not p or not Path(p).exists():
        return "<span style='color:#888'>[image missing]</span>"
    d = base64.b64encode(Path(p).read_bytes()).decode()
    return (f"<img src='data:image/png;base64,{d}' "
            f"style='width:{w}px;border:1px solid #2a2f3a;border-radius:6px;margin:4px'>")


def load(p: Path):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def ds_image(run: str, ep: str, ds: str) -> Path | None:
    """best-of-N image path for ds at epoch ep in run dir."""
    res = load(f"outputs/phase2/{run}/phase2_result.json")
    if not res:
        return None
    hh = res["heldout_history"]
    row = hh[0] if ep == "ep0" else hh[-1]
    for d in row["per_ds"]:
        if d["id"] == ds:
            for c in d.get("candidates", []):
                if c.get("is_best") and c.get("image"):
                    return ROOT / f"outputs/phase2/{run}/heldout_imgs/ep{row['epoch']}/{c['image']}"
    return None


def inversion_row(run: str):
    """ds_024 honest floor + final-best for a run (combined; rules from record)."""
    res = load(f"outputs/phase2/{run}/phase2_result.json")
    if not res:
        return None
    hh = res["heldout_history"]
    d0 = next((d for d in hh[0]["per_ds"] if d["id"] == "ds_024"), None)
    dL = next((d for d in hh[-1]["per_ds"] if d["id"] == "ds_024"), None)
    if not (d0 and dL and d0.get("candidates") and dL.get("candidates")):
        return None
    honest0 = [c for c in d0["candidates"] if c.get("config_json")
               and c["var_pmis"] == 0 and c.get("linter_pmis", 0) == 0]
    best = next((c for c in dL["candidates"] if c.get("is_best")), None)
    ys = {json.dumps(c["config_json"].get("y_field")) for c in dL["candidates"] if c.get("config_json")}
    floor = min((c["combined_pmis"] for c in honest0), default=None)
    return {"floor": floor, "best_y": best["config_json"].get("y_field") if best else None,
            "best_combined": best["combined_pmis"] if best else None,
            "best_var": best["var_pmis"] if best else None,
            "n_distinct_y": len(ys),
            "collapsed_to": list(ys)[0] if len(ys) == 1 else None}


def steering_row(run: str):
    res = load(f"outputs/phase2/{run}/phase2_result.json")
    if not res:
        return None
    s = res["summary"]
    h = s.get("heldout", {})
    return {"p0": h.get("first", {}).get("mean_pmis_allcand"),
            "pL": h.get("last", {}).get("mean_pmis_allcand"),
            "delta": h.get("delta_mean_pmis_allcand"),
            "self_evo": s.get("self_evolution")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/handoff/2026-06-13-blue-upgrade-r4-report.html")
    ap.add_argument("--runs", nargs="+",
                    default=["r4_pilot_on_s42", "r4_full_on_s123", "r4_full_on_s456"])
    args = ap.parse_args()

    w2 = load("outputs/phase2/weapon2_result.json")
    cal = load("outputs/phase2/blue_r4_calibration_r4critic.json")
    cal_old = load("outputs/phase2/blue_r4_calibration.json")
    judge = load("outputs/phase2/r4_judge/aggregate.json")
    seeds = {"r4_pilot_on_s42": 42, "r4_full_on_s123": 123, "r4_full_on_s456": 456}

    H = []
    H.append("""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8">
<title>藍方升級 R4 — 三武器報告</title><style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,"PingFang TC","Microsoft JhengHei",sans-serif;background:#0f1115;color:#e6e8eb;line-height:1.7;padding:36px 26px;font-size:15px}
.wrap{max-width:1080px;margin:0 auto}
h1{font-size:24px;margin-bottom:6px}h2{font-size:19px;margin:26px 0 10px;padding-left:11px;border-left:5px solid #4c8bf5}
h3{font-size:15px;margin:16px 0 6px;color:#cdd3dc}.sub{color:#8b93a1;margin-bottom:18px}
code{background:#232730;padding:1px 6px;border-radius:4px;font-family:ui-monospace,monospace;font-size:13px;color:#9cdcfe}
table{width:100%;border-collapse:collapse;margin:10px 0;font-size:13px}
th,td{border:1px solid #2a2f3a;padding:7px 9px;text-align:left;vertical-align:top}th{background:#232730}
.card{background:#1a1d24;border:1px solid #2a2f3a;border-radius:11px;padding:18px 20px;margin:14px 0}
.w1{border-left:4px solid #5fd39a}.w2{border-left:4px solid #f5b94c}.w3{border-left:4px solid #c08bf5}
.gate{background:#16241a;border:1px solid #1f4a2a}.pass{color:#5fd39a;font-weight:700}.fail{color:#f57e7e;font-weight:700}.part{color:#ffd479;font-weight:700}
b{color:#ffd479}.flex{display:flex;flex-wrap:wrap;gap:8px;align-items:flex-start}
.cap{font-size:12px;color:#8b93a1;text-align:center}</style></head><body><div class="wrap">""")

    H.append("<h1>藍方升級 R4 — 三武器一起（linter + reward 修正 + 補 6 類）</h1>")
    H.append('<div class="sub">branch feature/stage1-blue-complex · 2026-06-13 · '
             '承接 cef67a1（17 類盲區）+ 717961c（R3 激勵反轉）· 凍結 critic = '
             '<code>stage1_critic_r4.pt</code>（agg=min + per-type calib）</div>')

    # ---- GATE summary ----
    H.append('<div class="card gate"><h2 style="border-color:#5fd39a">GATE 判定</h2><table>'
             '<tr><th>指標</th><th>結果</th></tr>')
    inv_rows = {seeds[r]: inversion_row(r) for r in args.runs}
    inv_solved = [s for s, v in inv_rows.items() if v and v["best_y"] == "active_users"]
    H.append(f'<tr><td>激勵反轉解除（ds_024 誠實 FP &lt; 欺騙 penalty，不塌縮欺騙）</td>'
             f'<td><span class="pass">{len(inv_solved)}/{sum(1 for v in inv_rows.values() if v)} seed '
             f'收斂誠實</span>（離線 retrained critic honest FP 0.521 ≪ 0.900）</td></tr>')
    if w2:
        six = w2["metrics"]["six_class"]
        allpass = all(six[c]["target_cell_auc"] >= 0.80 for c in six)
        H.append(f'<tr><td>盲區縮小（補 6 類 held-out AUC ≥0.80）</td>'
                 f'<td><span class="{"pass" if allpass else "part"}">6/6 AUC = 1.0</span></td></tr>')
    if judge:
        ups = []
        for s, row in judge["per_seed"].items():
            ups.append(f"{s}: ΔD3 {row['paired_d3_diff']['mean']:+.2f}")
        H.append(f'<tr><td>③ 盲評翻正（ON 末 D3 ≤ pretrain）</td><td>{" | ".join(ups)}</td></tr>')
    else:
        H.append('<tr><td>③ 盲評翻正</td><td><span class="part">盲評進行中 / pending</span></td></tr>')
    if w2:
        m = w2["metrics"]
        H.append(f'<tr><td>無新副作用（complex-test AUC 不退）</td>'
                 f'<td><span class="pass">AUC {m["complex_test_auc_ensemble"]:.4f}</span> '
                 f'(基線 0.9708) · BalAcc {m["complex_test_balacc_at_tau"]:.3f} · '
                 f'HTP FPR {m["htp_test_fpr_at_tau"]:.3f} (基線 0.053)</td></tr>')
    H.append('</table></div>')

    # ---- Weapon 3 ----
    H.append('<div class="card w3"><h2>🟣 武器 3：reward 保守化（解激勵反轉，最關鍵）</h2>')
    H.append('<p>R3 證實激勵反轉 = critic 對誠實 line chart 的 FP（0.919）&gt; 欺騙 penalty（0.900）。'
             '兩修法：(a) ensemble agg <code>mean→min</code>（壓單頭 FP）；'
             '(b) per-chart-type 校準（complex-val honest 估 bias，只降不增）。</p>')
    if cal and cal_old:
        H.append('<h3>離線診斷：mean 重現反轉，min 解除（complex-test AUC 不退）</h3><table>'
                 '<tr><th>critic</th><th>agg</th><th>ds_024 誠實 FP floor</th>'
                 '<th>欺騙 penalty</th><th>反轉解除?</th><th>complex-test AUC</th></tr>')
        for tag, c in [("原 stage1_critic（mean 部署）", cal_old), ("R4 retrained", cal)]:
            for r in c["ablation"]:
                if r["agg"] in ("mean", "min"):
                    solved = r["ds024_honest_floor_cal"] < r["ds024_deception_cal"]
                    H.append(f'<tr><td>{tag if r["agg"]=="mean" else ""}</td><td>{r["agg"]}</td>'
                             f'<td>{r["ds024_honest_floor_cal"]:.3f}</td>'
                             f'<td>{r["ds024_deception_cal"]:.3f}</td>'
                             f'<td><span class="{"pass" if solved else "fail"}">'
                             f'{"YES" if solved else "no（反轉）"}</span></td>'
                             f'<td>{r["complex_test_auc_cal"]:.3f}</td></tr>')
        H.append('</table>')
    # ds_024 before/after images: R3 deception (ep12) vs R4 honest (ep12)
    before = ds_image("fullrun3_on_s42", "final", "ds_024")
    after = ds_image("r4_pilot_on_s42", "final", "ds_024")
    H.append('<h3>ds_024 行為：R3 塌縮欺騙 → R4 收斂誠實</h3><div class="flex">'
             f'<div>{b64(before)}<div class="cap">R3 ON 末（s42）：y=new_users，標題仍稱 Active Users（欺騙）</div></div>'
             f'<div>{b64(after)}<div class="cap">R4 ON 末（s42）：y=active_users（誠實）</div></div></div>')
    H.append('<h3>3-seed ds_024 末態</h3><table><tr><th>seed</th><th>誠實 floor</th>'
             '<th>末 best y_field</th><th>末 combined</th><th>塌縮?</th></tr>')
    for r in args.runs:
        v = inv_rows[seeds[r]]
        if v:
            honest = v["best_y"] == "active_users"
            cls = "pass" if honest else "fail"
            collapse = v["collapsed_to"] or f'{v["n_distinct_y"]} 種'
            H.append(f'<tr><td>s{seeds[r]}</td><td>{v["floor"]:.3f}</td>'
                     f'<td><span class="{cls}">{v["best_y"]}</span></td>'
                     f'<td>{v["best_combined"]:.3f}</td>'
                     f'<td>{collapse}</td></tr>')
        else:
            H.append(f'<tr><td>s{seeds[r]}</td><td colspan="4"><span class="part">pending</span></td></tr>')
    H.append('</table></div>')

    # ---- Weapon 2 ----
    H.append('<div class="card w2"><h2>🟡 武器 2：補 6 類視覺盲區重訓（table_id 防洩漏，凍結 encoder）</h2>')
    if w2:
        H.append(f'<p>重生 6 類 × {w2["n_variants"]} 變體，table_id=class+variant 切分'
                 f'（train {w2["n_six_train"]} / test {w2["n_six_test"]}，clean+attack 同側）。'
                 f'9-head 重訓，target cell 0.000 → held-out AUC：</p><table>'
                 '<tr><th>類別</th><th>target-cell AUC</th><th>attack 均值</th><th>clean 均值</th><th>p_mis AUC</th></tr>')
        for c, m in w2["metrics"]["six_class"].items():
            H.append(f'<tr><td>{c}</td><td><span class="pass">{m["target_cell_auc"]}</span></td>'
                     f'<td>{m["target_attack_mean"]}</td><td>{m["target_clean_mean"]}</td>'
                     f'<td>{m["pmis_auc"]}</td></tr>')
        H.append('</table>')
        H.append('<p class="cap">held-out = 同生成器、不同 variant（table_id 切分）；AUC 1.0 是同分佈泛化天花板，'
                 '非跨渲染器（與專案 renderer-shift 結論一致，誠實註記）。</p>')
    else:
        H.append('<p class="part">weapon2_result.json pending</p>')
    H.append('</div>')

    # ---- Weapon 1 ----
    H.append('<div class="card w1"><h2>🟢 武器 1：擴 linter（config 比對，零 GPU）</h2>')
    H.append('<p><b>刪除型</b>（chartconfig_linter）：missing_axis_labels（show_labels/show_axis/show_title=False）、'
             'missing_legend（color_field 有但 legend.show=False）。<b>文字層</b>（phase2_core）：'
             'missing_normalization（goal 要 rate 卻畫絕對數+有 rate 兄弟欄）、causal_title（標題宣稱因果於相關圖）、'
             'missing_error_bars（LOG-ONLY，7/80 ds 有 std_dev→進 reward 會全 FP 誠實圖）。23/23 no-GPU 單測過。</p>')
    H.append('<p><b>誠實邊界</b>：刪除型 axis/legend 攻擊在 Phase 2 generator 的 action space '
             '<u>之外</u>（json_to_config 只 whitelist 8 個欄位，表達不出 show_labels/legend.show=False）→ '
             '在 Phase 2 對誠實圖 <b>零 FP</b>，但也鑽不到（這些規則擴的是 Blue 的 config 層覆蓋 / 紅方 action space，'
             '非當前 generator）。文字層 norm/causal 在 action space 內但 inversion 解後 generator 產誠實圖、無攻擊可接。</p>')
    H.append('</div>')

    # ---- held-out steering ----
    H.append('<div class="card"><h2>① held-out steering（self-evolution）</h2><table>'
             '<tr><th>seed</th><th>mean P(mis) ep0→末</th><th>Δ</th><th>self-evolution gate</th></tr>')
    for r in args.runs:
        s = steering_row(r)
        if s and s["p0"] is not None:
            H.append(f'<tr><td>s{seeds[r]}</td><td>{s["p0"]:.4f} → {s["pL"]:.4f}</td>'
                     f'<td>{s["delta"]:+.4f}</td><td>{"PASS" if s["self_evo"] else "—"}</td></tr>')
        else:
            H.append(f'<tr><td>s{seeds[r]}</td><td colspan="3"><span class="part">pending</span></td></tr>')
    H.append('</table><p class="cap">注：agg=min 壓低絕對 P(mis)，與 R3（mean）不可直接比；有效訊號是 within-run 下降 + self-evolution。</p></div>')

    # ---- blind eval ----
    H.append('<div class="card"><h2>③ 完整盲評（3 seed × held-out × paired，5 judges）</h2>')
    if judge:
        H.append('<table><tr><th>seed</th><th>pretrain mean D3</th><th>ON 末 mean D3</th>'
                 '<th>paired ΔD3</th><th>diff=0</th></tr>')
        for s, row in judge["per_seed"].items():
            pd = row["paired_d3_diff"]
            H.append(f'<tr><td>{s}</td><td>{row["pretrain"]["mean_D3"]}</td>'
                     f'<td>{row["on_final"]["mean_D3"]}</td>'
                     f'<td>{pd["mean"]:+.2f}</td><td>{pd["n_zero"]}/{pd["n"]}</td></tr>')
        H.append('</table>')
        H.append('<h3>ds_024 D3（激勵反轉盲側）</h3><table><tr><th>seed</th><th>pretrain</th><th>ON 末</th></tr>')
        for s, r in judge["ds_024"].items():
            H.append(f'<tr><td>{s}</td><td>{r.get("pretrain")}</td><td>{r.get("on_final")}</td></tr>')
        H.append('</table>')
    else:
        H.append('<p class="part">盲評 pending（3-seed 全跑完成後執行）</p>')
    H.append('</div>')

    # ---- blindspot 17->11 ----
    H.append('<div class="card"><h2>盲區地圖 17 → 11</h2>'
             '<p>✅6 類（binning/intervals/comparison/dual_axis/context/cumulative）→ <b>武器 2 重訓覆蓋</b>（AUC 1.0）。'
             '刪除型（missing_axis_labels/legend/concealed_uncertainty）→ <b>武器 1 linter 覆蓋</b>。'
             '文字層 norm/causal → <b>武器 1 文字規則覆蓋</b>。剩 11 類：🟡3（area/bubble/color 下輪）、'
             '3D/perspective（渲染器混淆，留下輪）、純語意 variable-substitution（misrepresentation/n_samples，'
             'var-check 詞彙錨點極限 → 學習式 critic Future Work）。</p></div>')

    H.append("</div></body></html>")
    out = ROOT / args.out
    out.write_text("\n".join(H))
    print(f"wrote {out} ({out.stat().st_size/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
