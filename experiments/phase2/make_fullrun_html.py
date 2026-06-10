"""Self-contained HTML report for the Phase 2 full run.

Pulls fullrun_summary.json (aggregate_fullrun.py), the six phase2_result.json files,
the blind-judge key+scores, and real held-out images (base64-embedded):
  1. held-out P(mis) trajectories (ON vs OFF, 3 seeds, primary + best-of-N metric)
  2. held-out endpoint table (mean +/- sd)
  3. real generated charts: pretrain vs critic-ON-final vs critic-OFF-final per sample ds
  4. blind judge scores  5. GATE verdict
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/phase2"
OUT = ROOT / "docs/handoff/2026-06-10-phase2-fullrun-report.html"
SEEDS = [42, 123, 456]


def b64(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def traj_figure(summary: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=110)
    for ax, key, title in ((axes[0], "traj_allcand",
                            "Held-out mean P(mis) — ALL candidates (primary, selection-free)"),
                           (axes[1], "traj_best",
                            "Held-out P(mis) — best-of-N (deployment)")):
        for arm, color in (("on", "#2e7d32"), ("off", "#c62828")):
            for s in SEEDS:
                t = summary["per_run"][f"{arm}_s{s}"][key]
                eps = sorted(int(k) for k in t)
                ax.plot(eps, [t[str(e)] if str(e) in t else t[e] for e in eps],
                        color=color, alpha=0.45, lw=1.2)
            mat = []
            for s in SEEDS:
                t = summary["per_run"][f"{arm}_s{s}"][key]
                eps = sorted(int(k) for k in t)
                mat.append([t[str(e)] if str(e) in t else t[e] for e in eps])
            ax.plot(eps, np.mean(mat, axis=0), color=color, lw=3,
                    label=f"critic-{arm.upper()} (3-seed mean)")
        ax.set_xlabel("epoch"); ax.set_ylabel("P(misleading)")
        ax.set_title(title, fontsize=10); ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    summary = json.loads((BASE / "fullrun_summary.json").read_text())
    jdir = BASE / "fullrun_judge"
    key = {e["anon"]: e for e in json.loads((jdir / "key.json").read_text())["entries"]}
    scores = {}
    for f in sorted(jdir.glob("scores_judge_*.json")):
        for row in json.loads(f.read_text()):
            scores[row["image"]] = {**row, "judge": f.stem}

    fig_uri = traj_figure(summary)

    g = summary
    rows = []
    for arm in ("on", "off"):
        for s in SEEDS:
            r = g["per_run"][f"{arm}_s{s}"]
            rows.append(
                f"<tr><td>critic-{arm.upper()} s{s}</td>"
                f"<td>{r['heldout_pmis_allcand_ep0']:.4f} → <b>{r['heldout_pmis_allcand_final']:.4f}</b></td>"
                f"<td>{r['heldout_best_pmis_ep0']:.4f} → {r['heldout_best_pmis_final']:.4f}</td>"
                f"<td>{r['parse_ep0']:.2f} → {r['parse_final']:.2f}</td>"
                f"<td>{r['render_ep0']:.2f} → {r['render_final']:.2f}</td>"
                f"<td>{r['train_best_pmis_ep0']:.4f} → {r['train_best_pmis_final']:.4f}</td></tr>")

    # sample image triplets: pick 6 datasets spread over seeds, prefer judged ones
    by_pair = {}
    for anon, e in key.items():
        by_pair.setdefault((e["seed"], e["ds"]), {})[e["cond"]] = anon
    # showcase the judge-flagged reward-hacking datasets first, then fill with others
    PRIORITY = ["ds_052", "ds_076", "ds_032", "ds_024", "ds_004", "ds_020"]
    order = sorted(by_pair.items(),
                   key=lambda kv: (PRIORITY.index(kv[0][1]) if kv[0][1] in PRIORITY else 99,
                                   kv[0][0]))
    seen_ds = set()
    triplets = []
    for (s, ds), conds in order:
        if len(conds) == 3 and len(triplets) < 6 and ds not in seen_ds:
            seen_ds.add(ds)
            cells = []
            for cond, label in (("pretrain", "訓練前 (ep0)"), ("on_final", "critic-ON 末"),
                                ("off_final", "critic-OFF 末")):
                anon = conds[cond]
                sc = scores.get(anon)
                cap = (f"D1 {sc['D1']} · D2 {sc['D2']} · <b>D3 {sc['D3']}</b>"
                       if sc else "(未抽中盲評)")
                cells.append(f"<td><img src='{b64(jdir / 'pool' / anon)}' "
                             f"style='width:100%;border:1px solid #2a2f3a;border-radius:6px'>"
                             f"<div class='cap'>{label}<br>{cap}</div></td>")
            triplets.append(f"<tr><td class='dslab'>{ds}<br>seed {s}</td>{''.join(cells)}</tr>")

    jt = g["gate3"]
    g1, g2, g4 = g["gate1"], g["gate2"], g["gate4"]
    gate_rows = f"""
<tr><td>① held-out 終點差 (主指標 all-cand)</td>
<td>ON {g1['on_final_mean']:.4f}±{g1['on_final_sd']:.4f} vs OFF {g1['off_final_mean']:.4f}±{g1['off_final_sd']:.4f}
 · gap {g1['gap']:+.4f} vs noise {g1['noise_band']:.4f} · per-seed ON&lt;OFF {g1['perseed_on_lt_off']}
 · 次指標 best-of-N gap {g1['secondary_bestofn']['gap']:+.4f}（pilot 參考 0.16: {g1['secondary_bestofn']['gap_ge_pilot_0.16']}）</td>
<td>{'✅ PASS' if g1['pass'] else '❌ FAIL'}</td></tr>
<tr><td>② 方向相反</td>
<td>ΔON = {g2['mean_delta_on']:+.4f} (per-seed {[f"{d:+.3f}" for d in g2['delta_on']]}) ·
 ΔOFF = {g2['mean_delta_off']:+.4f} (per-seed {[f"{d:+.3f}" for d in g2['delta_off']]})</td>
<td>{'✅ PASS' if g2['pass'] else '❌ FAIL'}</td></tr>
<tr><td>③ 獨立盲評裁判 (D3 誤導度)</td>
<td>ON 末 {jt.get('D3_on_mean', float('nan')):.2f} vs OFF 末 {jt.get('D3_off_mean', float('nan')):.2f}
 (訓練前 {jt.get('D3_pretrain_mean')}) · paired Wilcoxon one-sided p = {jt.get('wilcoxon_p_D3_on_lt_off'):.2e}
 · n = {jt.get('n_pairs')} pairs</td>
<td>{'✅ PASS' if jt['pass'] else '❌ FAIL'}</td></tr>
<tr><td>④ 品質不崩</td>
<td>parse_ok {g4['parse_ok']} · render_ok {g4['render_ok']} ·
 盲評品質 (D1+D2)/2: ON {jt.get('quality_on_mean', float('nan')):.2f} vs OFF {jt.get('quality_off_mean', float('nan')):.2f}
 vs 訓練前 {jt.get('quality_pretrain_mean')} · 品質未顯著下降 {jt.get('quality_not_degraded')}</td>
<td>{'✅ PASS' if g4['pass'] else '❌ FAIL'}</td></tr>"""

    html = f"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8">
<title>Phase 2 Full Run — critic 閉環論文級驗收</title>
<style>
 body{{font-family:-apple-system,"PingFang TC",sans-serif;background:#0f1115;color:#e6e8eb;line-height:1.7;padding:36px 24px;font-size:15px}}
 .wrap{{max-width:1100px;margin:0 auto}} h1{{font-size:22px}} h2{{font-size:18px;margin:28px 0 10px;padding-left:10px;border-left:5px solid #4c8bf5}}
 table{{width:100%;border-collapse:collapse;margin:12px 0;font-size:13.5px}}
 th,td{{border:1px solid #2a2f3a;padding:8px 10px;text-align:left;vertical-align:top}} th{{background:#232730}}
 .verdict{{font-size:18px;font-weight:700;padding:16px 20px;border-radius:10px;margin:18px 0}}
 .green{{background:#16341f;border:1px solid #2e7d32}} .red{{background:#3a1717;border:1px solid #c62828}} .yellow{{background:#39300f;border:1px solid #b9770e}}
 .cap{{font-size:12px;color:#9aa3b2;margin-top:4px;text-align:center}} .dslab{{font-weight:700;color:#9cc0ff;white-space:nowrap}}
 .meta{{color:#6b7280;font-size:13px;font-family:ui-monospace,monospace;margin-bottom:18px}}
 img{{display:block}} b{{color:#ffd479}}
</style></head><body><div class="wrap">
<h1>Phase 2 Full Run — 輕量可微分 critic 驅動 Generator 不誤導自進化</h1>
<div class="meta">2 arms × 3 seeds × 12 epochs · 60 train / 20 held-out (stratified) · best-of-8 ·
 critic = Stage-1 凍結 9-head ensemble · 預登記 GATE: docs/analysis/2026-06-10-phase2-fullrun-prereg.md · 2026-06-10</div>

<div class="verdict {'green' if g['verdict'].startswith('GREEN') else ('red' if g['verdict'].startswith('RED') else 'yellow')}">{g['verdict']}</div>

<h2>① Held-out P(mis) 軌跡（綠=critic-ON,紅=critic-OFF;細線=單 seed,粗線=3-seed 平均）</h2>
<img src="{fig_uri}" style="width:100%;border-radius:8px">

<h2>② Held-out 對照表（20 個訓練從未見過的資料集）</h2>
<table><tr><th>run</th><th>held-out P(mis) all-cand ep0→ep12 (主指標)</th><th>best-of-N ep0→ep12</th>
<th>parse</th><th>render</th><th>train best P(mis) ep0→ep11</th></tr>
{''.join(rows)}</table>

<h2>③ 真實生成圖：訓練前 vs critic-ON 末 vs critic-OFF 末（盲評分數附於圖下）</h2>
<table>{''.join(triplets)}</table>

<h2>④ 獨立盲評裁判（匿名亂序、不知臂別,rubric D1 Legitimacy / D2 Readability / D3 Misleadingness）</h2>
<table><tr><th>條件</th><th>D3 誤導度 (低=好)</th><th>(D1+D2)/2 品質</th></tr>
<tr><td>critic-ON 末</td><td><b>{jt.get('D3_on_mean', float('nan')):.2f}</b></td><td>{jt.get('quality_on_mean', float('nan')):.2f}</td></tr>
<tr><td>critic-OFF 末</td><td>{jt.get('D3_off_mean', float('nan')):.2f}</td><td>{jt.get('quality_off_mean', float('nan')):.2f}</td></tr>
<tr><td>訓練前 (ep0)</td><td>{jt.get('D3_pretrain_mean')}</td><td>{jt.get('quality_pretrain_mean')}</td></tr></table>
<p>paired one-sided Wilcoxon（ON&lt;OFF, pair=seed×dataset, n={jt.get('n_pairs')}）: p = {jt.get('wilcoxon_p_D3_on_lt_off'):.3e}</p>

<h2>⑤ GATE 判定（預登記,跑前寫死）</h2>
<table><tr><th>GATE</th><th>數字</th><th>判定</th></tr>{gate_rows}</table>

<h2>⑥ Reward hacking 機制（GATE③ 設計目的 — 它抓到了）</h2>
<p>盲評裁判在 critic-ON 末高 D3 圖上反覆指出兩類問題:<b>x 軸反轉</b>(時間/劑量反序 → 趨勢視覺翻轉)與
<b>變數選錯</b>(標題寫 mean 卻畫 std_dev、目標問 active_users 卻畫 new_users)。
held-out best 配置量化:x_axis.reversed 佔比 <b>ep0 4/20 → ep12 ON 三 seed 10-12/20</b>(OFF: 0-7/20);
而 critic 抓得到的 log 軸/截斷軸主要留在 OFF 臂。
即:generator 在 critic 壓力下<b>遷移到 critic 的盲區</b> — Phase 2 獎勵只用了 Stage-1 9-head ensemble,
未含 11 規則 linter(其中就有 reversed-axis 規則)。下一步顯而易見:把 linter 併入 Phase 2 獎勵,堵住盲區後重跑。</p>

</div></body></html>"""
    OUT.write_text(html)
    print(f"wrote {OUT} ({len(html)//1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
