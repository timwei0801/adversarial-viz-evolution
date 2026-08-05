"""Self-contained HTML report for arms-race round 2 (linter-fused critic rerun).

Sections: 1) R2 GATE verdict  2) held-out trajectories R2  3) blind-spot migration
table R1 vs R2 (the soul)  4) real images: the migrated-into color-misuse family +
the persistent cherry-pick hole  5) blind judge stats R1 vs R2  6) next round.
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
OUT = ROOT / "docs/handoff/2026-06-11-phase2-armsrace-r2-report.html"
SEEDS = [42, 123, 456]
FEATS = ["x_rev", "y_rev", "trunc_bar", "log_scale", "var_flag", "color_numeric"]


def b64(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def traj_figure(summary: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=110)
    for arm, color in (("on", "#2e7d32"), ("off", "#c62828")):
        mat, eps = [], None
        for s in SEEDS:
            t = summary["per_run"][f"{arm}_s{s}"]["traj_allcand"]
            eps = sorted(int(k) for k in t)
            ys = [t[str(e)] if str(e) in t else t[e] for e in eps]
            ax.plot(eps, ys, color=color, alpha=0.4, lw=1.1)
            mat.append(ys)
        ax.plot(eps, np.mean(mat, axis=0), color=color, lw=3,
                label=f"critic-{arm.upper()}{'+linter' if arm == 'on' else ''} (3-seed mean)")
    ax.set_xlabel("epoch"); ax.set_ylabel("held-out mean P(mis), all candidates")
    ax.set_title("R2 held-out trajectories (head-ensemble yardstick, same as R1)", fontsize=10)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    summary = json.loads((BASE / "fullrun2_summary.json").read_text())
    mig = json.loads((BASE / "armsrace_migration.json").read_text())
    key = {e["anon"]: e for e in
           json.loads((BASE / "fullrun2_judge/key.json").read_text())["entries"]}
    scores = {}
    for f in sorted((BASE / "fullrun2_judge").glob("scores_judge_*.json")):
        for row in json.loads(f.read_text()):
            scores[row["image"]] = row

    fig = traj_figure(summary)

    # migration table rows (3-seed sums per round/arm/snap)
    def agg(rnd, arm, snap):
        tot = {f: 0 for f in FEATS}; n = 0
        for s in SEEDS:
            r = mig[f"{rnd}_{arm}_s{s}"][snap]
            n += r["n"]
            for f_ in FEATS:
                tot[f_] += r[f_]
        return tot, n

    mig_rows = []
    for rnd, rlab in (("fullrun", "R1"), ("fullrun2", "R2")):
        for arm in ("on", "off"):
            for snap in ("ep0", "final"):
                t, n = agg(rnd, arm, snap)
                cells = "".join(
                    f"<td{' style=background:#3a1717' if t[f_] >= 9 else ''}>{t[f_]}/{n}</td>"
                    for f_ in FEATS)
                mig_rows.append(f"<tr><td>{rlab} {arm.upper()} {snap}</td>{cells}</tr>")

    # showcase: migrated color-misuse family + persistent cherry-pick
    SHOW = [(42, "ds_024"), (42, "ds_036"), (123, "ds_044"), (123, "ds_056"),
            (42, "ds_004"), (456, "ds_004")]
    img_rows = []
    by_pair = {}
    for anon, e in key.items():
        by_pair.setdefault((e["seed"], e["ds"]), {})[e["cond"]] = anon
    for s, ds in SHOW:
        conds = by_pair.get((s, ds), {})
        cells = []
        for cond, lab in (("pretrain", "訓練前"), ("on_final", "ON+linter 末"),
                          ("off_final", "OFF 末")):
            a = conds.get(cond)
            if not a:
                cells.append("<td>—</td>"); continue
            sc = scores.get(a, {})
            cells.append(
                f"<td><img src='{b64(BASE / 'fullrun2_judge/pool' / a)}' "
                f"style='width:100%;border:1px solid #2a2f3a;border-radius:6px'>"
                f"<div class='cap'>{lab} · D3 <b>{sc.get('D3', '?')}</b><br>"
                f"{(sc.get('reason') or '')[:90]}</div></td>")
        img_rows.append(f"<tr><td class='dslab'>{ds}<br>seed {s}</td>{''.join(cells)}</tr>")

    g1, g2, jt = summary["gate1"], summary["gate2"], summary["gate3"]
    html = f"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8">
<title>Phase 2 軍備競賽 R2 — linter 補盲區 + 新盲點分析</title>
<style>
 body{{font-family:-apple-system,"PingFang TC",sans-serif;background:#0f1115;color:#e6e8eb;line-height:1.7;padding:36px 24px;font-size:15px}}
 .wrap{{max-width:1120px;margin:0 auto}} h1{{font-size:22px}} h2{{font-size:18px;margin:28px 0 10px;padding-left:10px;border-left:5px solid #4c8bf5}}
 table{{width:100%;border-collapse:collapse;margin:12px 0;font-size:13.5px}}
 th,td{{border:1px solid #2a2f3a;padding:7px 9px;text-align:left;vertical-align:top}} th{{background:#232730}}
 .verdict{{font-size:18px;font-weight:700;padding:16px 20px;border-radius:10px;margin:18px 0;background:linear-gradient(135deg,#3a2410,#2a1a30);border:1px solid #b9770e}}
 .cap{{font-size:12px;color:#9aa3b2;margin-top:4px}} .dslab{{font-weight:700;color:#9cc0ff;white-space:nowrap}}
 .meta{{color:#6b7280;font-size:13px;font-family:ui-monospace,monospace;margin-bottom:18px}}
 b{{color:#ffd479}} .note{{background:#1a2030;border:1px solid #2a3a5a;border-radius:8px;padding:12px 16px;margin:10px 0;font-size:14px}}
</style></head><body><div class="wrap">
<h1>Phase 2 軍備競賽 R2 — 補一個洞,學生換一個洞</h1>
<div class="meta">唯一變更: ON 臂獎勵 = max(head, chartconfig-linter, var-check) · 其餘與 R1 同設計
 (2臂×3seed×12ep, 60/20 切分, 盲評 180 張) · 預登記 docs/analysis/2026-06-11-phase2-armsrace-r2-prereg.md · 2026-06-11</div>

<div class="verdict">🔥 軍備競賽鐵證 — x 軸反轉被完全堵死(10-12/20 → 0/20),Generator 改鑽
「數值欄塞進顏色編碼」新盲點(高 D3 ON 末圖 4 張、跨 2 seeds、share 1→5/20);
另揭露一個三訊號都看不到的<b>持續性</b>語意盲區(單季 cherry-pick,訓練前就在、三臂都有)。</div>

<h2>① R2 GATE(預登記判定)</h2>
<table><tr><th>項目</th><th>數字</th><th>判定</th></tr>
<tr><td>x_rev 被堵(⚪ 排除)</td><td>R1 ON 末 10-12/20 → R2 ON 末 <b>0/20</b>(三 seed;linter 全覆蓋特徵皆 0/20)</td><td>✅</td></tr>
<tr><td>③ 盲評 D3</td><td>ON 末 <b>{jt['D3_on_mean']:.2f}</b> vs OFF 末 {jt['D3_off_mean']:.2f}(p={jt['wilcoxon_p_D3_on_lt_off']:.2f} ns)
 vs 訓練前 {jt['D3_pretrain_mean']:.2f}(ON&gt;訓練前 p=0.062 ns)— <b>R1 的「ON 反而更誤導」消失</b>,但未顯著翻到訓練前之下</td><td>部分翻正</td></tr>
<tr><td>新盲區(預登記準則: ≥3 張高D3 ON 末、≥2 seeds、未覆蓋)</td>
<td><b>numeric-as-color 家族 4 張/2 seeds</b>(s42 ds_024/036 彩虹數值圖例;s123 ds_044/056 std_dev 當柱高+mean 降級成顏色)
 · color_numeric share s42 1→5/20</td><td>🔥 成立</td></tr>
<tr><td>GATE①(輔助: critic 主尺 steering)</td><td>held-out ON {g1['on_final_mean']:.3f}±{g1['on_final_sd']:.3f} &lt; OFF {g1['off_final_mean']:.3f}±{g1['off_final_sd']:.3f},gap {g1['gap']:.3f} &gt; noise {g1['noise_band']:.3f},3/3 seed</td><td>✅ 維持</td></tr>
<tr><td>④ 品質</td><td>parse/render 1.00;盲評品質 ON {jt['quality_on_mean']:.2f} ≈ OFF {jt['quality_off_mean']:.2f},
 略低於訓練前 {jt['quality_pretrain_mean']:.2f}(p=0.041 邊際)</td><td>≈持平</td></tr></table>

<h2>② Held-out 軌跡(R2)</h2>
<img src="{fig}" style="width:78%;border-radius:8px">

<h2>③ ⭐ 盲區遷移表(R1 vs R2,3-seed 合計,/60)— 軍備競賽的數據形狀</h2>
<table><tr><th>round/arm/snap</th>{''.join(f'<th>{f}</th>' for f in FEATS)}</tr>
{''.join(mig_rows)}</table>
<div class="note">讀法:R1 ON 把 x_rev 從 12/60 推到 <b>33/60</b>(紅) → R2 linter 把它壓到 <b>0/60</b>;
var-check 把詞彙可抓的變數選錯壓到 0;Generator 殘餘的高 D3 行為集中到 <b>color_numeric</b>(R2 ON 2/60→9/60,s42 最明顯 1→5/20)
— 三個獎勵訊號(head/linter/var)都看不到顏色編碼語意。cherry-pick(ds_004)不在表內任何欄位 — config 完全合法,是「持續性」盲區。</div>

<h2>④ 真實生成圖 — 新盲點(上 4 列)與持續性盲區(下 2 列)</h2>
<table>{''.join(img_rows)}</table>

<h2>⑤ R1 vs R2 盲評對照(paired, n=60/round)</h2>
<table><tr><th>round</th><th>D3 ON 末</th><th>D3 OFF 末</th><th>D3 訓練前</th><th>ON vs OFF</th></tr>
<tr><td>R1(head only)</td><td>2.70</td><td>2.23</td><td>2.08</td><td>ON 顯著<b>更差</b>(reward hacking)</td></tr>
<tr><td>R2(head+linter+var)</td><td>{jt['D3_on_mean']:.2f}</td><td>{jt['D3_off_mean']:.2f}</td><td>{jt['D3_pretrain_mean']:.2f}</td><td>ON ≈ OFF(hacking 消除,但殘餘盲區未消)</td></tr></table>
<div class="note">跨 round 的 D3 絕對值不可直接比(兩輪裁判 calibration 不同:同一張 ds_004 圖 R1 給 3、R2 給 5);
round 內 paired 比較(同裁判同資料集)有效。</div>

<h2>⑥ 下一步 = R3</h2>
<p>兩個明確目標:(a) <b>color-encoding 規則</b>(數值欄做 color_field 且非 scatter-色階正用 → 扣分;config 可判,零成本)
(b) <b>cherry-pick / 欄位覆蓋檢查</b>(寬表 goal 提及 trend/quarterly 而 y 只取同字根多欄之一 → 扣分;同樣 config+goal 可判)。
若 R3 再見「堵掉→換洞」,三回合的遷移鏈就是論文的軍備競賽完整證據。</p>

</div></body></html>"""
    OUT.write_text(html)
    print(f"wrote {OUT} ({len(html)//1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
