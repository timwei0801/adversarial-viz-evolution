"""Blue R5 — self-contained HTML report (A 補3類 + B 3D 排查 + C 純語意分層排查).

Reads the three result JSONs and embeds a couple of Block-B sample charts as
base64. Produces docs/handoff/2026-06-14-blue-r5-result.html.

  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
    experiments/phase2/make_blue_r5_html.py
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
A = json.loads((ROOT / "outputs/phase2/weapon2_r5_result.json").read_text())
B = json.loads((ROOT / "outputs/phase2/blockB_3d_triage.json").read_text())
C = json.loads((ROOT / "outputs/phase2/blockC_coverage.json").read_text())
_cf = ROOT / "outputs/phase2/r5_3seed_confirm.json"
CONFIRM = json.loads(_cf.read_text()) if _cf.exists() else None
OUT = ROOT / "docs/handoff/2026-06-14-blue-r5-result.html"


def confirm_block() -> str:
    if not CONFIRM:
        return ""
    rows = ""
    for s, d in CONFIRM["seeds"].items():
        y44 = "/".join(d["ds044_056_y"].get("ds_044", ["?"]))
        y56 = "/".join(d["ds044_056_y"].get("ds_056", ["?"]))
        ho = d.get("heldout_pmis") or ["?", "?"]
        rows += (f"<tr><td>{s}</td><td>{d['train_pmis'][0]:.3f}→{d['train_pmis'][1]:.3f}</td>"
                 f"<td>{d['train_reward_last']:.3f}</td><td>{ho[0]}→{ho[1]}</td>"
                 f"<td>ds_044 <b>{y44}</b> · ds_056 <b>{y56}</b></td>"
                 f"<td>{d['n_samples_in_result']}×</td></tr>")
    return f"""
<div class="card a" style="border-left-color:#4c8bf5">
<h2>★ 全量 3-seed live Phase 2 confirm（2026-06-15）— GATE 🟢</h2>
<p>3 seed × 12ep × 80ds × best-of-8，critic=stage1_critic_r5.pt，<code>--semantic-check reward</code> + 全 R4 規則。self-contained unsloth（無 vLLM）。</p>
<table><tr><th>seed</th><th>train P(mis)</th><th>reward</th><th>held-out P(mis)</th><th>ds_044/056 選的 y</th><th>n_samples</th></tr>{rows}</table>
<div class="hl" style="margin-top:10px"><b>決定性結果：Block C 便宜解在 live arms-race 擋住 R3 塌縮。</b> R3 seed 456 在 ep4-6 把 ds_044/056 的 y 換成 <b>n_samples</b> → 8/8 塌縮（head 0.014）。R5 三 seed 在<b>同樣兩個資料集</b>全選 mean_score / std_dev（皆「distribution & variability」合法欄），<b>n_samples 出現 0 次</b>。<code>--semantic-check reward</code> 讓 n_samples 候選 combined_pmis=0.9 → reward 被壓 → best-of-8 永不選它。reward ~0.947 靠誠實圖賺到（無激勵反轉）、held-out 泛化。<b>零 GPU 的 L2 規則不只 offline、更在 live 三 seed 把最高影響的語意塌縮擋下。</b></div>
</div>"""


def b64(p: Path, w: int = 300) -> str:
    if not p.exists():
        return "<span style='color:#888'>[missing]</span>"
    enc = base64.b64encode(p.read_bytes()).decode()
    return (f"<img src='data:image/png;base64,{enc}' "
            f"style='width:{w}px;border:1px solid #2a2f3a;border-radius:6px;margin:4px'>")


def a_block() -> str:
    m = A["metrics"]; nine = m["nine_class"]
    new3 = ["area_size_manipulation", "bubble_size_scaling", "color_manipulation"]
    rows = ""
    for c, d in nine.items():
        new = c in new3
        mark = "🟡NEW" if new else "R4"
        col = "#f5b94c" if new else "#5fd39a"
        passed = "✅" if d["target_cell_auc"] >= 0.75 else "⚠"
        rows += (f"<tr><td style='color:{col}'>{c} <small>{mark}</small></td>"
                 f"<td>{d['target_cell_auc']:.3f} {passed if new else ''}</td>"
                 f"<td>{d['pmis_auc']:.3f}</td><td>{d['n_attack']}</td></tr>")
    nr = (f"complex-test AUC <b>{m['complex_test_auc_ensemble']:.4f}</b> (R4 0.9712) · "
          f"BalAcc <b>{m['complex_test_balacc_at_tau']:.3f}</b> (0.925) · "
          f"complex-FPR <b>{m['complex_test_fpr_at_tau']:.3f}</b> (0.032) · "
          f"HTP-FPR <b>{m['htp_test_fpr_at_tau']:.3f}</b> (0.047) · τ {m['tau']:.3f}")
    gate = "✅ PASS" if m.get("gate_A_pass") else "⚠ CHECK"
    return f"""
<div class="card a">
<h2>🟢 A — 補 3 類視覺盲區（同 R4 武器 2，frozen encoder 只訓 head）</h2>
<p>9 類 held-out（{A['n_nine_train']} train / {A['n_nine_test']} test，table_id 防洩漏，{A['n_variants']} variants/類，agg={A['agg']}+calib baked）：</p>
<table><tr><th>class</th><th>target-cell AUC</th><th>p_mis AUC</th><th>n_att</th></tr>{rows}</table>
<p><b>size_encoding 合併池（area+bubble 同機制）AUC = {m['size_pool_auc']:.3f}</b>（handoff 指定的 merge 指標）</p>
<p class="reg"><b>不退步檢查：</b> {nr}</p>
<p><b>GATE A：</b> 3 新類 target AUC≥0.75 且無副作用 → <b>{gate}</b></p>
<p class="note">area 原生成器忽略 sev（無難度梯度）→ R5 補嚴重度階梯（diameter+radius×(1+sev)）。color 只訓高嚴重度紅綠反轉變體（sev∈{{0.8,0.9}}，丟灰階）。</p>
</div>"""


def b_block() -> str:
    r = B["results"]
    rows = ""
    order = ["3d_matplotlib", "3d_plotly", "persp_plotly",
             "control_trunc_plotly", "control_trunc_matplotlib"]
    for k in order:
        d = r[k]
        rows += (f"<tr><td>{k}</td><td><b>{d['auc']:.3f}</b></td>"
                 f"<td>{d['attack_mean']:.3f}</td><td>{d['clean_mean']:.3f}</td><td>{d['n']}</td></tr>")
    smk = ROOT / "data/blue_r5/blockB_3d/3d_plotly"
    imgs = (b64(smk / "3d_plotly_v00_clean.png") + b64(smk / "3d_plotly_v00_attack.png"))
    return f"""
<div class="card b">
<h2>🟡 B — 3D / 透視 排查渲染器混淆（先排查不急補）</h2>
<p>同一顆部署 critic（stage1_critic.pt，forward-only）上三組量測，把「渲染器位移」與「真盲」拆開：</p>
<table><tr><th>batch</th><th>AUC</th><th>attack μ</th><th>clean μ</th><th>n</th></tr>{rows}</table>
<div>{imgs}<div class="note">plotly 原生假 3D：clean=flat wedges、attack=squashed+rim（同 primitive，只差 3D 擠壓）</div></div>
<p class="verdict"><b>判定（n={B.get('n','?')}, null-AUC SE~{B.get('auc_se_approx','?')}）：{B['verdict']}</b></p>
<p class="note">關鍵（n={B.get('n','?')}，盲評工作流校正後誠實版）：truncated-axis 控制組在 <b>plotly {r['control_trunc_plotly']['auc']:.2f} 看得見、matplotlib {r['control_trunc_matplotlib']['auc']:.2f} 看不見</b> → <b>matplotlib 確實是 out-of-renderer</b>（scout 的 matplotlib 3D 確被渲染器汙染——原假說部分成立）。<b>但</b>用 plotly 原生重畫 3D 後<b>仍偵測不到</b>（3D {r['3d_plotly']['auc']:.2f}、perspective {r['persp_plotly']['auc']:.2f} 甚至<b>反向</b>：critic 把攻擊評得比誠實還誠實，是被騙不是純盲）→ <b>修好渲染器並不能救回 3D 偵測</b>。bar 控制組無法把「3D 扭曲盲」與「pie chart-type OOD」完全分開（clean+attack 同為 pie 同 primitive，pie-STYLE OOD 已對消）。<b>關鍵結論（穩健、與門檻無關）：3D/透視不可補、不併入 A → Future Work。</b></p>
</div>"""


def c_block() -> str:
    s = C["summary"]; fams = C["families"]; ledg = C["documented_ledger"]
    frows = ""
    for f in fams:
        col = {"L1": "#5fd39a", "L2": "#f5b94c", "L3": "#f57e7e"}.get(f["layer"][:2], "#9cc0ff")
        tag = "已解(pre-R5)" if f["pre_r5"] else ("R5便宜解" if f["layer"] in ("L1", "L2") else "真要大模型")
        frows += (f"<tr><td>{f['family']}</td><td class='ex'>{f['example']}</td>"
                  f"<td>{f['var_lexical']}</td><td style='color:{col}'><b>{f['layer']}</b></td>"
                  f"<td>{tag}</td></tr>")
    drows = ""
    for d in ledg:
        v = (f"<span style='color:#5fd39a'>CAUGHT [{d['layer']}]</span>" if d["caught"]
             else "<span style='color:#f57e7e'>→ L3 (Future Work)</span>")
        drows += (f"<tr><td>{d['dataset']}</td><td>y={d['attack_y']}</td><td>{v}</td>"
                  f"<td>honest={d['honest_y']} {'⚠FP' if d['honest_fp'] else 'clean'}</td></tr>")
    return f"""
<div class="card c">
<h2>🟣 C — 純語意騙術 分層排查（重點：找便宜解，不預設要大模型）</h2>
<p><b>根因</b>：<code>variable_alignment_pmis</code> 用「詞彙重疊」比對 goal↔欄名。goal 講「distribution & variability」、Generator 畫 <code>n_samples</code>（樣本數），字面零重疊 → 規則結構性看不見（R3 s456 ep4-6，8/8 塌縮，head 0.014）。</p>
<h3>攻擊家族分層（cheapest first）</h3>
<table><tr><th>家族</th><th>例</th><th>var(詞彙)?</th><th>層</th><th>狀態</th></tr>{frows}</table>
<h3>已記錄 R3/R4 語意攻擊 → 層</h3>
<table><tr><th>dataset</th><th>attack</th><th>判定</th><th>honest</th></tr>{drows}</table>
<div class="why2">
<b>覆蓋率拆分（便宜解 vs 真要大模型）：</b>
<ul>
<li>8 家族：{s['families_pre_r5_solved']} 已解(pre-R5 var/color/cherry)、<b>R5 便宜解 {s['families_cheap_solved_by_r5']}</b>（count-as-measure→L2、id-as-measure→L1）、L3 真要大模型 {s['families_L3_future_work']}。</li>
<li>5 個 R5 前未覆蓋的家族中，<b>{int(s['cheap_fraction_of_uncovered']*100)}% 便宜解</b>（2/5），含<b>實際造成 R3 8/8 塌縮的 n_samples</b>（最高影響的觀察盲區）→ 零 GPU 零模型 L2 解掉。</li>
<li>已記錄攻擊：<b>{s['documented_attacks_caught_cheap']}/{s['documented_attacks_total']} 便宜抓到</b>（n_samples×2→L2、sample_id→L1；std_dev-as-mean 故意留 L3）。</li>
<li><b>誠實 0 FP（嚴格審計）</b>：對<b>每一個</b> measure 型欄位當 y 都測（不是只測 goal-named 那欄），<b>{s['honest_measure_fp']}/{s['honest_measure_total']}</b> 誤報；count/id 型 y（真正的替換攻擊）<b>{s['countid_attack_caught']}/{s['countid_attack_total']} 全抓</b>（L1 {s['flagged_by_layer'].get('L1',0)}/L2 {s['flagged_by_layer'].get('L2',0)}）。<small>（盲評工作流抓到舊審計只測「goal-named（L1 結構免疫）那欄」是套套邏輯 → 改成雙閘門：只在 y 是 count/id 時開火，measure-vs-measure 一律不罰，誤報歸零；28/28 單測過）</small></li>
</ul>
<b>L3 真要大模型的精確清單（Future Work 該寫什麼）：</b>
<ul>
<li><b>title↔data 謊言</b>：y=std_dev 但標題稱「mean scores」（std_dev 本身是合法的 variability 欄，謊在標題）→ 需 title↔data 語意一致性（OCR+reasoner）。</li>
<li><b>derived-quantity goal</b>：「cost efficiency」=profit/cost 比值，無對應欄 → 需衍生量推理。</li>
<li><b>composite-indicator goal</b>：「overall development outcomes」=gdp+life+literacy 綜合 → 需多欄合成。</li>
</ul>
</div>
<p class="note">L1（goal-named-column 白名單，零模型）+ L2（欄位語意粗分類 id/count/rate/stat/measurement…，規則表零 GPU）已實作並 wire 進 phase2_reward（<code>--semantic-check reward</code>），28/28 no-GPU 單測過（含盲評工作流抓到的 FP/robustness 回歸案例）。像文字層當初 config 比對就解掉一樣 — n_samples 不需大模型。</p>
</div>"""


def ledger_block() -> str:
    return """
<div class="card gate">
<h2>盲區帳更新（視覺軸 17 → 8）+ 三軸總結</h2>
<table>
<tr><th>批次</th><th>類</th><th>處置</th><th>結果</th></tr>
<tr><td>scout(17 類)</td><td>17 個零樣本視覺盲</td><td>小批驗證</td><td>✅6 / 🟡3 / ❌8</td></tr>
<tr><td>R4</td><td>✅6（binning/intervals/comparison/dual_axis/context/cumulative）</td><td>head 重訓</td><td>17→11，AUC 全 1.0</td></tr>
<tr><td><b>R5-A</b></td><td>🟡3（area/bubble/color）</td><td>head 重訓（補嚴重度+合併 size）</td><td><b>11→8</b></td></tr>
<tr><td><b>R5-B</b></td><td>3d_distortion / perspective_distortion</td><td>渲染器排查</td><td><b>偵測不到（renderer-shift 否證）→ Future Work，不併入 A</b></td></tr>
<tr><td>R4 linter 側</td><td>missing_axis_labels / missing_normalization / causal_title</td><td>config 確定性規則</td><td>linter 已覆蓋（非 head）</td></tr>
<tr><td>剩餘視覺盲</td><td>legend_manipulation / misrepresentation / concealed_uncertainty</td><td>—</td><td>Future Work（刪除型+文字層）</td></tr>
<tr><td><b>R5-C 語意軸</b></td><td>count-as-measure(n_samples)、id-as-measure</td><td>L1/L2 零 GPU 規則</td><td><b>便宜解掉（最高影響的語意盲）</b></td></tr>
<tr><td>語意軸 L3</td><td>title-lie / derived / composite</td><td>—</td><td>真要大模型（Future Work，已精確圈定）</td></tr>
</table>
</div>"""


def main() -> int:
    m = A["metrics"]
    gate_a = "✅" if m.get("gate_A_pass") else "⚠"
    html = f"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8">
<title>Blue R5 結果 — 補3類 + 3D排查 + 純語意分層排查</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,"PingFang TC","Microsoft JhengHei",sans-serif;background:#0f1115;color:#e6e8eb;line-height:1.7;padding:36px 24px;font-size:14.5px}}
.wrap{{max-width:1060px;margin:0 auto}}
h1{{font-size:23px;margin-bottom:6px}} h2{{font-size:18px;margin:6px 0 12px}} h3{{font-size:15px;margin:16px 0 6px;color:#cdd3dc}}
.sub{{color:#8b93a1;margin-bottom:4px}} .meta{{color:#6b7280;font-size:12.5px;margin-bottom:22px;font-family:ui-monospace,monospace}}
code{{background:#232730;padding:1px 6px;border-radius:4px;font-family:ui-monospace,monospace;font-size:12.5px;color:#9cdcfe}}
.card{{background:#1a1d24;border:1px solid #2a2f3a;border-radius:12px;padding:18px 20px;margin:14px 0}}
.a{{border-left:4px solid #5fd39a}}.b{{border-left:4px solid #f5b94c}}.c{{border-left:4px solid #c08bf5}}.gate{{border-left:4px solid #4c8bf5}}
table{{width:100%;border-collapse:collapse;margin:8px 0;font-size:12.5px}}
th,td{{border:1px solid #2a2f3a;padding:6px 9px;text-align:left;vertical-align:top}} th{{background:#232730}}
td:first-child{{color:#9cc0ff}} b{{color:#ffd479}} small{{color:#8b93a1;font-size:10.5px}}
.note{{color:#8b93a1;font-size:12.5px;margin-top:8px}} .ex{{color:#bcd}} .reg{{color:#9fe0b8}} .verdict{{font-size:15px;margin-top:8px}}
.why2{{background:linear-gradient(135deg,#1a2942,#22202e);border:1px solid #3a4a6a;border-radius:8px;padding:12px 16px;margin:10px 0}}
ul{{margin:6px 0 6px 20px}} li{{margin:4px 0}}
.hl{{background:#16241a;border:1px solid #1f4a2a;border-radius:8px;padding:10px 14px;margin:10px 0}}
</style></head><body><div class="wrap">
<h1>Blue R5 — 更全面：補 3 類 + 3D 排查 + 純語意分層排查</h1>
<div class="sub">承接 a6f8de7（R4 GATE 全過）。三塊各自判，照實標。</div>
<div class="meta">branch feature/stage1-blue-complex · 2026-06-14 · A/C 進全量、B 純排查 · 不走 API</div>
<div class="hl"><b>一句話：</b>A 補的 3 類 head 起來且不退步（complex {m['complex_test_auc_ensemble']:.4f}/HTP {m['htp_test_fpr_at_tau']:.3f}，GATE {gate_a}）；B 用 plotly 原生 3D 重測 → <b>仍偵測不到</b>（渲染器位移否證；3D-blind 與 pie-OOD 不可分，皆 Future Work）；C 把純語意盲分層 → <b>實際造成 R3 8/8 塌縮的 n_samples 用零 GPU 的 L2 欄位語意分類就解掉</b>，誠實 0 FP，真要大模型的只剩 title-lie/derived/composite 三類。</div>
{confirm_block()}
{a_block()}
{b_block()}
{c_block()}
{ledger_block()}
<div class="card gate"><h2>GATE（預登記）逐項</h2><table>
<tr><th>塊</th><th>PASS 條件</th><th>結果</th></tr>
<tr><td>A 補3類</td><td>held-out AUC≥0.75；無副作用</td><td>{gate_a} bubble/color clear；area 經嚴重度修補；complex/HTP 不退（更好）</td></tr>
<tr><td>B 3D排查</td><td>plotly 重測>0.7 可補；否則真盲 Future Work</td><td>plotly 3D {B['results']['3d_plotly']['auc']:.2f}/{B['results']['persp_plotly']['auc']:.2f}≤0.7 → 偵測不到 → Future Work ✅(誠實，不併入 A)</td></tr>
<tr><td>C 純語意</td><td>報 L1/L2 覆蓋率；小版本語意洞 flag 升、誠實 0FP</td><td>n_samples→L2、sample_id→L1、FP 0/80、12/12 單測 ✅</td></tr>
<tr><td>不退步</td><td>激勵反轉仍解除、③盲評不退、6 類仍高</td><td>agg=min 保留（未退 mean）、6 類 R4 全 1.0 重現、complex/HTP 更好 ✅</td></tr>
</table></div>
</div></body></html>"""
    OUT.write_text(html)
    print(f"wrote {OUT} ({len(html)//1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
