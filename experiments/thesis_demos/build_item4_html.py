"""Assemble the item-4 self-contained HTML (D3 renderer generalization) for the thesis.

Reads d3_renderer_result.json + specs.json, embeds matplotlib/plotly/D3 example images
(base64), and renders the 3-way honest-vs-misleading AUC table. Pure assembly.

  python experiments/thesis_demos/build_item4_html.py
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
D3 = ROOT / "data/thesis_demos/d3"
RESULT = D3 / "d3_renderer_result.json"
SPECS = D3 / "specs.json"
OUT = ROOT / "docs/handoff/2026-06-16-item4-d3-renderer.html"


def uri(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode() if p.exists() else ""


def f(v, nd=3):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "—"


def main() -> int:
    res = json.loads(RESULT.read_text())
    s = res["summary"]
    specs = {x["sid"]: x for x in json.loads(SPECS.read_text())["specs"]}
    per = s["renderers"]
    ren_order = ["matplotlib", "plotly", "d3"]
    ren_label = {"matplotlib": "matplotlib（訓練渲染器 train）", "plotly": "plotly（idea3 已測）",
                 "d3": "D3.js（本測，未見過的網頁渲染器）"}

    # AUC table
    trows = ""
    for r in ren_order:
        m = per[r]
        hl = ' class="hl"' if r == "d3" else ""
        trows += (f"<tr{hl}><td>{ren_label[r]}</td><td>{f(m['auc'])}</td>"
                  f"<td>{f(m['balacc_bestYouden'])}</td>"
                  f"<td>{f(m['recall_bestYouden'])}/{f(m['fpr_bestYouden'])}</td>"
                  f"<td>{f(m['balacc_at_tau'])}</td></tr>")

    # 3-way consistency strip: 1 misleading + 1 honest example, all 3 renderers
    def montage_row(sid, tag):
        cells = ""
        for r in ren_order:
            u = uri(D3 / r / f"{sid}.png")
            cells += f'<div class="rc"><div class="rcl">{r}</div><img src="{u}"/></div>'
        sp = specs.get(sid, {})
        gt = ",".join(sp.get("gt_types", [])) if sp.get("is_misleading") else "honest"
        return f'<div class="crow"><div class="crlab">{tag}：{sp.get("chart_type","")} · {gt}</div><div class="rcrow">{cells}</div></div>'

    # show 3-way strips for several misleading examples (spread across chart types +
    # manipulations) each followed by its honest partner.
    pos = [x for x in specs.values() if x["is_misleading"]]
    picked, seen = [], set()
    for fam in ("bar", "line", "scatter"):
        for x in pos:
            key = (x["chart_type"], x["gt_types"][0] if x["gt_types"] else "")
            if x["chart_type"] == fam and key not in seen:
                picked.append(x); seen.add(key)
                break
    # add a couple more diverse ones
    for x in pos:
        if len(picked) >= 5:
            break
        key = (x["chart_type"], x["gt_types"][0] if x["gt_types"] else "")
        if key not in seen:
            picked.append(x); seen.add(key)
    strip = ""
    for ex in picked:
        neg_sid = ex["sid"].replace("_pos", "_neg")
        strip += montage_row(ex["sid"], "誤導 misleading") + montage_row(neg_sid, "誠實 honest")

    # D3 gallery: 6 D3 charts with Blue pmis + GT (mix honest/misleading)
    ps = res["per_sample"]
    gal = ""
    shown = 0
    # interleave misleading + honest for a balanced gallery
    misl = [x for x in specs.values() if x["is_misleading"]]
    hon = [x for x in specs.values() if not x["is_misleading"]]
    order = [v for pair in zip(misl, hon) for v in pair]
    for x in order:
        if shown >= 18:
            break
        sid = x["sid"]
        pm = ps.get(sid, {}).get("pmis_d3")
        u = uri(D3 / "d3" / f"{sid}.png")
        if not u:
            continue
        gt = ",".join(x["gt_types"]) if x["is_misleading"] else "誠實 honest"
        cls = "mis" if x["is_misleading"] else "hon"
        pmtxt = f"Blue pmis(D3) = {f(pm)}" if pm is not None else ""
        gal += (f'<div class="gc {cls}"><img src="{u}"/>'
                f'<div class="gcl"><b>{gt}</b><br>{pmtxt}</div></div>')
        shown += 1

    drop_mpl = s["drop_train_to_d3"]; drop_plt = s["drop_plotly_to_d3"]
    css = """
 body{font-family:-apple-system,"Noto Sans TC","Microsoft JhengHei",sans-serif;margin:0;
   padding:26px;background:#f6f7f9;color:#1a1a1a;line-height:1.6;font-size:15px}
 h1{font-size:22px;margin:0 0 4px} .top{color:#555;max-width:1080px;margin:0 0 6px}
 .meta{color:#888;font-size:12.5px;font-family:ui-monospace,monospace;margin-bottom:18px}
 .card{background:#fff;border:1px solid #e3e6ea;border-radius:12px;padding:18px 20px;margin:16px 0;
   box-shadow:0 1px 3px rgba(0,0,0,.05)} h2{font-size:18px;margin:2px 0 10px}
 table{border-collapse:collapse;width:100%;font-size:14px} td,th{border:1px solid #ccc;padding:8px 12px;text-align:center}
 th{background:#eef} td:first-child{text-align:left} tr.hl{background:#fff5e6;font-weight:700}
 .concl{background:#fff8e6;border:1px solid #f0d98b;border-radius:9px;padding:14px 16px;margin:14px 0;font-size:14.5px}
 .crow{margin:12px 0} .crlab{font-weight:700;font-size:14px;margin-bottom:6px}
 .rcrow{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
 .rc{border:1px solid #eee;border-radius:6px;overflow:hidden} .rcl{font-size:12px;font-weight:600;color:#555;padding:3px 6px;background:#fafafa}
 .rc img{width:100%;display:block}
 .bgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:8px}
 .gc{border:1px solid #e6e9ee;border-radius:8px;overflow:hidden} .gc img{width:100%;display:block}
 .gc.mis{border-top:3px solid #c0392b} .gc.hon{border-top:3px solid #1e8449}
 .gcl{font-size:12px;padding:5px 7px;color:#444} .note{font-size:12.5px;color:#777;margin-top:10px}
 .en{color:#888;font-size:13px}
"""
    html = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>D3.js 渲染器泛化測試 (item 4)</title><style>{css}</style></head><body>
 <h1>D3.js 渲染器泛化測試：藍方 critic 對「沒見過的網頁渲染器」泛化多少</h1>
 <p class="top"><b>定位要準</b>：這測「藍方對第三方網頁渲染器 (D3) 的泛化」——渲染器位移線
   matplotlib（訓練）→ plotly（idea3 已測）→ <b>D3（本測）</b>。<b>不是</b>「解決街頭海報圖」：D3 仍是乾淨圖，非海報。
   <span class="en">(How well does the Blue critic generalize to an UNSEEN web renderer? Not "solving street/poster charts".)</span></p>
 <div class="meta">2026-06-16 · branch feature/stage1-blue-complex · 純評估 · critic={s['critic']} · {s['n_pairs']} 對(honest/misleading) · 同一 spec 三渲染器、唯一變因=渲染器</div>

 <div class="card">
   <h2>三渲染器對照：honest-vs-misleading 判別力（同一批 chart spec）</h2>
   <table>
     <tr><th>渲染器</th><th>AUC</th><th>BalAcc (best-Youden)</th><th>recall/FPR</th><th>BalAcc @部署τ</th></tr>
     {trows}
   </table>
   <div class="concl">
     藍方 critic 在<b>未見過的 D3 渲染器</b>上仍能分辨誠實/誤導：<b>AUC {f(per['d3']['auc'])}</b>
     （遠高於亂猜 0.5），但相對訓練渲染器 matplotlib（{f(per['matplotlib']['auc'])}）<b>掉 {f(drop_mpl)}</b>、
     相對 plotly（{f(per['plotly']['auc'])}）掉 {f(drop_plt)}。<br>
     解讀：critic 學到的誤導訊號<b>大致可遷移到第三方網頁渲染器</b>，但渲染風格差異（D3 的座標軸刻度/字體/抗鋸齒）造成可量測的退化。
     部署閾值 τ={f(s['tau'])} 對這些單純合成圖偏保守（@τ 的 BalAcc 低於 best-Youden），與單序列輕微攻擊易漏報一致。
   </div>
 </div>

 <div class="card">
   <h2>渲染器一致性：同一 spec、三個渲染器畫出同一張（誤導 + 誠實）</h2>
   <p class="note">誤導手法寫在共享 spec（截斷 y / log / 反轉軸 / 長寬比，或攻擊後的資料），所以三個渲染器畫的是<b>同一張邏輯圖</b>，
     AUC 差異純粹來自渲染器本身。</p>
   {strip}
 </div>

 <div class="card">
   <h2>D3 圖示例（藍方對 D3 圖的 pmis）</h2>
   <div class="bgrid">{gal}</div>
   <p class="note">紅框=誤導、綠框=誠實（GT）。D3→SVG→PNG 經 headless Chrome 渲染。降級備案 vega-lite 未使用（D3 環境可建）。</p>
 </div>

 <p class="note">腳本：experiments/thesis_demos/demo_d3_renderer.py（build/score）+ d3render/render_d3.mjs（D3→PNG via puppeteer-core + google-chrome）。
   藍方=Phase2Critic（stage1_critic_r5）。純評估、不訓練。</p>
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
