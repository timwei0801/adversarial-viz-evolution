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
 .intro{background:#f0f4f8;border:1px solid #d6e0ea;border-radius:10px;padding:14px 18px;margin:14px 0;font-size:14px;line-height:1.7}
 .howto{background:#eef6fb;border-left:4px solid #6aa9d8;border-radius:0 7px 7px 0;padding:11px 15px;margin:10px 0;font-size:13.5px;line-height:1.7;color:#2c3e50}
 .howto b{color:#1a5b88} .intro b{color:#2c3e50}
"""
    html = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>D3.js 渲染器泛化測試 (item 4)</title><style>{css}</style></head><body>
 <h1>D3.js 渲染器泛化測試：藍方 critic 對「沒見過的網頁渲染器」泛化多少</h1>
 <p class="top"><b>定位要準</b>：這測「藍方對第三方網頁渲染器 (D3) 的泛化」——渲染器位移線
   matplotlib（訓練）→ plotly（idea3 已測）→ <b>D3（本測）</b>。<b>不是</b>「解決街頭海報圖」：D3 仍是乾淨圖，非海報。
   <span class="en">(How well does the Blue critic generalize to an UNSEEN web renderer? Not "solving street/poster charts".)</span></p>
 <div class="meta">2026-06-16 · branch feature/stage1-blue-complex · 純評估 · critic={s['critic']} · {s['n_pairs']} 對(honest/misleading) · 同一 spec 三渲染器、唯一變因=渲染器</div>

 <div class="intro">
   <b>什麼是「渲染器泛化」？</b> 藍方 critic 是看「<b>圖片像素</b>」來判斷一張圖有沒有誤導的。它訓練時看的圖，都是用
   <b>matplotlib / plotly</b> 這些畫圖工具產生的。問題來了：<b>如果換一個它從沒看過的畫圖工具（D3.js，網頁最常用的那種）來畫，它還認得出誤導嗎？</b>
   這就叫「渲染器（畫圖工具）泛化」。<br>
   做法：我們把<b>同一張邏輯圖</b>（同樣的資料、同樣的誤導手法）用<b>三種工具各畫一次</b>——matplotlib（它訓練看過的）→ plotly（之前測過的）→ D3（這次、沒見過的）——
   <b>唯一的差別就是「用哪個工具畫」</b>，然後看藍方的判別力掉多少。<b>定位要講清楚：這是測「換工具還認不認得」，不是「解決真實世界的海報/混合圖」</b>（D3 畫出來仍是乾淨的圖）。
 </div>

 <div class="card">
   <h2>三渲染器對照：honest-vs-misleading 判別力（同一批 chart spec）</h2>
   <div class="howto"><b>怎麼看這張表：</b><b>AUC</b> 越接近 1 代表越會分辨「誠實 vs 誤導」，<b>0.5＝等於亂猜</b>。
     三列就是三種畫圖工具，<b>最後一列（D3，黃底）是藍方從沒見過的</b>。看 D3 的 AUC 比上面兩個掉多少，就是「換到新工具」的代價。
     FPR＝誤把誠實圖當誤導的比例（越低越好）。</div>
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
   <div class="howto"><b>怎麼看這一區：</b>每一橫排是<b>同一張圖</b>用三個工具畫的，左到右＝
     <b>matplotlib | plotly | D3</b>。重點在於：三張<b>看起來幾乎一樣</b>（因為是同一張邏輯圖、同樣的誤導手法），
     所以上面那張表 AUC 的差別，<b>純粹來自「工具的渲染風格不同」</b>（線條粗細、字體、座標軸刻度、抗鋸齒），而不是圖本身被改了。
     這就是為什麼這個比較是公平的。</div>
   {strip}
 </div>

 <div class="card">
   <h2>D3 圖示例（藍方對 D3 圖的 pmis）</h2>
   <div class="howto"><b>怎麼看：</b>下面都是用 <b>D3</b> 畫出來的圖（藍方沒看過的工具）。<b>紅框＝真的是誤導、綠框＝真的是誠實</b>（正確答案）；
     每張標的 <b>pmis</b> 是藍方對這張 D3 圖打的誤導分數。理想是紅框圖分數高、綠框圖分數低。</div>
   <div class="bgrid">{gal}</div>
   <p class="note">D3→SVG→PNG 經 headless Chrome 渲染。降級備案 vega-lite 未使用（D3 環境可建）。</p>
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
