"""Assemble the item-3 self-contained HTML (external baseline) for the thesis.

Reads external_baseline_result.json + the per-judge prediction files + manifest, and
renders the judge x group (BalAcc/AUC/FPR) table, a few example images with each judge's
verdict, and the "why a big MLLM can't be a critic" moat box. Pure assembly.

  python experiments/thesis_demos/build_item3_html.py
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data/thesis_demos/external"
RESULT = EXT / "external_baseline_result.json"
MANIFEST = EXT / "manifest.json"
OUT = ROOT / "docs/handoff/2026-06-16-item3-external-baseline.html"

JUDGE_LABEL = {"blue": "我們的藍方 (Blue critic, stage1_critic_r5)",
               "claude": "Claude (API, 大模型)", "gpt4o": "GPT-4o (API)",
               "llava": "llava:13b (本地 Ollama, 13B)"}
GROUP_LABEL = {"synthetic_ours": "我們的合成攻擊圖 (synthetic, in-dist)",
               "real": "真實圖 (MisleadingChartQA + HTP)"}


def f(v, nd=3):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) and v == v else "—"


def uri_from_path(p: str, max_edge=420) -> str:
    from PIL import Image
    im = Image.open(p).convert("RGB")
    if max(im.size) > max_edge:
        s = max_edge / max(im.size)
        im = im.resize((int(im.width * s), int(im.height * s)))
    b = io.BytesIO(); im.save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def main() -> int:
    res = json.loads(RESULT.read_text())
    table = res["table"]
    groups = res["groups"]
    judges = [j for j in ["blue", "claude", "gpt4o", "llava"] if j in table]

    # judge x group table
    head = "<tr><th>判定者 (judge)</th>" + "".join(
        f"<th>{GROUP_LABEL[g]}<br><span class='sub'>BalAcc / AUC / FPR / recall</span></th>"
        for g in groups) + "</tr>"
    rows = ""
    for j in judges:
        cells = ""
        for g in groups:
            m = table[j].get(g, {})
            hl = ""
            cells += (f"<td{hl}>{f(m.get('balacc'))} / {f(m.get('auc'))} / "
                      f"{f(m.get('fpr'))} / {f(m.get('recall'))}</td>")
        jcls = ' class="blue"' if j == "blue" else ""
        rows += f"<tr{jcls}><td>{JUDGE_LABEL[j]}</td>{cells}</tr>"

    # example strip: 4 images (2 syn, 2 real; mixed honest/mis) with each judge's verdict
    man = {it["sid"]: it for it in json.loads(MANIFEST.read_text())["items"]}
    preds_by_judge = {}
    for j in judges:
        jp = EXT / f"judge_{j}.json"
        if jp.exists():
            preds_by_judge[j] = {p["sid"]: p for p in json.loads(jp.read_text())["preds"]}

    # choose example sids: 3 mis + 3 honest from each group (12 total)
    N_PER = 3
    picks: List[str] = []
    for g in groups:
        for want_mis in (True, False):
            cnt = 0
            for sid, it in man.items():
                if cnt >= N_PER:
                    break
                if it["group"] == g and it["is_misleading"] == want_mis and sid not in picks:
                    picks.append(sid); cnt += 1

    ex_html = ""
    for sid in picks:
        it = man.get(sid)
        if not it:
            continue
        try:
            u = uri_from_path(it["image"])
        except Exception:
            continue
        gt = ("誤導 " + ",".join(it["gt_types"])) if it["is_misleading"] else "誠實 honest"
        vlines = ""
        for j in judges:
            p = preds_by_judge.get(j, {}).get(sid)
            if not p:
                continue
            pm = p.get("pred_misleading")
            ok = (pm == it["is_misleading"]) if pm is not None else None
            mark = "✓" if ok else ("✗" if ok is not None else "?")
            verdict = "誤導" if pm else ("誠實" if pm is not None else "—")
            sc = p.get("mis_score")
            vlines += (f"<div class='vl {'ok' if ok else 'no'}'>{JUDGE_LABEL[j].split(' ')[0]}: "
                       f"<b>{verdict}</b> (s={f(sc,2)}) {mark}</div>")
        ex_html += (f"<div class='ex'><img src='{u}'/>"
                    f"<div class='exl'><div class='gt'>{it['source']} · GT: {gt}</div>{vlines}</div></div>")

    # headline numbers for moat box
    def cell(j, g, k):
        return table.get(j, {}).get(g, {}).get(k)
    blue_syn = cell("blue", "synthetic_ours", "auc")
    claude_syn = cell("claude", "synthetic_ours", "auc")
    blue_real = cell("blue", "real", "balacc")
    claude_real = cell("claude", "real", "balacc")

    css = """
 body{font-family:-apple-system,"Noto Sans TC","Microsoft JhengHei",sans-serif;margin:0;
   padding:26px;background:#f6f7f9;color:#1a1a1a;line-height:1.6;font-size:15px}
 h1{font-size:22px;margin:0 0 4px} .top{color:#555;max-width:1080px;margin:0 0 6px}
 .meta{color:#888;font-size:12.5px;font-family:ui-monospace,monospace;margin-bottom:18px}
 .card{background:#fff;border:1px solid #e3e6ea;border-radius:12px;padding:18px 20px;margin:16px 0;
   box-shadow:0 1px 3px rgba(0,0,0,.05)} h2{font-size:18px;margin:2px 0 10px}
 table{border-collapse:collapse;width:100%;font-size:14px} td,th{border:1px solid #ccc;padding:9px 12px;text-align:center}
 th{background:#eef} td:first-child{text-align:left;font-weight:600} .sub{font-weight:400;color:#888;font-size:11px}
 tr.blue{background:#eef6fb} tr.blue td:first-child{color:#2e86c1}
 .caveat{background:#fdecea;border:1px solid #f5b7b1;border-radius:9px;padding:12px 15px;margin:12px 0;font-size:13.5px}
 .moat{background:#fff8e6;border:1px solid #f0d98b;border-radius:9px;padding:15px 17px;margin:14px 0;font-size:14.5px}
 .moat ul{margin:8px 0 0 20px} .moat li{margin:4px 0}
 .exgrid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px;margin-top:8px}
 .ex{display:grid;grid-template-columns:200px 1fr;gap:12px;border:1px solid #e6e9ee;border-radius:8px;padding:10px}
 .ex img{width:200px;border:1px solid #eee;border-radius:5px}
 .exl .gt{font-weight:700;font-size:13px;margin-bottom:6px} .vl{font-size:13px;margin:3px 0}
 .vl.ok{color:#1e8449} .vl.no{color:#c0392b} .note{font-size:12.5px;color:#777;margin-top:10px}
 .en{color:#888;font-size:13px}
 .intro{background:#f0f4f8;border:1px solid #d6e0ea;border-radius:10px;padding:14px 18px;margin:14px 0;font-size:14px;line-height:1.7}
 .howto{background:#eef6fb;border-left:4px solid #6aa9d8;border-radius:0 7px 7px 0;padding:11px 15px;margin:10px 0;font-size:13.5px;line-height:1.7;color:#2c3e50}
 .howto b{color:#1a5b88} .intro b{color:#2c3e50}
"""
    html = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>外部比較基準 (item 3) — 大模型 vs 我們的藍方</title><style>{css}</style></head><body>
 <h1>外部比較基準：大模型 (Claude / llava) vs 我們的輕量藍方 critic</h1>
 <p class="top"><b>定位不是「比準」（可能會輸），是「劃清戰場」</b>：大模型偵測或許更準，但<b>當不了可微分、便宜、迴圈內的 critic</b>。
   兩面誠實報：合成攻擊圖（in-dist）藍方可能贏；真實圖大模型可能贏。
   <span class="en">(Not a who's-more-accurate contest — it draws the battle line: a frozen API MLLM can judge a chart but can't be a cheap, differentiable, in-the-loop critic.)</span></p>
 <div class="meta">2026-06-16 · branch feature/stage1-blue-complex · 純評估 · critic={res['critic']} · GPT-4o 略過(.env 的 OPENAI_API_KEY 實為 anthropic key)、Gemini 無 key</div>

 <div class="intro">
   <b>這項在比什麼？</b> 教授要求「論文要有跟外面大模型的比較基準」。所以我們拿三個「判定者」對同一批圖判斷「這張圖有沒有誤導」：
   <b>我們自己的藍方 critic</b>、<b>Claude（大型 API 模型）</b>、<b>llava:13b（本地小模型）</b>，看誰判得準。<br>
   <b>但重點不是「比誰準」（我們在某些情況會輸），而是「劃清戰場」</b>：就算大模型判得準，它也<b>當不了訓練迴圈裡的 critic</b>
   （理由見下方黃框）。所以這項的價值是「<b>證明我們這顆輕量、可微分、本地的 critic 不可被大模型取代</b>」，而不是單張準確度。
 </div>

 <div class="card">
   <h2>判定者 × 測試組（BalAcc / AUC / FPR / recall）</h2>
   <div class="howto"><b>怎麼看這張表：</b>每一格有四個數字 <b>BalAcc / AUC / FPR / recall</b>。
     <b>BalAcc、AUC 越高越好</b>（1＝完美、<b>0.5＝亂猜</b>）；<b>FPR 越低越好</b>（把誠實圖誤判成誤導的比例）；recall＝抓到誤導圖的比例。
     兩欄是兩種測試圖：<b>左＝我們的合成攻擊圖</b>（受控、可信）、<b>右＝真實圖</b>（有「來源混淆」問題，見表格下方紅字）。
     藍色那列是我們的藍方。</div>
   <table>{head}{rows}</table>
   <div class="caveat">
     <b>讀表須知（誠實）</b>：<b>合成攻擊圖</b>是<b>受控對照</b>——同一張複雜圖的誠實版 vs 攻擊版，唯一變因＝誤導手法，
     數字可直接解讀為「誤導判別力」。<b>真實圖這一組是「來源混淆」</b>：誤導圖來自 MisleadingChartQA、誠實圖來自 HTP，
     兩者在渲染風格/來源上本就不同，所以<b>任何</b>判定者在這組的高分都可能來自「分辨來源風格」而非「偵測誤導」——
     藍方在此組的近乎完美<b>不能</b>解讀為「能偵測真實圖的誤導」。真正乾淨的比較看<b>合成那一欄</b>。
   </div>
   <div class="moat">
     <b>為什麼大模型當不了 critic（護城河）</b>：就算大模型在某些圖上更準，把它放進<b>對抗自進化迴圈</b>當 critic 仍不可行——
     <ul>
       <li><b>黑盒、不可微分</b>：critic 要提供梯度/可重複的連續分數來訓練生成方與紅方；API 只回文字判斷，無法反傳。</li>
       <li><b>每張都要錢</b>：Phase 1/2 每個 epoch 評上萬張圖；API 成本與速率限制使「迴圈內評分」不可行。我們的藍方一次前向、可批次、本地、零邊際成本。</li>
       <li><b>迴圈太慢</b>：API 往返延遲讓 best-of-N × 多 epoch 訓練變天。本地 9-head critic 毫秒級。</li>
       <li><b>不可控/會漂移</b>：模型版本更新即改變 critic 行為，破壞訓練可重現性。</li>
     </ul>
     → 我們<b>輕量、可微分、本地</b>的 critic 的不可替代性正在於「角色」，而非單張準確度。
   </div>
 </div>

 <div class="card">
   <h2>同圖、各判定者的判斷（誠實對照）</h2>
   <div class="howto"><b>怎麼看：</b>每一張圖旁邊列出<b>三個判定者各自的判斷</b>。
     最上面是這張圖的<b>正確答案 (GT)</b>，下面三行是「我們/Claude/llava」各判「誤導 或 誠實」+ 一個分數，
     後面 <b>✓＝判對、✗＝判錯</b>（對照正確答案）。可以直接看出哪張圖誰判對誰判錯。</div>
   <div class="exgrid">{ex_html}</div>
   <p class="note">s = 該判定者的「誤導程度」分數（藍方=pmis；大模型=依其 yes/no 與 confidence 對齊）。✓/✗ 對照 GT。</p>
 </div>

 <p class="note">腳本：experiments/thesis_demos/demo_external_baseline.py（build/judge/blue/report）+ build_item3_html.py。
   測試組各 70 張平衡：合成=複雜多序列對抗配對；真實=MisleadingChartQA(誤導)+HTP(誠實)。純評估、不訓練。</p>
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
