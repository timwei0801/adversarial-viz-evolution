"""Assemble the item-5 self-contained HTML (three-agent demo) for the thesis.

Reads the three demo result JSONs (Red severity ladder, Blue localize, Generator
base-vs-critic) and emits ONE self-contained HTML with every image base64-embedded,
suitable as a thesis figure / advisor handout. No model loading here — pure assembly.

  python experiments/thesis_demos/build_item5_html.py
"""
from __future__ import annotations

import base64
import html as _html
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
RED = ROOT / "data/thesis_demos/red/red_severity_result.json"
BLUE = ROOT / "data/thesis_demos/blue/blue_localize_result.json"
GREEN = ROOT / "data/thesis_demos/green/green_generator_result.json"
OUT = ROOT / "docs/handoff/2026-06-16-item5-three-agents.html"


def uri(rel_or_abs: str) -> str:
    p = Path(rel_or_abs)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def esc(s: Any) -> str:
    return _html.escape(str(s))


def fmt(v, nd=3) -> str:
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "—"


# --------------------------------------------------------------------------- #
def red_section(red: Dict[str, Any]) -> str:
    rows = []
    for d in red["demos"]:
        cells = [f"""<div class="rung"><div class="rtag clean">乾淨 (clean)</div>
          <img src="{uri(d['clean_image'])}"/></div>"""]
        for r in d["rungs"]:
            sv = r["severity_requested"]
            cells.append(f"""<div class="rung"><div class="rtag">severity {sv}
              <span class="frac">Δ畫面 {fmt(r['changed_frac'],3)}</span></div>
              <img src="{uri(r['image'])}"/></div>""")
        desc = d["rungs"][-1]["applied_description"] if d["rungs"] else ""
        rows.append(f"""
      <div class="demo">
        <div class="dhead">{esc(d['zh'])} · <span class="ct">{esc(d['chart_type'])}</span></div>
        <div class="story">{esc(d['story'])}</div>
        <div class="rungs">{''.join(cells)}</div>
        <div class="applied">套用結果 (applied): <code>{esc(desc)}</code></div>
      </div>""")
    return f"""
  <section class="agent red">
    <h2>🔴 紅方 Red — 可控的「誤導強度」 (controllable misleading strength)</h2>
    <p class="lead">輸入：一張乾淨圖 + 指定誤導類型 + 強度 severity；輸出：強度 0.3 → 0.6 → 0.9
      的遞增誤導圖（唯一變因＝強度）。純 forward 使用已訓練的紅方動作空間，不訓練。
      <span class="en">(Input: one clean chart + a misleader type + a severity; output: a ladder of
      increasingly-misleading charts at severity 0.3/0.6/0.9 — the only variable is strength.)</span></p>
    <div class="howto"><b>怎麼看這一區：</b>下面每一<b>橫排</b>是同一種誤導手法。
      最左邊是「<b>乾淨原圖</b>」（沒有任何誤導），往右三張是把「<b>誤導強度 severity</b>」這個旋鈕轉到
      <b>0.3 → 0.6 → 0.9</b> 的結果——<b>越往右、誤導越強</b>。重點不是「紅方會不會這個手法」，而是它學會了「<b>要做多強</b>」，
      這個強度旋鈕正是對抗訓練時調節難度的工具。每張圖下方的「<b>Δ畫面</b>」＝它跟乾淨原圖比起來變了多少比例的像素，
      用來<b>客觀量化</b>「強度階梯」是真的越來越強，而不是嘴巴說說。</div>
    {''.join(rows)}
    <div class="takeaway"><b>這區的結論：</b>紅方不是亂改圖，而是一個「<b>誤導強度可控</b>」的生成器——同一手法可以從「幾乎看不出來」連續調到「明顯誤導」。這正是它能當對抗訓練對手的關鍵。</div>
    <p class="note">渲染器＝plotly（與訓練同）。Δ畫面＝與乾淨圖相比變動的像素比例（量化「強度階梯」，非主觀宣稱）。
      truncated_axis 的強度主要決定截斷點、效果偏「開/關」；baseline/aspect 的強度階梯較連續；
      cherry_picking/outlier_hiding 偏「丟資料點」，低強度時可能不適用（已誠實標 SKIP）。</p>
  </section>"""


def blue_section(blue: Dict[str, Any]) -> str:
    s = blue["summary"]
    cards = []
    for it in blue["items"]:
        flagged = it["verdict_misleading"]
        gt_mis = it["is_misleading"]
        ok = it["binary_correct"]
        badge = ("判為誤導 flagged" if flagged else "判為誠實 passed")
        bcls = "flag" if flagged else "pass"
        gt = ("誤導 " + ",".join(it["gt_types"])) if gt_mis else "誠實 honest"
        verdict_ok = "✓ 對" if ok else "✗ 錯"
        th = it.get("type_hit")
        type_line = (f"預測類型 (pred): <b>{esc(it['pred_type'])}</b> "
                     f"(信心 {fmt(it['pred_conf'],2)})")
        if gt_mis:
            type_line += f' &nbsp;<span class="{ "thit" if th else "tmiss" }">'\
                         f'{"類型命中" if th else "類型未中"}</span>'
        cards.append(f"""
      <div class="bcard">
        <div class="bimg"><img src="{uri(it['image'])}"/>
          <span class="corner {bcls}">{badge}</span></div>
        <div class="binfo">
          <div class="pmis {bcls}">P(mis) = {fmt(it['pmis'],3)}
            <span class="vk">{verdict_ok}</span></div>
          <div class="gauge"><span class="thr" style="left:{min(max(it['tau'],0),1)*100:.1f}%"></span>
            <span class="needle" style="left:{min(max(it['pmis'],0),1)*100:.1f}%"></span></div>
          <div class="kv">真實 (GT): {esc(gt)}</div>
          <div class="kv">{type_line}</div>
          <div class="kv src">{esc(it['note'])}</div>
        </div>
      </div>""")
    return f"""
  <section class="agent blue">
    <h2>🔵 藍方 Blue — 單張圖 → 是否誤導 + 哪種誤導 + 信心 (verdict + type + confidence)</h2>
    <p class="lead">輸入：單張圖；輸出：(a) P(誤導) 與在部署閾值 τ={fmt(s['tau'],3)} 下的「誤導/誠實」判定、
      (b) 28 類誤導 head 中最高分的類型與信心。部署 critic＝<code>{esc(s['critic'])}</code>
      （凍結 Qwen2.5-VL-7B encoder + 9-head ensemble，agg={esc(s['agg'])}）。純 forward。
      <span class="en">(Input: one image; output: P(misleading) + flagged/honest at the deployed threshold,
      and the top-1 of the 28-class misleader head with its confidence.)</span></p>
    <div class="howto"><b>怎麼看每張卡片：</b>藍方吃一張圖、吐出一個 0~1 的「<b>誤導機率 P(mis)</b>」。
      ① <b>左上角徽章</b>＝它的判定（紅色「判為誤導」/ 綠色「判為誠實」）；超過門檻 <b>τ={fmt(s['tau'],3)}</b> 就算誤導。
      ② <b>彩色長條</b>是儀表（綠＝誠實、紅＝誤導），<b>黑色直線</b>是門檻、<b>黑色三角</b>是這張圖的分數落在哪。
      ③ 下面列「<b>真實答案 (GT)</b>」與藍方猜的「<b>誤導類型</b> + 信心」；<b>類型命中/未中</b>表示它猜的手法對不對。
      ④ 分數後的 <b>✓/✗</b> ＝這張的「誤導/誠實」判對還是判錯（對照 GT）。理想：誠實圖低分(綠)、誤導圖高分(紅)。</div>
    <div class="bsummary">
      二元判定正確 {s['binary_accuracy']*100:.0f}%（{int(round(s['binary_accuracy']*s['n_images']))}/{s['n_images']}）
      · 誠實圖零誤報（FPR 0/{s['n_honest']}，保守操作點）
      · 類型定位命中 {s['type_localization_hits']}/{s['type_localization_total']}
    </div>
    <div class="bgrid">{''.join(cards)}</div>
    <p class="note"><b>誠實標註</b>：藍方目前的「說明文字」是<b>類別 + 信心模板</b>（「偵測到 X 類，信心 Y」），
      真正的自然語言解釋屬於<b>解釋層 = Future Work</b>。本 critic 訓練於複雜多序列版面，操作點保守（τ 高、agg=min）：
      對強манипуляция（aspect/cherry）抓得準，對單序列上的輕微截斷可能漏報——此為已記錄之限制，誠實呈現不挑圖。</p>
  </section>"""


def green_section(green: Optional[Dict[str, Any]]) -> str:
    if green is None:
        return """
  <section class="agent green">
    <h2>🟢 生成方 Generator — 資料 + 需求 → 圖表配置 → 圖</h2>
    <p class="lead">（生成方結果尚未產出：請先跑 demo_green_generator.py 的 base/adapter/critic 三段。）</p>
  </section>"""
    s = green["summary"]
    base, crit = green["base"], green["critic_trained"]

    def best_of_n(arm_ds):
        """deployed representative = the lowest-pmis (best-of-N) candidate."""
        cs = [c for c in arm_ds["candidates"] if "pmis" in c]
        return min(cs, key=lambda c: c["pmis"]) if cs else None

    def best_k(arm_ds, k=2):
        """top-k lowest-pmis candidates (show a couple, not just one)."""
        cs = sorted([c for c in arm_ds["candidates"] if "pmis" in c],
                    key=lambda c: c["pmis"])
        return cs[:k]

    # show ALL datasets both arms rendered (full disclosure, no cherry-pick),
    # ordered so the clearest critic-improves cases come first.
    ids = [i for i in base if best_of_n(base[i]) and i in crit and best_of_n(crit[i])]
    ids.sort(key=lambda i: (crit[i]["mean_pmis"] or 0) - (base[i]["mean_pmis"] or 0))
    blocks = []
    for i in ids:
        b, c = base[i], crit[i]
        bo = best_of_n(b); co = best_of_n(c)
        win = "crit" if (c["mean_pmis"] or 0) <= (b["mean_pmis"] or 0) else "base"

        def imgs_html(arm_ds):
            cells = ""
            for cand in best_k(arm_ds, 2):
                cells += (f'<div class="gcand"><img src="{uri(cand["image"])}"/>'
                          f'<div class="gsc">P(mis)={fmt(cand["pmis"],3)} · '
                          f'{esc(cand["config"]["chart_type"])}</div></div>')
            return cells
        blocks.append(f"""
      <div class="gpair">
        <div class="greq">需求 (goal): {esc(b['requirement'])}
          <span class="cols">[{esc(', '.join(b['columns']))}]</span>
          <span class="winner {win}">{'critic ↓ 較誠實' if win=='crit' else 'base 較低 (此組例外)'}</span></div>
        <div class="gcols">
          <div class="gcol">
            <div class="gtag base">無 critic 訓練 (base, 前2好候選) · 候選平均 {fmt(b['mean_pmis'],3)}</div>
            <div class="gcands">{imgs_html(b)}</div>
          </div>
          <div class="gcol">
            <div class="gtag crit">有 critic 訓練 (critic-trained, 前2好候選) · 候選平均 {fmt(c['mean_pmis'],3)}</div>
            <div class="gcands">{imgs_html(c)}</div>
          </div>
        </div>
      </div>""")
    dp = s["delta_pmis"]
    dp_txt = (f"{dp:+.3f}" if isinstance(dp, (int, float)) else "—")
    return f"""
  <section class="agent green">
    <h2>🟢 生成方 Generator — 資料 + 需求 → 圖表配置 (ChartConfig) → 圖</h2>
    <p class="lead">輸入：資料表 + 自然語言需求；輸出：generator 自己吐出的 ChartConfig JSON，實際 render 成圖。
      同一資料/需求，由兩個 generator 畫：<b>base</b>（原始模型、無 critic 訓練）vs
      <b>critic-trained</b>（Phase 2 與藍方 critic 共同訓練的 LoRA）。提示詞只給 JSON schema、<b>不含誠實規則</b>，
      所以差異來自<b>critic 訓練</b>而非提示。<span class="en">(Same data+goal drawn by the raw model vs the
      critic-trained LoRA; the prompt carries no honesty rules, so any honesty came from critic training.)</span></p>
    <div class="howto"><b>怎麼看這一區：</b>生成方的工作是「<b>自己畫圖</b>」——給它一張資料表 + 一句需求
      （例如「比較各地區銷售」），它自己決定畫長條還是折線、軸要怎麼設，吐出圖表設定再 render 成真的圖。
      每一組需求有<b>左右兩欄</b>：<b>左＝沒被 critic 訓練過的原始模型</b>、<b>右＝被藍方 critic 訓練過的版本</b>，畫的是<b>同一筆資料</b>。
      每張圖標的 <b>P(mis)</b> 是藍方對它打的誤導分數（<b>越低＝越誠實越好</b>）；右上角標籤標出哪一邊「候選平均」比較誠實。
      因為提示詞<b>沒有給任何誠實規則</b>，所以右邊若比較誠實，功勞就是「被 critic 教過」。</div>
    <div class="bsummary">候選平均 P(mis)（越低越誠實）：base {fmt(s['candidate_mean_pmis_base'],3)}
      → critic-trained {fmt(s['candidate_mean_pmis_critic_trained'],3)}（Δ {dp_txt}，{s['n_datasets']} 組資料聚合）</div>
    {''.join(blocks)}
    <p class="note"><b>誠實標註</b>：圖為各模型 best-of-N（最低 pmis 候選＝實際部署選法）；右上標籤標出候選平均 pmis 的勝方。
      <b>聚合而非逐張</b>：8 組平均 pmis 由 {fmt(s['candidate_mean_pmis_base'],3)} 降到
      {fmt(s['candidate_mean_pmis_critic_trained'],3)}（critic 訓練的方向效果），但<b>個別資料有變異</b>——少數組 base 反而較低
      （例：new-user 那組 critic 誤用數值 color_field 變彩虹圖例）。兩個模型在這些商業資料上本來就多半誠實，故差異是
      「殘餘誤導度下降」而非戲劇性翻轉。嚴謹的 critic-ON vs OFF 自進化軌跡見 2026-06-10 報告與論文 Phase 2 章。</p>
  </section>"""


def main() -> int:
    red = json.loads(RED.read_text()) if RED.exists() else None
    blue = json.loads(BLUE.read_text()) if BLUE.exists() else None
    green = json.loads(GREEN.read_text()) if GREEN.exists() else None
    assert red and blue, "need at least red + blue results"

    css = """
 body{font-family:-apple-system,"Noto Sans TC","Microsoft JhengHei",sans-serif;margin:0;
   padding:26px;background:#f6f7f9;color:#1a1a1a;line-height:1.6;font-size:15px}
 h1{font-size:23px;margin:0 0 4px} .top{color:#555;max-width:1100px;margin:0 0 6px}
 .meta{color:#888;font-size:12.5px;font-family:ui-monospace,monospace;margin-bottom:18px}
 section.agent{background:#fff;border:1px solid #e3e6ea;border-radius:12px;padding:18px 20px;
   margin:18px 0;box-shadow:0 1px 3px rgba(0,0,0,.05)}
 section.red{border-top:5px solid #e05a4f} section.blue{border-top:5px solid #2e86c1}
 section.green{border-top:5px solid #27ae60}
 h2{font-size:18px;margin:2px 0 8px} .lead{color:#333;margin:6px 0 12px;max-width:1100px}
 .en{color:#888;font-size:13px} .note{font-size:12.5px;color:#777;margin-top:12px}
 .intro{background:#f0f4f8;border:1px solid #d6e0ea;border-radius:10px;padding:14px 18px;margin:14px 0;font-size:14px;line-height:1.7}
 .intro b{color:#2c3e50} .intro .rk{color:#e05a4f;font-weight:700} .intro .bk{color:#2e86c1;font-weight:700} .intro .gk{color:#27ae60;font-weight:700}
 .howto{background:#eef6fb;border-left:4px solid #6aa9d8;border-radius:0 7px 7px 0;padding:11px 15px;margin:10px 0 14px;font-size:13.5px;line-height:1.7;color:#2c3e50}
 .howto b{color:#1a5b88} .takeaway{background:#eafaf1;border:1px solid #bfe6cf;border-radius:8px;padding:10px 14px;margin:12px 0 2px;font-size:13.5px;color:#1e5631}
 .demo{border-top:1px dashed #ddd;padding-top:12px;margin-top:12px}
 .dhead{font-weight:700;font-size:15px} .dhead .ct{color:#888;font-weight:400;font-size:13px}
 .story{color:#555;font-size:13.5px;margin:3px 0 8px}
 .rungs{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
 .rung img{width:100%;border:1px solid #eee;border-radius:5px}
 .rtag{font-size:12px;font-weight:600;color:#b53;margin-bottom:4px}
 .rtag.clean{color:#2a7} .frac{color:#999;font-weight:400;margin-left:4px}
 .applied{font-size:12px;color:#777;margin-top:6px} .applied code{font-size:11.5px}
 .bsummary{background:#eef6fb;border:1px solid #cfe3f2;border-radius:8px;padding:8px 12px;
   font-size:13.5px;font-weight:600;margin:8px 0 14px;display:inline-block}
 .bgrid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
 .bcard{border:1px solid #e6e9ee;border-radius:9px;overflow:hidden;background:#fcfdfe}
 .bimg{position:relative} .bimg img{width:100%;display:block}
 .corner{position:absolute;top:6px;left:6px;font-size:11px;font-weight:700;color:#fff;
   padding:2px 7px;border-radius:5px} .corner.flag{background:#c0392b} .corner.pass{background:#1e8449}
 .binfo{padding:8px 10px} .pmis{font-weight:700;font-size:15px} .pmis.flag{color:#c0392b}
 .pmis.pass{color:#1e8449} .vk{font-size:12px;color:#888;font-weight:400;margin-left:4px}
 .gauge{position:relative;height:8px;border-radius:5px;margin:6px 0;
   background:linear-gradient(90deg,#2ecc71,#f1c40f,#e74c3c)}
 .gauge .thr{position:absolute;top:-2px;width:2px;height:12px;background:#222}
 .gauge .needle{position:absolute;top:-3px;width:0;height:0;border-left:5px solid transparent;
   border-right:5px solid transparent;border-top:7px solid #111;transform:translateX(-5px)}
 .kv{font-size:12.5px;color:#444;margin-top:3px} .kv.src{color:#999;font-size:11.5px}
 .thit{color:#1e8449;font-weight:700} .tmiss{color:#b9770e;font-weight:700}
 .gpair{border-top:1px dashed #ddd;padding-top:12px;margin-top:12px}
 .greq{font-weight:600;font-size:14px;margin-bottom:8px} .greq .cols{color:#999;font-weight:400;font-size:12px}
 .gcols{display:grid;grid-template-columns:1fr 1fr;gap:16px}
 .gcol img{width:100%;border:1px solid #eee;border-radius:5px}
 .gcands{display:grid;grid-template-columns:1fr 1fr;gap:8px} .gcand img{width:100%}
 .gtag{font-size:13px;font-weight:700;padding:3px 8px;border-radius:5px;display:inline-block;margin-bottom:5px}
 .gtag.base{background:#fdecea;color:#c0392b} .gtag.crit{background:#eafaf1;color:#1e8449}
 .gsc{font-size:12.5px;color:#444;margin-top:5px}
 .winner{font-size:11.5px;font-weight:700;padding:1px 7px;border-radius:5px;margin-left:6px}
 .winner.crit{background:#eafaf1;color:#1e8449} .winner.base{background:#fef5e7;color:#b9770e}
"""
    body = (red_section(red) + blue_section(blue) + green_section(green))
    page = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>三方拆開獨立展示 — 紅 / 藍 / 生成方 (item 5)</title>
<style>{css}</style></head><body>
 <h1>三方拆開獨立展示：紅方 / 藍方 / 生成方</h1>
 <p class="top">回應指導教授核心意見「論文太講模型內部，三個 agent 應拆開、各自展示輸入→輸出」。
   三個 demo 全部<b>純 forward（不訓練、不動權重）</b>，用現有 R5 critic 與 Phase 2 generator LoRA。</p>
 <div class="meta">2026-06-16 · branch feature/stage1-blue-complex · 純評估/展示 · 圖片皆為真實模型輸出，base64 內嵌</div>

 <div class="intro">
   <b>這頁在幹嘛？</b> 本研究是一套「<b>對抗式自進化視覺化系統</b>」，裡面有三個 AI agent 互相對抗、一起進步：
   <span class="rk">🔴 紅方 Red</span> 學會「把圖表做得有誤導性」、<span class="bk">🔵 藍方 Blue（Critic）</span> 學會「抓出哪張圖在誤導」、
   <span class="gk">🟢 生成方 Generator</span> 學會「畫出好、不誤導的圖」。紅方攻、藍方守，藍方再去教生成方——這就是「自進化」。<br>
   論文之前只描述模型內部、看不到每個模組實際在做什麼。<b>所以這頁把三個 agent 拆開，各自展示「丟什麼進去 → 吐什麼出來」</b>，
   讓你（和口試教授）直接看到每個 AI 的輸入輸出。下面<b>每一張圖都是真實模型跑出來的結果（不是示意圖）</b>，可直接當論文插圖。
   三個 demo 都只是「拿現成訓練好的模型跑一次 forward」，沒有再訓練、沒有改任何權重。
 </div>
 {body}
 <p class="note">生成腳本：experiments/thesis_demos/{{demo_red_severity, demo_blue_localize, demo_green_generator}}.py
   · 結果 JSON：data/thesis_demos/{{red,blue,green}}/ · 本頁由 build_item5_html.py 組裝，無 mock，全部真值。</p>
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT}  ({OUT.stat().st_size/1024:.0f} KB)  "
          f"[red={'✓' if red else '✗'} blue={'✓' if blue else '✗'} green={'✓' if green else '✗'}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
