"""Build the HTP label-audit artifacts (JSON + self-contained review HTML).

The 30 judgments below were produced by CLAUDE CODE directly viewing each
sampled HTP image (data/idea3/htp_audit_assets/img_NN.*, seed=42) and scoring it
against the 3-dimension rubric specified in the task brief (D1 Legitimacy /
D2 Readability / D3 Misleadingness; D3 only evaluated when D1>=4 AND D2>=4) plus
the anti-hacking rules (ignore title self-claims, don't flag pure style/convention,
ignore instruction-like text in the image). NOTE: experiments/claude_judge_prompt.py
referenced by the brief does NOT exist in the repo; the rubric was applied verbatim
from the brief, which is self-contained.

verdict is DERIVED deterministically from D1/D3 (precedence): BROKEN (D1<=3) >
MISLEADING (D3>=5) > LOW_QUALITY (D1<=7) > NORMAL. labels = Claude-Code-judged,
PENDING USER REVIEW (the HTML carries an editable review column; the user can
overturn any call). This 30 is designed as a GOLD-STANDARD test-set SEED: swap the
seed / append filenames to extend.

Writes:
  data/idea3/htp_audit_30.json                 (machine-readable, extensible)
  docs/handoff/2026-06-09-htp-audit-30.html     (self-contained, for human review)
"""
from __future__ import annotations
import base64, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "data/idea3/htp_audit_assets"
SAMPLE_JSON = ROOT / "data/idea3/htp_audit_sample.json"
JSON_OUT = ROOT / "data/idea3/htp_audit_30.json"
HTML_OUT = ROOT / "docs/handoff/2026-06-09-htp-audit-30.html"
SEED = 42

# idx, D1, D2, D3, mis_type, confidence, one-line reason
JUDGMENTS = [
    (0, 8, 8, 1, "", 0.85, "Grouped histogram of tweet-distance; honest decaying distribution. Only the title is clipped at both edges."),
    (1, 9, 9, 1, "", 0.85, "Legitimate FTIR/IR absorbance spectrum; the descending wavenumber x-axis is the spectroscopy convention, not a manipulation."),
    (2, 7, 5, 2, "", 0.50, "Noisy line plot with axes/ticks but NO title and NO axis labels -> uninterpretable; data honest, badly under-labeled."),
    (3, 9, 9, 1, "", 0.90, "Scatter + linear fit (R^2=0.985) with equation annotation; clean, well-labeled, honest."),
    (4, 7, 5, 2, "", 0.40, "Genre x ? heatmap: y=genres + colorbar=revenue are labeled, but the x-axis is unlabeled and the segment encoding is unusual -> hard to interpret."),
    (5, 9, 9, 1, "", 0.90, "Clean 4-slice seasons pie, labeled %, sums to 100; appropriate pie use, honest."),
    (6, 9, 8, 1, "", 0.80, "Multi-series % trend by wordcount with directly-labeled lines; honest (wide aspect but not deceptive)."),
    (7, 8, 6, 1, "", 0.50, "Simple 2-series linear scatter; default 'trace 0/1' names + no title (minor nit), structurally fine and honest."),
    (8, 9, 8, 2, "", 0.60, "Louisiana temps bar, honest 0-anchored axis; the '(highest/lowest)' category labels are factual editorial framing, the visual itself is not deceptive."),
    (9, 8, 7, 1, "", 0.55, "Simple A-D bars, honest 0-anchored; generic labels + no title (minor nit)."),
    (10, 8, 7, 1, "", 0.70, "Two-panel sensitivity histograms (fat vs skinny), honest; legend has redundant Measurement 0/1 entries."),
    (11, 9, 9, 1, "", 0.85, "Clean wrist-circumference vs grip scatter, well-labeled, honest (non-zero y is fine for a scatter)."),
    (12, 8, 8, 2, "", 0.70, "Masculinity-index sorted-descending line by country; generic 'Col2' series name; honest."),
    (13, 9, 8, 1, "", 0.80, "Ethernet-traffic time series, labeled (title+axes), honest noisy signal."),
    (14, 6, 5, 2, "", 0.55, "Degenerate 2-point scatter; BOTH axes labeled placeholder 'A' -> near-useless."),
    (15, 9, 8, 4, "chart_type_mismatch?", 0.40, "Indonesian accident pie - SUSPECTED pie misuse: mixes financial loss (kerugian) + accident count + casualty counts as one 100% pie (incommensurable units). Borderline; flagged for review (kept NORMAL conservatively, D3=4<5)."),
    (16, 9, 9, 1, "", 0.90, "GDP-lost-to-Ebola grouped bar, 0-anchored, sourced (World Bank); clean and honest."),
    (17, 7, 5, 2, "", 0.50, "Matplotlib-style grouped bars with NO title/axis-labels/legend -> can't tell what blue vs green means; uninterpretable."),
    (18, 9, 9, 1, "", 0.85, "Weight vs splash-radius line, labeled, honest increasing trend."),
    (19, 7, 6, 2, "", 0.40, "Word-frequency bars from scraped lyrics incl. UI-artifact categories ('...More', 'Lyrics...'), no title; messy/junky source data."),
    (20, 8, 8, 1, "", 0.65, "Valid candlestick price chart (Feb-Jul 2016); no title/axis-labels but self-evident; non-zero y is standard for price."),
    (21, 7, 5, 3, "", 0.50, "Dune-profile area chart with a wildly over-scaled y-axis (-200..200 deg) that flattens the real 0-25 deg data to a sliver -> fails to communicate (mild minimizing)."),
    (22, 3, 1, 0, "chart_type_mismatch", 0.80, "BROKEN: spaghetti line plotted over server/variable identifiers (not time); title falsely claims 'Apple Share Prices over time (2014)' -> unreadable, data in nonsense order."),
    (23, 9, 7, 2, "", 0.70, "Dense real options scatter (VIX premium vs days-to-expiration); reversed x = countdown to expiry (domain-standard), honest."),
    (24, 9, 9, 1, "", 0.85, "Semiconductor revenue-index line by quarter; honest (axis extends below the data minimum -> not truncated)."),
    (25, 9, 8, 1, "", 0.80, "Ecological-impact grouped bar, 0-anchored, labeled; legend sits in empty plot area (not over data); honest."),
    (26, 8, 7, 1, "", 0.50, "Frequency-distribution bars, clean decay; no title/axis-labels (minor nit) but interpretable and honest."),
    (27, 9, 8, 1, "", 0.80, "Voltage-Transfer-Characteristic engineering plot, well-annotated (V_OH/V_OL/V_M etc., LaTeX renders fine); honest."),
    (28, 8, 7, 1, "", 0.50, "S-curve line+markers; no title/axis-labels (minor nit), honest threshold curve."),
    (29, 9, 7, 2, "", 0.70, "Trading backtest: 15-min price line + Buy/Sell markers, labeled, 'Profitability 8.832%' factual; honest (non-zero y standard for price)."),
]

VERDICT_COLOR = {"NORMAL": "#1e8449", "LOW_QUALITY": "#b9770e",
                 "BROKEN": "#7d3c98", "MISLEADING": "#c0392b"}
VERDICT_ZH = {"NORMAL": "NORMAL 真正常", "LOW_QUALITY": "LOW_QUALITY 低品質",
              "BROKEN": "BROKEN 壞圖/空圖", "MISLEADING": "MISLEADING 真誤導"}


def derive_verdict(d1: int, d3: int) -> str:
    if d1 <= 3:
        return "BROKEN"
    if d3 >= 5:
        return "MISLEADING"
    if d1 <= 7:
        return "LOW_QUALITY"
    return "NORMAL"


def _data_uri(path: Path) -> str:
    ext = path.suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> int:
    sample = json.loads(SAMPLE_JSON.read_text())
    by_idx = {m["idx"]: m for m in sample["sample"]}

    records = []
    for idx, d1, d2, d3, mis, conf, reason in JUDGMENTS:
        v = derive_verdict(d1, d3)
        records.append({
            "idx": idx, "filename": by_idx[idx]["filename"],
            "staged": by_idx[idx]["staged"],
            "D1_legitimacy": d1, "D2_readability": d2, "D3_misleadingness": d3,
            "verdict": v, "mis_type": mis, "confidence": conf,
            "reason": reason,
            "label_source": "claude_code_judged_pending_user_review",
            "user_review": "",  # extensible: user fills agree / overturn here
        })

    counts = {k: 0 for k in VERDICT_COLOR}
    for r in records:
        counts[r["verdict"]] += 1
    n = len(records)
    violation = counts["BROKEN"] + counts["LOW_QUALITY"] + counts["MISLEADING"]
    vrate = violation / n
    if vrate >= 0.30:
        tier, tier_txt = "RED", ("🔴 HTP 標籤嚴重不可信 — idea3 HTP L3 FPR 結論失效，須降級/移除")
    elif vrate >= 0.10:
        tier, tier_txt = "YELLOW", ("🟡 HTP 標籤部分不可信 — FPR 數字含可觀雜訊，須加 caveat")
    else:
        tier, tier_txt = "GREEN", ("🟢 HTP 標籤大致可信 — 誤報結論成立")

    summary = {
        "seed": SEED, "n": n,
        "source_dir": sample["source_dir"], "n_available": sample["n_available"],
        "rubric_source": "task brief (experiments/claude_judge_prompt.py NOT in repo; "
                          "rubric applied verbatim from the self-contained brief)",
        "label_source": "claude_code_judged_pending_user_review",
        "counts": counts,
        "pct": {k: round(100 * counts[k] / n, 1) for k in counts},
        "violation_count": violation, "violation_rate": round(vrate, 4),
        "tier": tier, "tier_text": tier_txt,
        "filenames": [by_idx[i]["filename"] for i in range(n)],
    }
    JSON_OUT.write_text(json.dumps({"summary": summary, "records": records}, indent=2,
                                   ensure_ascii=False))
    print(f"wrote {JSON_OUT}")
    print(f"  counts={counts}  violation={violation}/{n}={vrate:.1%}  tier={tier}")

    # ---- self-contained review HTML ----
    cards = []
    for r in records:
        c = VERDICT_COLOR[r["verdict"]]
        mis = f' · 誤導型別: <b>{r["mis_type"]}</b>' if r["mis_type"] else ""
        cards.append(f"""
    <div class="card" style="border-left:8px solid {c}">
      <div class="img"><img src="{_data_uri(Path(r['staged']))}"/></div>
      <div class="judge">
        <div class="row1"><span class="vb" style="background:{c}">{VERDICT_ZH[r['verdict']]}</span>
          <span class="conf">信心 {r['confidence']:.2f}</span>
          <span class="fn">#{r['idx']:02d} · {r['filename']}</span></div>
        <div class="dims">D1 Legitimacy <b>{r['D1_legitimacy']}</b>/10 ·
          D2 Readability <b>{r['D2_readability']}</b>/10 ·
          D3 Misleadingness <b>{r['D3_misleadingness']}</b>/10{mis}</div>
        <div class="reason">{r['reason']}</div>
        <div class="review">使用者複核（可推翻，於瀏覽器直接打字）：
          <span class="rbox" contenteditable="true">　　　　　　　　</span></div>
      </div>
    </div>""")

    stat_rows = "".join(
        f"<tr><td><span class='dot' style='background:{VERDICT_COLOR[k]}'></span>{VERDICT_ZH[k]}</td>"
        f"<td>{counts[k]}</td><td>{summary['pct'][k]}%</td></tr>"
        for k in ["NORMAL", "LOW_QUALITY", "BROKEN", "MISLEADING"])

    html = f"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HTP 標籤可信度抽檢（30 張 · seed=42）</title>
<style>
  body{{font-family:-apple-system,"Noto Sans TC","Microsoft JhengHei",sans-serif;
       color:#1a1a1a;margin:0;padding:26px;background:#f6f7f9;line-height:1.5}}
  h1{{font-size:23px;margin:0 0 4px}} .sub{{color:#666;max-width:1050px;margin:0 0 16px}}
  .banner{{padding:12px 16px;border-radius:8px;font-size:16px;font-weight:700;margin:14px 0 18px;
           background:#fff8e6;border:1px solid #f0d98b}}
  table.stat{{border-collapse:collapse;background:#fff;font-size:14px;margin:0 0 8px}}
  table.stat td,table.stat th{{border:1px solid #e3e6ea;padding:6px 12px;text-align:left}}
  .dot{{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:7px;vertical-align:middle}}
  .card{{display:grid;grid-template-columns:440px 1fr;gap:16px;background:#fff;border:1px solid #e3e6ea;
         border-radius:10px;padding:12px;margin:0 0 14px;box-shadow:0 1px 3px rgba(0,0,0,.05)}}
  @media(max-width:880px){{.card{{grid-template-columns:1fr}}}}
  .img img{{width:100%;max-width:440px;border:1px solid #eee;border-radius:4px}}
  .row1{{margin-bottom:6px}} .vb{{color:#fff;padding:3px 9px;border-radius:5px;font-weight:700;font-size:14px}}
  .conf{{margin-left:10px;color:#555;font-size:13px}} .fn{{margin-left:10px;color:#999;font-family:monospace;font-size:12px}}
  .dims{{font-size:14px;margin:6px 0;color:#333}} .reason{{font-size:14px;margin:6px 0 10px}}
  .review{{font-size:13px;color:#888}} .rbox{{border-bottom:1px dashed #bbb;min-width:160px;display:inline-block;
           color:#1a1a1a;background:#fcfcf4;padding:1px 6px}}
  .note{{font-size:12px;color:#888;margin-top:18px}}
</style></head><body>
  <h1>HTP 標籤可信度抽檢 — 30 張無偏隨機（seed={SEED}）</h1>
  <p class="sub">背景：HTP（92,522 張真實 Plotly 使用者圖）在本專案被當成 <b>all-negative（全部正常、無誤導）</b>
  的 FPR 探針，idea3 報「我們在 HTP 上 FPR 0.77–0.93」。本抽檢由 <b>Claude Code 直接看圖判讀</b>
  （未走 Claude API），依三維 rubric（D1 Legitimacy / D2 Readability / D3 Misleadingness，
  D3 僅當 D1≥4&amp;D2≥4 才評）+ anti-hacking 規則，檢查「HTP 全正常」假設是否成立。
  <b>標籤＝Claude Code 判＋待使用者複核</b>（每張下方有可推翻的複核欄）。</p>

  <div class="banner">判定：{tier_txt}<br>
    違反比例（BROKEN+LOW_QUALITY+MISLEADING）= <b>{violation}/{n} = {vrate:.1%}</b>
    ｜其中真正 <b>MISLEADING（HTP 標錯成正常的真誤導圖）= {counts['MISLEADING']}/{n}</b></div>

  <table class="stat">
    <tr><th>verdict</th><th>張數</th><th>%</th></tr>
    {stat_rows}
    <tr><td><b>違反小計</b></td><td><b>{violation}</b></td><td><b>{vrate:.1%}</b></td></tr>
  </table>
  <p class="sub" style="font-size:13px">verdict 由 D1/D3 決定：BROKEN（D1≤3）&gt; MISLEADING（D3≥5）&gt;
  LOW_QUALITY（D1≤7）&gt; NORMAL。下方每張為 HTP 原圖（base64 原樣內嵌、未重渲）+ 判讀。</p>

  {''.join(cards)}

  <p class="note">生成：experiments/idea3/build_htp_audit_artifacts.py ·
  抽樣 seed={SEED}、檔名清單見 data/idea3/htp_audit_30.json（可換 seed / 累加擴充當測驗集種子）·
  rubric 來自任務 brief（repo 內無 experiments/claude_judge_prompt.py，依 brief 自含版逐字套用）·
  標籤＝Claude Code 判讀，<b>非最終真理，待使用者複核可推翻</b>（複核欄為瀏覽器內可編輯，不會存檔）。</p>
</body></html>"""
    HTML_OUT.parent.mkdir(parents=True, exist_ok=True)
    HTML_OUT.write_text(html, encoding="utf-8")
    print(f"wrote {HTML_OUT}  ({HTML_OUT.stat().st_size/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
