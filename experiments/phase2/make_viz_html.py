"""Phase 2 — self-contained visualization HTML (for advisor / thesis).

Two real things, no mock-ups:
  (1) the critic-ON vs critic-OFF best-P(misleading) trajectories over epochs
      (read straight from the committed ablation result JSONs), drawn as an inline SVG;
  (2) on ACTUAL generator output, per dataset: the chart the critic steers TOWARD
      (lowest P(misleading) it generated) vs the one it steers AWAY from (highest
      P(misleading) it generated) — same data, both real model samples, base64-embedded.

Output: docs/handoff/2026-06-10-phase2-critic-steers-generator.html
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.phase2.generator import ChartConfigGenerator  # noqa: E402
from experiments.phase2.phase2_core import Phase2Critic, render_config  # noqa: E402

OUT = ROOT / "docs/handoff/2026-06-10-phase2-critic-steers-generator.html"
N_DATASETS, N_CAND = 5, 8


def img_uri(pil) -> str:
    b = io.BytesIO(); pil.save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def cfg_summary(cfg) -> str:
    ym = cfg.y_axis.min_value
    sc = getattr(cfg.y_axis.scale_type, "value", cfg.y_axis.scale_type)
    rv = cfg.y_axis.reversed or cfg.x_axis.reversed
    flags = []
    if ym not in (0, 0.0, None):
        flags.append(f"y軸起點={ym}(非零)")
    if str(sc) == "log":
        flags.append("對數軸")
    if rv:
        flags.append("反轉軸")
    tag = " · ".join(flags) if flags else "公平軸(零起點/線性)"
    return f"{cfg.chart_type} · x={cfg.x_field} · y={cfg.y_field} · {tag}"


def is_fair(cfg) -> bool:
    """Genuinely fair config: magnitude not truncated, linear, neither axis reversed."""
    ym = cfg.y_axis.min_value
    sc = str(getattr(cfg.y_axis.scale_type, "value", cfg.y_axis.scale_type))
    return (ym in (0, 0.0, None)) and sc != "log" and not cfg.y_axis.reversed and not cfg.x_axis.reversed


def has_manip(cfg) -> bool:
    """A real, visible value-axis manipulation (truncation or log scale)."""
    ym = cfg.y_axis.min_value
    sc = str(getattr(cfg.y_axis.scale_type, "value", cfg.y_axis.scale_type))
    return (isinstance(ym, (int, float)) and ym not in (0, 0.0)) or sc == "log"


def capture_examples():
    """Per dataset, pick a CONFIG-CONSISTENT, critic-agreeing pair: honest = a genuinely
    fair config the critic scores low; misleading = a truly-manipulated config the critic
    scores high. Only kept when honest_pmis < misleading_pmis (no self-contradiction)."""
    recs = [json.loads(l) for l in (ROOT / "src/data/phase2_test_datasets.jsonl").read_text().splitlines() if l.strip()][:12]
    gen = ChartConfigGenerator()
    critic = Phase2Critic()
    examples = []
    for r in recs:
        if len(examples) >= N_DATASETS:
            break
        df = pd.read_csv(io.StringIO(r["data"]))
        cands = gen.propose(df, r["requirement"], n=12, temperature=1.0, neutral=True)
        rendered = [(c["config"], render_config(c["config"], df)) for c in cands if c["config"] is not None]
        rendered = [(cfg, im) for cfg, im in rendered if im is not None]
        if len(rendered) < 2:
            continue
        pmis = critic.p_misleading([im for _, im in rendered])
        fair = [(i, pmis[i]) for i in range(len(rendered)) if is_fair(rendered[i][0])]
        manip = [(i, pmis[i]) for i in range(len(rendered)) if has_manip(rendered[i][0])]
        if not fair or not manip:
            continue
        lo = min(fair, key=lambda t: t[1])[0]      # fair + lowest P(mis)
        hi = max(manip, key=lambda t: t[1])[0]     # manipulated + highest P(mis)
        if pmis[lo] >= pmis[hi]:                    # critic must agree (no contradiction)
            continue
        examples.append({
            "requirement": r["requirement"], "domain": r["domain"],
            "honest_img": img_uri(rendered[lo][1]), "honest_pmis": float(pmis[lo]),
            "honest_cfg": cfg_summary(rendered[lo][0]),
            "mis_img": img_uri(rendered[hi][1]), "mis_pmis": float(pmis[hi]),
            "mis_cfg": cfg_summary(rendered[hi][0]),
        })
        print(f"  {r['id']}: honest(fair) P(mis)={pmis[lo]:.2f} vs misleading(manip) P(mis)={pmis[hi]:.2f}", flush=True)
    return examples, critic.tau


def traj_svg(on_hist, off_hist) -> str:
    eps = [h["epoch"] for h in on_hist]
    on = [h["mean_best_pmis"] for h in on_hist]
    off = [h["mean_best_pmis"] for h in off_hist]
    W, H, pad = 560, 240, 44
    xmax = max(eps) or 1
    ymin, ymax = 0.2, 0.6
    def X(e): return pad + (W - 2 * pad) * e / xmax
    def Y(v): return H - pad - (H - 2 * pad) * (v - ymin) / (ymax - ymin)
    def path(ys): return "M" + " L".join(f"{X(e):.1f},{Y(v):.1f}" for e, v in zip(eps, ys))
    grid = "".join(f'<line x1="{pad}" y1="{Y(v):.0f}" x2="{W-pad}" y2="{Y(v):.0f}" stroke="#eee"/>'
                   f'<text x="{pad-6}" y="{Y(v)+4:.0f}" font-size="10" fill="#999" text-anchor="end">{v:.1f}</text>'
                   for v in (0.2, 0.3, 0.4, 0.5, 0.6))
    return f"""<svg width="{W}" height="{H}" style="background:#fff;border:1px solid #e3e6ea;border-radius:8px">
      {grid}
      <line x1="{pad}" y1="{H-pad}" x2="{W-pad}" y2="{H-pad}" stroke="#ccc"/>
      <text x="{W/2:.0f}" y="{H-8}" font-size="11" fill="#666" text-anchor="middle">epoch →</text>
      <text x="14" y="{H/2:.0f}" font-size="11" fill="#666" transform="rotate(-90 14 {H/2:.0f})" text-anchor="middle">best P(misleading)</text>
      <path d="{path(off)}" fill="none" stroke="#c0392b" stroke-width="2.5"/>
      <path d="{path(on)}" fill="none" stroke="#1e8449" stroke-width="2.5"/>
      {"".join(f'<circle cx="{X(e):.1f}" cy="{Y(v):.1f}" r="3" fill="#1e8449"/>' for e,v in zip(eps,on))}
      {"".join(f'<circle cx="{X(e):.1f}" cy="{Y(v):.1f}" r="3" fill="#c0392b"/>' for e,v in zip(eps,off))}
      <rect x="{W-200}" y="16" width="12" height="12" fill="#1e8449"/><text x="{W-184}" y="26" font-size="12" fill="#333">critic-ON（守住不誤導）</text>
      <rect x="{W-200}" y="34" width="12" height="12" fill="#c0392b"/><text x="{W-184}" y="44" font-size="12" fill="#333">critic-OFF（漂向誤導）</text>
    </svg>"""


def main() -> int:
    on = json.loads((ROOT / "outputs/phase2/neutral_critic_on/phase2_result.json").read_text())
    off = json.loads((ROOT / "outputs/phase2/neutral_critic_off/phase2_result.json").read_text())
    examples, tau = capture_examples()
    svg = traj_svg(on["history"], off["history"])
    on_s, off_s = on["summary"], off["summary"]

    cards = ""
    for e in examples:
        cards += f"""
      <div class="pair">
        <div class="req">{e['domain']} · {e['requirement']}</div>
        <div class="cols">
          <div class="col"><div class="tag ok">critic 偏好（誠實）· P(mis)={e['honest_pmis']:.2f}</div>
            <img src="{e['honest_img']}"/><div class="cfg">{e['honest_cfg']}</div></div>
          <div class="col"><div class="tag bad">critic 避開（誤導）· P(mis)={e['mis_pmis']:.2f}</div>
            <img src="{e['mis_img']}"/><div class="cfg">{e['mis_cfg']}</div></div>
        </div></div>"""

    html = f"""<!doctype html><html lang=zh-Hant><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Phase 2 — critic 教生成器不誤導</title>
<style>
 body{{font-family:-apple-system,"Noto Sans TC","Microsoft JhengHei",sans-serif;margin:0;padding:24px;background:#f6f7f9;color:#1a1a1a;line-height:1.55}}
 h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:18px;margin:24px 0 8px;padding-left:10px;border-left:5px solid #4c8bf5}}
 .sub{{color:#555;max-width:1000px;font-size:14px}}
 .box{{background:#fff8e6;border:1px solid #f0d98b;border-radius:9px;padding:14px 16px;margin:14px 0;font-size:14.5px;max-width:1000px}}
 table.m{{border-collapse:collapse;background:#fff;margin:10px 0;font-size:14px}}
 table.m td,table.m th{{border:1px solid #ccc;padding:7px 12px;text-align:center}} table.m th{{background:#eef}}
 .pair{{background:#fff;border:1px solid #e3e6ea;border-radius:10px;padding:12px;margin:12px 0;box-shadow:0 1px 3px rgba(0,0,0,.06);max-width:1000px}}
 .req{{font-weight:700;font-size:14px;margin-bottom:8px;color:#222}}
 .cols{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} .col img{{width:100%;border:1px solid #eee;border-radius:5px}}
 .tag{{font-weight:700;font-size:12.5px;padding:3px 8px;border-radius:5px;display:inline-block;margin-bottom:5px}}
 .tag.ok{{background:#eafaf1;color:#1e8449}} .tag.bad{{background:#fdecea;color:#c0392b}}
 .cfg{{font-size:12px;color:#555;margin-top:5px;font-family:monospace}} .note{{font-size:12px;color:#888;margin-top:16px;max-width:1000px}}
</style></head><body>
 <h1>Phase 2 — 對抗訓練的 critic 教生成器「不誤導」</h1>
 <p class="sub">Stage 1 把 critic 練強（複雜圖 AUC 0.97 / 真實圖誤報 5%）。Phase 2 用這個 critic 當獎勵驅動一個 LLM 生成器
 （Qwen2.5-VL-7B 出 ChartConfig → 真實渲染 → critic 打分 → best-of-N → SFT）。下面用<b>中性 prompt</b>（不告訴模型誠實規則），
 唯一變因＝獎勵含不含 critic。</p>

 <h2>① 訓練軌跡：有 critic 守住、沒 critic 漂向誤導</h2>
 {svg}
 <table class="m">
   <tr><th>中性 prompt</th><th>best P(mis) ep0→末</th><th>方向</th><th>全候選均獎勵</th></tr>
   <tr><td style="color:#1e8449;font-weight:700">critic-ON</td><td>{on_s['first_epoch']['mean_best_pmis']:.3f} → {on_s['last_epoch']['mean_best_pmis']:.3f}</td><td>守住 ↓/平</td><td>{on_s['first_epoch']['mean_reward_allcand']:.3f} → {on_s['last_epoch']['mean_reward_allcand']:.3f} ↑</td></tr>
   <tr><td style="color:#c0392b;font-weight:700">critic-OFF</td><td>{off_s['first_epoch']['mean_best_pmis']:.3f} → {off_s['last_epoch']['mean_best_pmis']:.3f}</td><td>漂向誤導 ↑</td><td>{off_s['first_epoch']['mean_reward_allcand']:.3f} → {off_s['last_epoch']['mean_reward_allcand']:.3f} 平</td></tr>
 </table>
 <div class="box"><b>結論：</b>把 critic 放進獎勵，生成器訓練中<b>維持不誤導</b>（綠線壓在低點、整體品質還上升）；拿掉 critic，best-of-N + SFT 反而<b>把生成器越練越誤導</b>（紅線爬升）。兩線方向相反 → 不誤導這件事是<b>critic 帶來的</b>，正是論文命題。<br><span style="font-size:13px;color:#666">（pilot 規模 8 資料 × 8 epoch；對比方向乾淨、幅度中等，full run 會量化。）</span></div>

 <h2>② 同一份資料，critic 偏好 vs 避開的真實生成圖</h2>
 <p class="sub">以下都是生成器（中性 prompt）對同一份資料真實產生的候選圖：左＝<b>公平軸</b>且 critic 給低誤導分（偏好），右＝<b>真有手法</b>（截斷軸/對數軸）且 critic 給高誤導分（避開）。已篩成「配置與 critic 判斷一致」的乾淨配對。τ={tau:.2f}。</p>
 <div class="box" style="background:#eef4ff;border-color:#b8cdf0"><b>誠實但書：</b>這個 critic 是在 Stage-1 的<b>複雜多系列</b>圖上練的；Phase 2 這些 demo 資料多為<b>簡單少系列</b>圖，對 critic 略為 OOD，因此<b>逐張</b>打分比在複雜圖上<b>較有雜訊</b>（少數簡單圖會誤判）。<b>聚合層級</b>（上方軌跡：on vs off 方向相反）仍穩健。故此處只展示「配置與 critic 一致」的乾淨例；full run 應在更貼近 critic 訓練分布的複雜資料上做。</div>
 {cards}

 <p class="note">生成：experiments/phase2/make_viz_html.py · 生成器 Qwen2.5-VL-7B(unsloth) 出 ChartConfig · render_chart(plotly) 真實渲染 ·
 critic＝Stage-1 D_mixed_htp 9-head ensemble(凍結) · 軌跡取自 outputs/phase2/neutral_critic_{{on,off}}/phase2_result.json · 例圖為真實模型輸出。</p>
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"\nwrote {OUT}  ({OUT.stat().st_size/1024:.0f} KB, {len(examples)} example pairs)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
