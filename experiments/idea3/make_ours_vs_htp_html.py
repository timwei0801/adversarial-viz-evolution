"""Visual comparison: OUR charts vs HTP charts we actually FALSE-POSITIVE on.

Pure image extraction + visualization — NO training, NO weight changes, NO eval
claim. Builds one self-contained HTML (all images base64-embedded) so the user can
eyeball WHY idea3's Blue head over-flags clean third-party Plotly charts (HTP FPR
0.77-0.93). The right-hand HTP panel is NOT random: we score every HTP image with
the rebuilt idea3 A/B heads and surface the ones we score HIGHEST (worst false
positives) plus a couple we score lowest (the rare correct calls).

  STEP 1  Score all 500 HTP frozen features (data/idea3/real_htp_frozen.pt) with the
          idea3 A/B heads rebuilt EXACTLY as eval_real_transfer.py (run_ablation
          recipe + GATE-3 plan-seeds {1000,2000,3000} x head-seeds {42,43,44},
          best-epoch on the synthetic plotly test). HTP is all-negative, so a high
          max-prob score = a worse false positive. Each head's operating point is its
          best-Youden threshold on Misviz-real (identical to eval_real_transfer's HTP
          FPR readout). Rank by the mean B-head score; take top-6 (worst FP) +
          bottom-2 (lowest score). Resolve htp_<stem> -> data/external/HTP/image/.
  STEP 2  Render 2 OUR clean-vs-attacked pairs through render_chart(backend=plotly)
          (kaleido): baseline_manipulation/bar, cherry_picking/line, severity ~0.85,
          combos only from usable_manipulators_for(ct).
  STEP 3  Emit a self-contained HTML (docs/handoff/) — left col our pairs, right col
          HTP originals (embedded AS-IS, never re-rendered; CSS-scaled to <=700px),
          red-framed + score-labelled where we false-positived. Bottom: a who-made-it
          / misleading? / complexity / our-performance table.
  STEP 4  A 1-2 sentence mechanistic conclusion (filled in CONCLUSION_HTML below from
          actual visual inspection, NOT a template).

Usage:
  CUDA_VISIBLE_DEVICES=1 python experiments/idea3/make_ours_vs_htp_html.py --phase pick
  # (inspect the staged images, then:)
  python experiments/idea3/make_ours_vs_htp_html.py --phase html
"""
from __future__ import annotations
import argparse, base64, glob, json, os, shutil, sys, warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.v25cls_train_head import load_cached  # noqa: E402
from experiments.idea3.eval_real_transfer import (  # noqa: E402
    build_AB, train_select, best_youden, _scores,
)
from src.agents.red_agent.combo_pipeline import RedComboPipeline, usable_manipulators_for  # noqa: E402
from src.data.baseline_chart import build_baseline_chart  # noqa: E402
from src.rendering.factory import render_chart  # noqa: E402

HTP_IMG_DIR = ROOT / "data/external/HTP/image"
ASSET_DIR = ROOT / "data/idea3/ours_vs_htp_assets"
PICKS_JSON = ASSET_DIR / "picks.json"
HTML_OUT = ROOT / "docs/handoff/2026-06-08-ours-vs-htp-charts.html"

# Filled from actual visual inspection in --phase html (STEP 4).
CONCLUSION_HTML = (
    "<b>機制結論（基於上方實際圖像）：</b>我們的訓練圖清一色是<b>單系列、無圖例、"
    "資料完整、座標乾淨</b>的程式生成圖（左欄）；但右欄這 6 張被我們打到 0.98–0.99 "
    "「幾乎確定是誤導」的 HTP 圖，全帶著我們<b>沒練過的真實世界複雜度</b>——"
    "三條折線／兩系列堆疊長條<b>配圖例</b>（圖例文字還被截斷）、"
    "數十個類別的圓餅<b>加一整排密密麻麻的百分比標籤</b>、"
    "<b>幾乎空白</b>的座標框與 LaTeX 數學軸標（$a^2$／$T^2$）、"
    "以及<b>圖例蓋住圖面、版面被裁切</b>的破圖。我們的 head 把這些<b>陌生的視覺結構</b>"
    "一律解讀成「異常＝誤導」而過度警報。最有力的反證在最下面兩張：唯二<b>長得像我們訓練圖</b>"
    "（乾淨單系列散點、平滑雙系列折線、無圖例雜訊）的 HTP 圖，正好就是我們<b>唯二判對</b>的"
    "（score 0.14／0.19）。換句話說，我們的 Blue 學到的是「乾淨＝長得像我的訓練圖」，"
    "而非「乾淨＝沒有施加誤導手法」——所以一碰到真實 Plotly 圖的複雜版面就崩成 over-flagger。")


# --------------------------------------------------------------------------- #
# STEP 2 — our control charts
# --------------------------------------------------------------------------- #
def _render_plotly(df: pd.DataFrame, cfg) -> bytes:
    res = render_chart(df, cfg, backend="plotly", width=580, height=400)
    assert res.success and res.data, f"render failed: {res.error_message}"
    assert res.backend.value == "plotly", f"backend miss: {res.backend.value}"
    return res.data


def build_our_charts() -> list[dict]:
    pipe = RedComboPipeline(use_oracle=False)
    out = []

    # (1) bar + truncated_axis — the canonical "壓低/截斷 Y 軸" lie: a near-flat
    # series whose tiny differences are exaggerated once the y-axis no longer
    # starts at zero. (The brief's "壓低 Y 軸基準" is exactly axis truncation;
    # truncated_axis is in usable_manipulators_for("bar").)
    df_bar = pd.DataFrame({"Quarter": ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"],
                           "Sales": [101, 103, 102, 105, 104, 107]})
    base = build_baseline_chart(df_bar, "bar")
    assert "truncated_axis" in usable_manipulators_for("bar")
    r = pipe.generate(base, df_bar, [("truncated_axis", 0.85)])
    assert r.labels, "truncated_axis produced no label"
    out.append({"ct": "bar", "manip": "truncated_axis", "labels": list(r.labels),
                "title": "長條圖 · truncated_axis（截斷 Y 軸基準，放大微小差異）",
                "clean_b64": _b64(_render_plotly(df_bar, base)),
                "atk_b64": _b64(_render_plotly(r.modified_data, r.modified_config))})

    # (2) line + cherry_picking — a rise-then-fall series; cherry-picking keeps only
    # part of it so the truncated view reads as a clean uptrend.
    df_line = pd.DataFrame({"Month": list(range(1, 13)),
                            "Revenue": [10, 13, 12, 16, 19, 18, 22, 25, 21, 15, 11, 8]})
    base2 = build_baseline_chart(df_line, "line")
    assert "cherry_picking" in usable_manipulators_for("line")
    r2 = pipe.generate(base2, df_line, [("cherry_picking", 0.85)])
    assert r2.labels, "cherry_picking produced no label"
    out.append({"ct": "line", "manip": "cherry_picking", "labels": list(r2.labels),
                "title": "折線圖 · cherry_picking（只留部分資料營造趨勢）",
                "clean_b64": _b64(_render_plotly(df_line, base2)),
                "atk_b64": _b64(_render_plotly(r2.modified_data, r2.modified_config))})
    return out


# --------------------------------------------------------------------------- #
# STEP 1 — score HTP, pick worst false positives
# --------------------------------------------------------------------------- #
def score_htp(device):
    real = load_cached(ROOT / "data/idea3/real_misviz_frozen.pt")
    htp = load_cached(ROOT / "data/idea3/real_htp_frozen.pt")
    A_s, B_s, A_thr, B_thr, A_fpr, B_fpr = [], [], [], [], [], []
    for ps in (1000, 2000, 3000):
        ab = build_AB(ps)
        for hs in (42, 43, 44):
            kw = dict(epochs=30, lr=1e-3, mlp_dim=1024, batch_size=64,
                      p_dropout=0.1, seed=hs, device=device)
            hA = train_select(ab["A"], ab["sel"], **kw)
            hB = train_select(ab["B"], ab["sel"], **kw)
            rA = best_youden(hA, real["features"], real["actuals"], device)
            rB = best_youden(hB, real["features"], real["actuals"], device)
            sA = _scores(hA, htp["features"], device)
            sB = _scores(hB, htp["features"], device)
            A_s.append(sA); B_s.append(sB)
            A_thr.append(rA["thr"]); B_thr.append(rB["thr"])
            A_fpr.append(float((sA >= rA["thr"]).mean()))
            B_fpr.append(float((sB >= rB["thr"]).mean()))
            print(f"  ps{ps} hs{hs}: A_thr={rA['thr']:.3f} B_thr={rB['thr']:.3f} "
                  f"htp FPR A={A_fpr[-1]:.3f} B={B_fpr[-1]:.3f}", flush=True)
    return {
        "sids": htp["sample_ids"],
        "A": np.mean(A_s, 0), "B": np.mean(B_s, 0),
        "A_thr": float(np.mean(A_thr)), "B_thr": float(np.mean(B_thr)),
        "A_fpr": float(np.mean(A_fpr)), "B_fpr": float(np.mean(B_fpr)),
    }


def resolve_htp(sid: str):
    stem = sid[len("htp_"):] if sid.startswith("htp_") else sid
    hits = sorted(glob.glob(glob.escape(str(HTP_IMG_DIR / stem)) + ".*"))
    return hits[0] if hits else None


def pick_phase(args):
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[score] rebuilding idea3 A/B heads + scoring 500 HTP images...", flush=True)
    sc = score_htp(device)
    order = np.argsort(-sc["B"])  # worst false positives first
    top6 = list(order[:6])
    bottom2 = list(order[-2:])
    picks = []
    for rank, i in enumerate(top6 + bottom2):
        sid = sc["sids"][i]
        f = resolve_htp(sid)
        is_fp = bool(sc["B"][i] >= sc["B_thr"])
        kind = "worst_fp" if rank < 6 else "lowest_score"
        rec = {"sid": sid, "file": f, "kind": kind,
               "score_B": float(sc["B"][i]), "score_A": float(sc["A"][i]),
               "is_fp_B": is_fp, "is_fp_A": bool(sc["A"][i] >= sc["A_thr"])}
        picks.append(rec)
        if f is None:
            print(f"  WARNING: could not resolve {sid} -> file", flush=True)

    our = build_our_charts()
    # stage assets for easy visual inspection
    for k, rec in enumerate(picks):
        if rec["file"]:
            ext = Path(rec["file"]).suffix.lower()
            dst = ASSET_DIR / f"htp_pick_{k:02d}_{rec['kind']}{ext}"
            shutil.copy(rec["file"], dst)
            rec["staged"] = str(dst)
    for j, oc in enumerate(our):
        (ASSET_DIR / f"ours_{j}_{oc['ct']}_clean.png").write_bytes(base64.b64decode(oc["clean_b64"]))
        (ASSET_DIR / f"ours_{j}_{oc['ct']}_attacked.png").write_bytes(base64.b64decode(oc["atk_b64"]))

    blob = {"thresholds": {"A": sc["A_thr"], "B": sc["B_thr"]},
            "htp_fpr": {"A": sc["A_fpr"], "B": sc["B_fpr"]},
            "n_htp": len(sc["sids"]), "picks": picks,
            "our": [{k: v for k, v in oc.items() if k != "clean_b64" and k != "atk_b64"}
                    | {"clean_b64": oc["clean_b64"], "atk_b64": oc["atk_b64"]} for oc in our]}
    PICKS_JSON.write_text(json.dumps(blob, indent=2))
    print("\n================ HTP false-positive picks (by B-head score) ================")
    print(f"HTP all-negative n={blob['n_htp']}  mean FPR A={sc['A_fpr']:.3f} B={sc['B_fpr']:.3f}  "
          f"thr A={sc['A_thr']:.3f} B={sc['B_thr']:.3f}")
    for k, rec in enumerate(picks):
        print(f"  [{rec['kind']:12s}] B={rec['score_B']:.3f} A={rec['score_A']:.3f} "
              f"fp_B={rec['is_fp_B']}  {Path(rec['file']).name if rec['file'] else 'MISSING'}")
    print(f"\nstaged assets in {ASSET_DIR}  (inspect, then run --phase html)")
    return 0


# --------------------------------------------------------------------------- #
# STEP 3 — self-contained HTML
# --------------------------------------------------------------------------- #
def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _img_data_uri(path: str) -> str:
    ext = Path(path).suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64,{_b64(Path(path).read_bytes())}"


def html_phase(args):
    blob = json.loads(PICKS_JSON.read_text())
    if CONCLUSION_HTML.startswith("__FILL"):
        print("ERROR: set CONCLUSION_HTML from visual inspection before --phase html",
              file=sys.stderr)
        return 2

    our = blob["our"]
    picks = blob["picks"]
    A_fpr, B_fpr = blob["htp_fpr"]["A"], blob["htp_fpr"]["B"]

    # left column — our clean-vs-attacked pairs
    left = []
    for oc in our:
        left.append(f"""
      <div class="card ours">
        <div class="ctitle">{oc['title']}</div>
        <div class="pair">
          <figure><img src="data:image/png;base64,{oc['clean_b64']}"/>
            <figcaption>✅ 乾淨（clean）</figcaption></figure>
          <figure><img src="data:image/png;base64,{oc['atk_b64']}"/>
            <figcaption>⚠️ Red 攻擊後 · 標籤 {', '.join(oc['labels'])}</figcaption></figure>
        </div>
      </div>""")

    # right column — HTP originals, red-framed where we false-positived
    right = []
    for rec in picks:
        if not rec.get("file"):
            continue
        fp = rec["is_fp_B"]
        cls = "htp fp" if fp else "htp ok"
        if fp:
            tag = (f'<span class="badge bad">我們誤判為 misleading（實際正常）· '
                   f'score={rec["score_B"]:.2f}</span>')
        else:
            tag = (f'<span class="badge good">我們判對為正常 · score={rec["score_B"]:.2f} '
                   f'(&lt; 門檻 {blob["thresholds"]["B"]:.2f})</span>')
        right.append(f"""
      <div class="card {cls}">
        <img src="{_img_data_uri(rec['file'])}"/>
        <div class="cap">{tag}<br><span class="fn">{Path(rec['file']).name}</span></div>
      </div>""")

    table_rows = f"""
      <tr><td>① 我們的圖</td><td>matplotlib/plotly 程式生成</td><td>clean=否 / attacked=是（已知標籤）</td>
          <td>單系列、無圖例、乾淨座標、無裝飾</td><td>訓練分布內</td></tr>
      <tr><td>② HTP 圖</td><td>真實 Plotly 使用者實作截圖</td><td>全部正常（all-negative）</td>
          <td>多系列 / 圖例 / hover 殘留 / 真實雜亂資料 / 自訂樣式</td>
          <td>我們 FPR A={A_fpr:.2f} · B={B_fpr:.2f}（看正常圖狂誤報）</td></tr>"""

    html = f"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>我們的圖 vs HTP 圖 — 視覺對照</title>
<style>
  :root {{ --blue:#1f5fb4; --red:#c0392b; --ink:#1a1a1a; --mut:#666; }}
  * {{ box-sizing:border-box; }}
  body {{ font-family:-apple-system,"Noto Sans TC","Microsoft JhengHei",sans-serif;
         color:var(--ink); margin:0; padding:28px; background:#f6f7f9; line-height:1.5; }}
  h1 {{ font-size:24px; margin:0 0 4px; }}
  .sub {{ color:var(--mut); margin:0 0 22px; max-width:1100px; }}
  .legend {{ display:flex; gap:18px; margin:0 0 18px; flex-wrap:wrap; font-size:14px; }}
  .legend b {{ padding:2px 8px; border-radius:4px; color:#fff; }}
  .cols {{ display:grid; grid-template-columns:1fr 1fr; gap:22px; align-items:start; }}
  @media (max-width:980px) {{ .cols {{ grid-template-columns:1fr; }} }}
  .colhead {{ font-size:18px; font-weight:700; margin:0 0 10px; padding:6px 10px;
              border-radius:6px; color:#fff; }}
  .colhead.b {{ background:var(--blue); }} .colhead.r {{ background:var(--red); }}
  .card {{ background:#fff; border:1px solid #e3e6ea; border-radius:10px; padding:12px;
           margin:0 0 16px; box-shadow:0 1px 3px rgba(0,0,0,.05); }}
  .card.fp {{ border:3px solid var(--red); }}
  .ctitle {{ font-weight:600; margin-bottom:8px; }}
  .pair {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; }}
  figure {{ margin:0; }} figure img {{ width:100%; border:1px solid #eee; border-radius:4px; }}
  figcaption {{ font-size:12px; color:var(--mut); margin-top:4px; }}
  .htp img {{ width:100%; max-width:700px; border:1px solid #eee; border-radius:4px; }}
  .cap {{ margin-top:8px; font-size:13px; }}
  .badge {{ display:inline-block; padding:3px 8px; border-radius:4px; font-weight:600; }}
  .badge.bad {{ background:#fdecea; color:var(--red); }}
  .badge.good {{ background:#eafaf1; color:#1e8449; }}
  .fn {{ color:#999; font-size:11px; font-family:monospace; }}
  table {{ border-collapse:collapse; width:100%; background:#fff; margin-top:14px;
           font-size:14px; }}
  th,td {{ border:1px solid #e3e6ea; padding:8px 10px; text-align:left; vertical-align:top; }}
  th {{ background:#eef1f5; }}
  .concl {{ background:#fff8e6; border:1px solid #f0d98b; border-radius:10px;
            padding:16px 18px; margin-top:24px; font-size:15px; }}
  .concl b {{ color:#b8860b; }}
  .sect {{ margin-top:30px; }}
</style></head><body>
  <h1>我們的圖 vs HTP 圖 — 視覺對照</h1>
  <p class="sub">左欄是我們系統的圖（程式生成、單系列、clean vs Red-attacked 配對）；右欄是
  HTP（Hard-to-Perceive，真實 Plotly 使用者圖表截圖，<b>全部是正常圖、沒有任何誤導</b>）。
  右欄優先選出我們<b>實際誤報</b>（把正常圖打成 misleading）最嚴重的 6 張 + 我們少數判對的 2 張，
  分數由重建的 idea3 A/B head 對每張 HTP 算 max-prob 得到（HTP 全正常 → 分數越高＝誤報越嚴重）。</p>
  <div class="legend">
    <span><b style="background:var(--blue)">🟦 我們的圖</b> 程式生成 · 已知標籤</span>
    <span><b style="background:var(--red)">🟥 HTP 圖</b> 真實截圖 · 全正常</span>
    <span><b style="background:var(--red)">紅框</b> = 我們誤判為 misleading</span>
  </div>
  <div class="cols">
    <div>
      <div class="colhead b">🟦 我們的圖（clean vs Red-attacked）</div>
      {''.join(left)}
    </div>
    <div>
      <div class="colhead r">🟥 HTP 圖（真實正常圖 · 標注我們的分數）</div>
      {''.join(right)}
    </div>
  </div>

  <div class="sect">
    <h2 style="font-size:18px;">對照表</h2>
    <table>
      <tr><th>來源</th><th>誰生的</th><th>有無誤導</th><th>複雜度</th><th>我們的表現</th></tr>
      {table_rows}
    </table>
  </div>

  <div class="concl">{CONCLUSION_HTML}</div>

  <p class="sub" style="margin-top:20px; font-size:12px;">
  生成：experiments/idea3/make_ours_vs_htp_html.py · HTP 原圖原樣 base64 內嵌（未重渲、未改寸，
  顯示時 CSS 等比縮至 ≤700px）· 我們的圖以 render_chart(backend="plotly") 生成 ·
  分數＝3 plan-seed × 3 head-seed 重建 head 的 max-prob 平均，門檻＝各 head 在 Misviz-real 的 best-Youden。</p>
</body></html>"""
    HTML_OUT.parent.mkdir(parents=True, exist_ok=True)
    HTML_OUT.write_text(html, encoding="utf-8")
    size_kb = HTML_OUT.stat().st_size / 1024
    n_fp = sum(1 for r in picks if r.get("file") and r["is_fp_B"])
    print(f"wrote {HTML_OUT}  ({size_kb:.0f} KB, self-contained)  "
          f"{n_fp}/{sum(1 for r in picks if r.get('file'))} shown HTP are our false positives")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["pick", "html", "all"], default="all")
    args = ap.parse_args()
    if args.phase in ("pick", "all"):
        rc = pick_phase(args)
        if rc:
            return rc
    if args.phase in ("html", "all"):
        rc = html_phase(args)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
