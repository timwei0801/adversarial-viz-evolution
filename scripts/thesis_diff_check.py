#!/usr/bin/env python3
"""thesis_diff_check.py — 比對「最新實驗結果」vs「論文 .tex 寫死的數字/設定/機制」。

讀 scripts/thesis_metrics_manifest.yaml（要盯什麼的可編輯清單），
從實驗結果 JSON / 正典 config 抓實際值，grep 論文 .tex 找出論文位置，
把對不上的列成待改清單寫到 docs/handoff/thesis-update-todo-<日期>.md。

★ 只「產出清單」，絕不修改任何 .tex。

用法（用 server 的 conda python）：
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python scripts/thesis_diff_check.py
選項：
    --manifest PATH   自訂 manifest（預設 scripts/thesis_metrics_manifest.yaml）
    --config PATH     覆寫正典 config（預設取 manifest 的 canonical_config）
    --out PATH        自訂輸出（預設 docs/handoff/thesis-update-todo-<date>.md）
    --quiet           不印 summary 到 stdout
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent


# ----------------------------- helpers -----------------------------
def navigate(obj: Any, dotted: str) -> Tuple[bool, Any]:
    """以 '.' 分段導航進 dict（key 含連字號也 OK，只切 '.'）。回傳 (found, value)。"""
    cur = obj
    for seg in dotted.split("."):
        if isinstance(cur, dict) and seg in cur:
            cur = cur[seg]
        else:
            return False, None
    return True, cur


def load_json(path: Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def grep_thesis(chapters: List[Path], patterns: List[str]) -> List[str]:
    """在 .tex 內以純子字串搜尋 patterns，回傳 'relpath:line' 清單。"""
    hits: List[str] = []
    for f in chapters:
        try:
            lines = f.read_text(errors="replace").splitlines()
        except Exception:
            continue
        rel = f.relative_to(ROOT)
        for i, line in enumerate(lines, 1):
            if any(p in line for p in patterns):
                hits.append(f"{rel}:{i}")
    return hits


def fmt_locs(locs: List[str], cap: int = 4) -> str:
    if not locs:
        return "（.tex 內找不到此樣式）"
    if len(locs) <= cap:
        return "<br>".join(locs)
    return "<br>".join(locs[:cap]) + f"<br>…等 {len(locs)} 處"


# ----------------------------- checks -----------------------------
def check_number(entry: dict, chapters: List[Path]) -> dict:
    rid = entry["id"]
    src = ROOT / entry["source_file"]
    locs = grep_thesis(chapters, entry.get("thesis_grep", []))
    res = {"id": rid, "label": entry["label"], "thesis": entry["thesis_value"],
           "locs": locs, "note": entry.get("note", ""), "kind": "number"}
    if not src.exists():
        res.update(status="NO_SOURCE", actual=None,
                   detail=f"來源檔不存在：{entry['source_file']}")
        return res
    data = load_json(src)
    found, val = navigate(data, entry["source_path"]) if data is not None else (False, None)
    if not found or not isinstance(val, (int, float)):
        res.update(status="NO_SOURCE", actual=None,
                   detail=f"來源路徑取不到數值：{entry['source_path']}")
        return res
    rt = entry.get("round_to", 2)
    tol = entry.get("tol", 0.01)
    actual = round(float(val), rt)
    thesis = round(float(entry["thesis_value"]), rt)
    res["actual"] = actual
    res["status"] = "MATCH" if abs(actual - thesis) <= tol else "DRIFT"
    res["src_short"] = f"{entry['source_file']} :: {entry['source_path']}"
    return res


def check_setting(entry: dict, cfg: dict, cfg_path: str, chapters: List[Path]) -> dict:
    rid = entry["id"]
    locs = grep_thesis(chapters, entry.get("thesis_grep", []))
    res = {"id": rid, "label": entry["label"], "thesis": entry["thesis_value"],
           "locs": locs, "note": entry.get("note", ""), "kind": "setting"}
    found, val = navigate(cfg, entry["config_path"])
    if not found:
        res.update(status="NO_SOURCE", actual=None,
                   detail=f"config 取不到 key：{entry['config_path']}（in {cfg_path}）")
        return res
    res["actual"] = val
    res["src_short"] = f"{cfg_path} :: {entry['config_path']}"
    mode = entry.get("compare", "exact")
    exp = entry.get("expected")
    if mode == "num":
        try:
            ok = abs(float(val) - float(exp)) <= entry.get("tol", 0.001)
        except (TypeError, ValueError):
            ok = False
    elif mode == "substr":
        ok = str(exp) in str(val)
    else:  # exact
        ok = str(val) == str(exp)
    res["status"] = "MATCH" if ok else "DRIFT"
    return res


# ----------------------------- report -----------------------------
def build_report(results: List[dict], manual: List[dict], chapters: List[Path],
                 sources: dict, today: str) -> str:
    drift = [r for r in results if r["status"] == "DRIFT"]
    match = [r for r in results if r["status"] == "MATCH"]
    nosrc = [r for r in results if r["status"] == "NO_SOURCE"]

    L: List[str] = []
    L.append(f"# 論文待改清單 — {today}")
    L.append("")
    L.append("> 由 `scripts/thesis_diff_check.py` 自動產生，**未修改任何 .tex**。")
    L.append("> 請逐項確認後，再口頭請 Claude Code 改對應 .tex。")
    L.append("")
    L.append("## 來源")
    for k, v in sources.items():
        L.append(f"- {k}：`{v}`")
    L.append("")
    L.append(f"## ⚠️ 需處理（DRIFT，{len(drift)} 項）")
    if drift:
        L.append("")
        L.append("| 項目 | 論文位置 | 論文現值 | 實驗新值 | 來源 | 建議動作 |")
        L.append("|---|---|---|---|---|---|")
        for r in drift:
            act = r.get("actual")
            action = "確認正確值並更新論文" if r["kind"] == "number" else "確認論文敘述或更新為實際設定"
            note = f"（{r['note']}）" if r.get("note") else ""
            L.append(
                f"| {r['label']} | {fmt_locs(r['locs'])} | `{r['thesis']}` | "
                f"`{act}` | {r.get('src_short','')} | {action}{note} |"
            )
    else:
        L.append("\n（無）")
    L.append("")
    L.append(f"## ✅ 一致（{len(match)} 項，供參）")
    for r in match:
        L.append(f"- **{r['label']}**：論文 `{r['thesis']}` ≈ 實驗 `{r.get('actual')}`")
    L.append("")
    if nosrc:
        L.append(f"## ⛔ 找不到來源（{len(nosrc)} 項，需修 manifest 或補產出檔）")
        for r in nosrc:
            L.append(f"- **{r['label']}**：{r.get('detail','')}　論文位置：{fmt_locs(r['locs'])}")
        L.append("")
    if manual:
        L.append(f"## ℹ️ 待人工確認（{len(manual)} 項，無機器可讀來源）")
        for m in manual:
            locs = grep_thesis(chapters, m.get("thesis_grep", []))
            L.append(f"- **{m['label']}**：論文 `{m['thesis_value']}`　位置：{fmt_locs(locs)}")
            if m.get("note"):
                L.append(f"  - {m['note']}")
        L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "scripts/thesis_metrics_manifest.yaml"))
    ap.add_argument("--config", default=None, help="覆寫正典 config")
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    manifest = yaml.safe_load(Path(args.manifest).read_text())
    chapters = sorted(ROOT.glob(manifest.get("thesis_chapters_glob", "thesis-latex/chapters/*.tex")))
    if not chapters:
        print("WARN: 找不到任何論文 .tex，論文位置欄會是空的", file=sys.stderr)

    cfg_path = args.config or manifest["canonical_config"]
    cfg_file = ROOT / cfg_path
    cfg = yaml.safe_load(cfg_file.read_text()) if cfg_file.exists() else {}
    if not cfg:
        print(f"WARN: 正典 config 讀不到：{cfg_path}", file=sys.stderr)

    results: List[dict] = []
    for e in manifest.get("numbers", []):
        results.append(check_number(e, chapters))
    for e in manifest.get("settings", []):
        results.append(check_setting(e, cfg, cfg_path, chapters))
    manual = manifest.get("manual", [])

    today = datetime.date.today().isoformat()
    fusion = manifest_source(manifest)
    sources = {
        "正典 config": cfg_path,
        "model-only 來源": "experiments/results/external_eval_adversarial_vs_supervised.json",
        "fused/生成式 來源": fusion,
        "manifest": Path(args.manifest).relative_to(ROOT).as_posix()
        if Path(args.manifest).resolve().is_relative_to(ROOT) else args.manifest,
    }
    report = build_report(results, manual, chapters, sources, today)

    out = Path(args.out) if args.out else ROOT / f"docs/handoff/thesis-update-todo-{today}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)

    n_drift = sum(1 for r in results if r["status"] == "DRIFT")
    n_match = sum(1 for r in results if r["status"] == "MATCH")
    n_nosrc = sum(1 for r in results if r["status"] == "NO_SOURCE")
    if not args.quiet:
        print(f"[thesis_diff_check] DRIFT={n_drift}  MATCH={n_match}  NO_SOURCE={n_nosrc}  manual={len(manual)}")
        print(f"[thesis_diff_check] 待改清單 -> {out.relative_to(ROOT)}")
        for r in results:
            if r["status"] == "DRIFT":
                print(f"  ⚠️  {r['label']}: 論文 {r['thesis']!r} vs 實驗 {r.get('actual')!r}")
    return 0


def manifest_source(manifest: dict) -> str:
    for e in manifest.get("numbers", []):
        if e["id"] == "fused_balacc":
            return e["source_file"]
    return "(n/a)"


if __name__ == "__main__":
    raise SystemExit(main())
