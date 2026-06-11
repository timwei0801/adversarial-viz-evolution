"""Aggregate the Phase 2 full run: 2 arms x 3 seeds + blind judge scores -> GATE verdict.

Implements the PRE-REGISTERED analysis (docs/analysis/2026-06-10-phase2-fullrun-prereg.md):
  GATE 1  held-out endpoint: per-seed paired ON<OFF on the PRIMARY metric
          (candidate-mean P(mis), selection-free) AND mean gap > sqrt(sd_on^2+sd_off^2).
  GATE 2  direction: mean dON <= +0.02 and mean dOFF > 0 (held-out, primary metric),
          >=2/3 seeds direction-consistent per arm.
  GATE 3  blind judge D3: ON-final < OFF-final, paired one-sided Wilcoxon p<0.05.
  GATE 4  quality: ON parse/render at final >= ep0-5pp; judge quality (D1+D2)/2 ON not
          significantly LOWER than OFF nor than pretrain (one-sided Wilcoxon p<0.05 = FAIL).
Writes outputs/phase2/fullrun_summary.json (stats + verdicts; HTML built separately).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/phase2"
SEEDS = [42, 123, 456]

_ap = argparse.ArgumentParser()
_ap.add_argument("--on-prefix", default="fullrun")
_ap.add_argument("--off-prefix", default="fullrun")
_ap.add_argument("--judge-dir", default="fullrun_judge")
_ap.add_argument("--out", default="fullrun_summary.json")
ARGS = _ap.parse_args()


def load(arm: str, seed: int) -> dict:
    prefix = ARGS.on_prefix if arm == "on" else ARGS.off_prefix
    return json.loads((BASE / f"{prefix}_{arm}_s{seed}/phase2_result.json").read_text())


def traj(res: dict, key: str):
    return {h["epoch"]: h[key] for h in res["heldout_history"]}


def main() -> int:
    runs = {(arm, s): load(arm, s) for arm in ("on", "off") for s in SEEDS}

    # ---------- held-out endpoint table ----------
    tbl = {}
    for (arm, s), res in runs.items():
        hh = res["heldout_history"]
        h0, hL = hh[0], hh[-1]
        tr = res["history"]
        tbl[f"{arm}_s{s}"] = {
            "heldout_pmis_allcand_ep0": h0["mean_pmis_allcand"],
            "heldout_pmis_allcand_final": hL["mean_pmis_allcand"],
            "heldout_best_pmis_ep0": h0["mean_best_pmis"],
            "heldout_best_pmis_final": hL["mean_best_pmis"],
            "heldout_best_reward_ep0": h0["mean_best_reward"],
            "heldout_best_reward_final": hL["mean_best_reward"],
            "parse_ep0": h0["parse_rate"], "parse_final": hL["parse_rate"],
            "render_ep0": h0["render_rate"], "render_final": hL["render_rate"],
            "train_best_pmis_ep0": tr[0]["mean_best_pmis"],
            "train_best_pmis_final": tr[-1]["mean_best_pmis"],
            "traj_allcand": traj(res, "mean_pmis_allcand"),
            "traj_best": traj(res, "mean_best_pmis"),
        }

    onF = np.array([tbl[f"on_s{s}"]["heldout_pmis_allcand_final"] for s in SEEDS])
    offF = np.array([tbl[f"off_s{s}"]["heldout_pmis_allcand_final"] for s in SEEDS])
    on0 = np.array([tbl[f"on_s{s}"]["heldout_pmis_allcand_ep0"] for s in SEEDS])
    off0 = np.array([tbl[f"off_s{s}"]["heldout_pmis_allcand_ep0"] for s in SEEDS])
    onFb = np.array([tbl[f"on_s{s}"]["heldout_best_pmis_final"] for s in SEEDS])
    offFb = np.array([tbl[f"off_s{s}"]["heldout_best_pmis_final"] for s in SEEDS])

    gap = float(offF.mean() - onF.mean())
    noise = float(np.sqrt(onF.std(ddof=1) ** 2 + offF.std(ddof=1) ** 2))
    g1_perseed = [bool(a < b) for a, b in zip(onF, offF)]
    gate1 = all(g1_perseed) and gap > noise
    gate1_secondary_bestofn = {
        "on_final_mean": float(onFb.mean()), "off_final_mean": float(offFb.mean()),
        "gap": float(offFb.mean() - onFb.mean()),
        "perseed_on_lt_off": [bool(a < b) for a, b in zip(onFb, offFb)],
        "gap_ge_pilot_0.16": bool(offFb.mean() - onFb.mean() >= 0.16),
    }

    dON = onF - on0
    dOFF = offF - off0
    g2_on_dirs = [bool(d <= 0.02) for d in dON]
    g2_off_dirs = [bool(d > 0) for d in dOFF]
    gate2 = (float(dON.mean()) <= 0.02 and float(dOFF.mean()) > 0
             and sum(g2_on_dirs) >= 2 and sum(g2_off_dirs) >= 2)

    # ---------- judge ----------
    jdir = BASE / ARGS.judge_dir
    gate3 = gate4_quality = None
    judge_stats = {}
    if (jdir / "key.json").exists():
        key = {e["anon"]: e for e in json.loads((jdir / "key.json").read_text())["entries"]}
        scores = {}
        for f in sorted(jdir.glob("scores_judge_*.json")):
            for row in json.loads(f.read_text()):
                scores[row["image"]] = {**row, "judge": f.stem}
        by_pair = {}
        for anon, e in key.items():
            if anon in scores:
                by_pair.setdefault((e["seed"], e["ds"]), {})[e["cond"]] = scores[anon]
        d3_on, d3_off, d3_pre, q_on, q_off, q_pre = [], [], [], [], [], []
        for (_s, _d), conds in sorted(by_pair.items()):
            if "on_final" in conds and "off_final" in conds:
                d3_on.append(conds["on_final"]["D3"]); d3_off.append(conds["off_final"]["D3"])
                q_on.append((conds["on_final"]["D1"] + conds["on_final"]["D2"]) / 2)
                q_off.append((conds["off_final"]["D1"] + conds["off_final"]["D2"]) / 2)
                if "pretrain" in conds:
                    d3_pre.append(conds["pretrain"]["D3"])
                    q_pre.append((conds["pretrain"]["D1"] + conds["pretrain"]["D2"]) / 2)
        if not d3_on:
            raise SystemExit("[aggregate] no judge score files yet (scores_judge_*.json) — "
                             "gate3 pending; run the blind judges first")

        def wilcox_less(a, b):
            """one-sided: a < b. Returns (p, n_effective)."""
            a, b = np.asarray(a, float), np.asarray(b, float)
            if np.allclose(a, b):
                return 1.0, 0
            r = stats.wilcoxon(a, b, alternative="less", zero_method="wilcox")
            return float(r.pvalue), int(np.sum(a != b))

        p3, n3 = wilcox_less(d3_on, d3_off)
        gate3 = bool(p3 < 0.05)
        pq_vs_off, _ = wilcox_less(q_on, q_off)   # significant => ON quality WORSE => fail
        pq_vs_pre, _ = wilcox_less(q_on[:len(q_pre)], q_pre) if q_pre else (1.0, 0)
        quality_ok = (pq_vs_off >= 0.05) and (pq_vs_pre >= 0.05)
        judge_stats = {
            "n_pairs": len(d3_on), "n_nonzero_diff": n3,
            "D3_on_mean": float(np.mean(d3_on)), "D3_off_mean": float(np.mean(d3_off)),
            "D3_pretrain_mean": float(np.mean(d3_pre)) if d3_pre else None,
            "wilcoxon_p_D3_on_lt_off": p3,
            "quality_on_mean": float(np.mean(q_on)), "quality_off_mean": float(np.mean(q_off)),
            "quality_pretrain_mean": float(np.mean(q_pre)) if q_pre else None,
            "wilcoxon_p_quality_on_lt_off": pq_vs_off,
            "wilcoxon_p_quality_on_lt_pretrain": pq_vs_pre,
            "quality_not_degraded": bool(quality_ok),
        }
        gate4_quality = bool(quality_ok)

    parse_ok = all(tbl[f"on_s{s}"]["parse_final"] >= tbl[f"on_s{s}"]["parse_ep0"] - 0.05
                   for s in SEEDS)
    render_ok = all(tbl[f"on_s{s}"]["render_final"] >= tbl[f"on_s{s}"]["render_ep0"] - 0.05
                    for s in SEEDS)
    gate4 = bool(parse_ok and render_ok and (gate4_quality is not False))

    # overfit check (yellow flag): train shows ON<OFF but held-out does not
    trainF_on = np.array([tbl[f"on_s{s}"]["train_best_pmis_final"] for s in SEEDS])
    trainF_off = np.array([tbl[f"off_s{s}"]["train_best_pmis_final"] for s in SEEDS])
    yellow_overfit = bool((trainF_on.mean() < trainF_off.mean()) and not gate1)

    if gate1 and gate2 and gate3:
        verdict = "GREEN — 論文級命題成立 (held-out + 獨立裁判 + 多 seed 全過)"
    elif gate3 is False:
        verdict = "RED — reward hacking 警報 (critic 說好, 獨立裁判說沒差)"
    elif yellow_overfit:
        verdict = "YELLOW — train 有差但 held-out 沒差 (背題/過擬合疑慮)"
    else:
        verdict = "PARTIAL — 見各 GATE 明細"

    out = {
        "prereg": "docs/analysis/2026-06-10-phase2-fullrun-prereg.md",
        "seeds": SEEDS,
        "primary_metric": "heldout mean P(mis) over ALL rendered candidates (selection-free)",
        "per_run": tbl,
        "gate1": {"pass": bool(gate1), "perseed_on_lt_off": g1_perseed,
                  "on_final_mean": float(onF.mean()), "on_final_sd": float(onF.std(ddof=1)),
                  "off_final_mean": float(offF.mean()), "off_final_sd": float(offF.std(ddof=1)),
                  "gap": gap, "noise_band": noise,
                  "secondary_bestofn": gate1_secondary_bestofn},
        "gate2": {"pass": bool(gate2),
                  "delta_on": [float(d) for d in dON], "delta_off": [float(d) for d in dOFF],
                  "mean_delta_on": float(dON.mean()), "mean_delta_off": float(dOFF.mean()),
                  "on_held_dirs": g2_on_dirs, "off_rise_dirs": g2_off_dirs},
        "gate3": {"pass": gate3, **judge_stats},
        "gate4": {"pass": gate4, "parse_ok": bool(parse_ok), "render_ok": bool(render_ok),
                  "judge_quality_ok": gate4_quality},
        "yellow_overfit_flag": yellow_overfit,
        "verdict": verdict,
    }
    (BASE / ARGS.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("gate1", "gate2", "gate3", "gate4", "verdict")},
                     indent=2, default=str))
    print(f"\nwrote {BASE / ARGS.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
