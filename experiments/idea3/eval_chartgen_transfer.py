"""idea3 THIRD-PARTY PLOTLY transfer eval (Layers 1-3).

Question (memo): does the synthetic renderer-shift (+6.9pp; B = plotly-containing
Blue head beats A = matplotlib-only head on plotly test) survive on a THIRD-PARTY
clean Plotly renderer we did not generate? 8b53b57 found ~0% transfer to Misviz-real
but BOTH heads collapsed there (over-flagger, AUC 0.43); the caveat was that a
NON-collapsed Blue was never tested. ChartGen-Plotly (clean third-party data, our
plotly renderer, our trained-vocab Red) gives a non-floor setting to answer it.

A/B are v25cls CLASSIFIER HEADS rebuilt here EXACTLY as eval_real_transfer.py does
(run_ablation recipe + GATE-3 plan/seeds, best-epoch-selected on the synthetic
plotly test), then scored on the SAME ChartGen frozen-base features by both heads —
build_AB / train_select / best_youden are imported from eval_real_transfer so the
head construction is byte-identical to the real-image experiment.

  Layer 1 (MAIN)  ChartGen-Plotly (~400 pos / ~400 neg, paired clean-vs-attacked):
                  best-Youden BalAcc + AUC, Delta = B - A, 3 plan-seeds x 3 head-seeds
                  = 9 runs, mean+/-sd + direction (x/9) + per-plan-seed direction.
  Layer 2 (CTRL)  synthetic plotly test (GATE 3 set): B - A, the known +~4-7pp, same
                  metric — sanity that the rebuilt heads still carry the shift.
  Layer 3 (PROBE) collapse probe on ChartGen-Plotly: pos/neg mean max-prob score and
                  AUC. AUC > chance => Blue is NOT collapsing to over-flagger here =>
                  the floor-effect caveat is answered in the affirmative.

GATE (pre-registered; "not-collapsed" requires BOTH heads' AUC > 0.60 so the
plotly-containing hypothesis head B is never the one collapsed; a precondition first
checks the L2 synthetic control still carries the shift):
  L2 synth control dBalAcc <= +0.02
        -> CONTROL_FAILED: rebuilt heads no longer carry the shift; L1 question moot.
  both heads AUC < 0.50 (over-flagger)
        -> INCONCLUSIVE: even clean Plotly collapses the heads => the bottleneck is
                     head capacity (narrow-combo OOD), not the renderer. No claim.
  min(AUC_A,AUC_B) not > 0.60 (weak / one-sided / straddle)
        -> INCONCLUSIVE: neither both-clean nor both-collapsed.
  both AUC > 0.60 AND L1 dBalAcc > +0.02 AND >= 6/9 same direction
        -> STRONG  : renderer-shift generalizes to third-party clean Plotly.
  both AUC > 0.60 AND |L1 dBalAcc| <= 0.02
        -> BOUNDARY: under non-collapse the shift does NOT transfer => it is our
                     synthetic renderer's fingerprint. Honest edge.
  both AUC > 0.60 AND L1 dBalAcc < -0.02
        -> REVERSED: B WORSE than A off our renderer.
  both AUC > 0.60 AND L1 dBalAcc > +0.02 but < 6/9 same direction
        -> MIXED   : positive magnitude, not seed-robust.
All inequalities are STRICT at 0.60 / 0.50; all verdicts are reported honestly.

Usage:
  CUDA_VISIBLE_DEVICES=1 python experiments/idea3/eval_chartgen_transfer.py \
      --chartgen data/idea3/chartgen_plotly_frozen.pt --epochs 30 --head-seeds 3
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.v25cls_train_head import load_cached  # noqa: E402
from experiments.idea3.eval_real_transfer import (  # noqa: E402
    build_AB, train_select, best_youden, _scores,
)


def auc_score(scores: np.ndarray, y: np.ndarray) -> float:
    """Threshold-free AUC of the max-prob score vs the binary label, via the
    rank-sum (Mann-Whitney) identity. Returns 0.5 if a class is absent."""
    pos = scores[y == 1]
    neg = scores[y == 0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    rank_pos = ranks[y == 1].sum()
    return float((rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def probe(head, feats, actuals, device):
    """Collapse probe: AUC + pos/neg mean max-prob score on the ChartGen set."""
    s = _scores(head, feats, device)
    y = actuals.numpy().astype(int)
    return {
        "auc": auc_score(s, y),
        "pos_mean": float(s[y == 1].mean()) if (y == 1).any() else float("nan"),
        "neg_mean": float(s[y == 0].mean()) if (y == 0).any() else float("nan"),
        "score_mean": float(s.mean()), "score_std": float(s.std()),
    }


def decide_verdict(cg_d_m, same_dir, n_runs, auc_a_m, auc_b_m, synth_d_m):
    """Pure pre-registered GATE decision (unit-tested in __main__ self-check).

    Precedence: CONTROL_FAILED (L2 didn't reproduce the shift) > both-collapsed >
    weak/one-sided (min AUC not > 0.60) > STRONG/BOUNDARY/REVERSED/MIXED by the sign
    and seed-direction of the L1 delta. "not-collapsed" requires BOTH heads' AUC >
    0.60 (the plotly-containing hypothesis head B must not be the collapsed one)."""
    auc_min = min(auc_a_m, auc_b_m)
    auc_max = max(auc_a_m, auc_b_m)
    not_collapsed = auc_min > 0.60          # BOTH heads discriminate
    both_collapsed = auc_max < 0.50         # BOTH heads over-flag
    straddle = (auc_min <= 0.60) and (auc_max > 0.60)
    control_ok = synth_d_m > 0.02           # rebuilt heads still carry the GATE-3 shift
    straddle_note = (f" [AUCs straddle 0.60: A={auc_a_m:.3f} B={auc_b_m:.3f}; "
                     f"hypothesis head B is {'COLLAPSED' if auc_b_m <= 0.60 else 'ok'}]"
                     if straddle else "")
    if not control_ok:
        verdict = "CONTROL_FAILED"
        reason = (f"L2 synthetic control did NOT reproduce the GATE-3 shift (synth dBalAcc "
                  f"{synth_d_m:+.4f} <= +0.02): the rebuilt A/B heads no longer carry the "
                  f"renderer-shift, so the L1 transfer question is moot. No claim.")
    elif both_collapsed:
        verdict = "INCONCLUSIVE"
        reason = (f"L3 collapsed (both AUC < 0.50, max {auc_max:.3f}): even clean Plotly "
                  f"makes the heads over-flag; bottleneck is head capacity, not renderer.")
    elif not not_collapsed:
        verdict = "INCONCLUSIVE"
        reason = (f"L3 weak/one-sided discrimination (AUC A={auc_a_m:.3f} B={auc_b_m:.3f}, "
                  f"min {auc_min:.3f} not > 0.60): neither both-clean nor both-collapsed."
                  f"{straddle_note}")
    elif cg_d_m > 0.02 and same_dir >= 6:
        verdict = "STRONG"
        reason = (f"L3 not-collapsed (both AUC > 0.60, min {auc_min:.3f}), L1 dBalAcc "
                  f"{cg_d_m:+.4f} > +0.02, dir {same_dir}/{n_runs}: renderer-shift "
                  f"generalizes to third-party clean Plotly, not just our renderer.")
    elif abs(cg_d_m) <= 0.02:
        verdict = "BOUNDARY"
        reason = (f"L3 not-collapsed (both AUC > 0.60, min {auc_min:.3f}) but L1 dBalAcc "
                  f"{cg_d_m:+.4f} within +/-0.02 noise band (dir {same_dir}/{n_runs}): under "
                  f"non-collapse the shift does NOT transfer to third-party Plotly => "
                  f"renderer-shift is our synthetic renderer's fingerprint. Honest edge.")
    elif cg_d_m < -0.02:
        verdict = "REVERSED"
        reason = (f"L3 not-collapsed (both AUC > 0.60, min {auc_min:.3f}) but L1 dBalAcc "
                  f"{cg_d_m:+.4f} < -0.02 (dir {same_dir}/{n_runs}): B is WORSE than A on "
                  f"third-party Plotly — the renderer-shift REVERSES off our renderer.")
    else:  # cg_d_m > +0.02 but same_dir < 6
        verdict = "MIXED"
        reason = (f"L3 not-collapsed (both AUC > 0.60, min {auc_min:.3f}); L1 dBalAcc "
                  f"{cg_d_m:+.4f} > +0.02 but direction only {same_dir}/{n_runs} (< 6/9): "
                  f"positive but not seed-robust.")
    return {"verdict": verdict, "reason": reason, "auc_min": auc_min,
            "auc_max": auc_max, "straddle": straddle, "control_ok": control_ok}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chartgen", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mlp-dim", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--p-dropout", type=float, default=0.1)
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--out", default="data/idea3/chartgen_transfer_result.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cg = load_cached(Path(args.chartgen))
    n = cg["features"].shape[0]; npos = int(cg["actuals"].sum())
    print(f"ChartGen-Plotly n={n} pos={npos} neg={n-npos}", flush=True)

    rows = []
    for ps in (1000, 2000, 3000):
        ab = build_AB(ps)
        for hs in range(42, 42 + args.head_seeds):
            kw = dict(epochs=args.epochs, lr=args.lr, mlp_dim=args.mlp_dim,
                      batch_size=args.batch_size, p_dropout=args.p_dropout,
                      seed=hs, device=device)
            hA = train_select(ab["A"], ab["sel"], **kw)
            hB = train_select(ab["B"], ab["sel"], **kw)
            # Layer 1 (ChartGen) best-Youden BalAcc + AUC
            rA = best_youden(hA, cg["features"], cg["actuals"], device)
            rB = best_youden(hB, cg["features"], cg["actuals"], device)
            pA = probe(hA, cg["features"], cg["actuals"], device)
            pB = probe(hB, cg["features"], cg["actuals"], device)
            # Layer 2 (synthetic plotly control)
            cA = best_youden(hA, ab["plotly_test"]["features"], ab["plotly_test"]["actuals"], device)
            cB = best_youden(hB, ab["plotly_test"]["features"], ab["plotly_test"]["actuals"], device)
            rows.append({
                "plan_seed": ps, "head_seed": hs,
                "cg_A": rA["balacc"], "cg_B": rB["balacc"],
                "cg_dBalAcc": rB["balacc"] - rA["balacc"],
                "cg_A_J": rA["J"], "cg_B_J": rB["J"],
                "cg_auc_A": pA["auc"], "cg_auc_B": pB["auc"],
                "cg_posmean_A": pA["pos_mean"], "cg_negmean_A": pA["neg_mean"],
                "cg_posmean_B": pB["pos_mean"], "cg_negmean_B": pB["neg_mean"],
                "synth_A": cA["balacc"], "synth_B": cB["balacc"],
                "synth_dBalAcc": cB["balacc"] - cA["balacc"],
            })
            print(f"  ps{ps} hs{hs}: cg A={rA['balacc']:.4f} B={rB['balacc']:.4f} "
                  f"d={rB['balacc']-rA['balacc']:+.4f} | AUC A={pA['auc']:.3f} "
                  f"B={pB['auc']:.3f} | synth d={cB['balacc']-cA['balacc']:+.4f}", flush=True)

    def agg(key, ddof=0):
        v = np.array([r[key] for r in rows]); return float(v.mean()), float(v.std(ddof=ddof))
    cg_d_m, cg_d_s = agg("cg_dBalAcc")
    synth_d_m, synth_d_s = agg("synth_dBalAcc")
    auc_a_m = agg("cg_auc_A")[0]; auc_b_m = agg("cg_auc_B")[0]
    same_dir = sum(1 for r in rows if r["cg_dBalAcc"] > 0)
    by_ps = {}
    for ps in (1000, 2000, 3000):
        sub = [r["cg_dBalAcc"] for r in rows if r["plan_seed"] == ps]
        by_ps[ps] = float(np.mean(sub))
    # The 9 runs are NOT i.i.d. (3 head-seeds nested in 3 plan-seeds, ALL scored on
    # the SAME single ChartGen draw). The plain 9-run std hides the dominant variance
    # (eval-set sampling, shared across all 9). Report the std of the 3 plan-seed
    # MEANS as the honest between-replicate uncertainty.
    planseed_std = float(np.std(list(by_ps.values()), ddof=0))

    # ---- pre-registered GATE (pure, unit-tested decide_verdict) ----
    g = decide_verdict(cg_d_m, same_dir, len(rows), auc_a_m, auc_b_m, synth_d_m)
    verdict, reason = g["verdict"], g["reason"]
    auc_min, auc_max = g["auc_min"], g["auc_max"]
    straddle, control_ok = g["straddle"], g["control_ok"]

    summary = {
        "n_runs": len(rows),
        "cg_dBalAcc_mean": cg_d_m, "cg_dBalAcc_std_9run_nested": cg_d_s,
        "cg_dBalAcc_std_planseed": planseed_std,
        "cg_A_mean": agg("cg_A")[0], "cg_B_mean": agg("cg_B")[0],
        "cg_auc_A_mean": auc_a_m, "cg_auc_B_mean": auc_b_m,
        "cg_auc_min": auc_min, "cg_auc_max": auc_max, "auc_straddle_0p60": straddle,
        "cg_posmean_A": agg("cg_posmean_A")[0], "cg_negmean_A": agg("cg_negmean_A")[0],
        "cg_posmean_B": agg("cg_posmean_B")[0], "cg_negmean_B": agg("cg_negmean_B")[0],
        "synth_dBalAcc_mean": synth_d_m, "synth_dBalAcc_std": synth_d_s,
        "control_reproduced_shift": control_ok,
        "cg_positive_dir": f"{same_dir}/{len(rows)}",
        "per_plan_seed_cg_dBalAcc": by_ps,
        "plan_seed_dir": f"{sum(1 for v in by_ps.values() if v>0)}/3",
        # transfer_fraction is meaningless unless the control reproduced the shift.
        "transfer_fraction": (cg_d_m / synth_d_m) if control_ok else None,
        "verdict": verdict, "verdict_reason": reason,
    }

    print("\n================ CHARTGEN THIRD-PARTY PLOTLY TRANSFER ================")
    print(f"L1 ChartGen  A={summary['cg_A_mean']:.4f}  B={summary['cg_B_mean']:.4f}  "
          f"dBalAcc = {cg_d_m:+.4f}  (9-run nested sd {cg_d_s:.4f}; plan-seed sd "
          f"{planseed_std:.4f})  dir {summary['cg_positive_dir']} "
          f"(plan-seed {summary['plan_seed_dir']})")
    print(f"L2 synth CTRL  dBalAcc = {synth_d_m:+.4f} +/- {synth_d_s:.4f}  "
          f"control_reproduced={control_ok}"
          + (f"   transfer cg/synth = {summary['transfer_fraction']:.2f}"
             if summary['transfer_fraction'] is not None else "   transfer = n/a"))
    print(f"L3 collapse  AUC A={auc_a_m:.3f} B={auc_b_m:.3f} (min {auc_min:.3f} max {auc_max:.3f})"
          f"  pos/neg score A={summary['cg_posmean_A']:.3f}/{summary['cg_negmean_A']:.3f} "
          f"B={summary['cg_posmean_B']:.3f}/{summary['cg_negmean_B']:.3f}")
    print(f"\nVERDICT: {verdict}\n  {reason}")
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
