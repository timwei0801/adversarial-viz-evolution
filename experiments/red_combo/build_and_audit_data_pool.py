"""Step A — build the Misviz data pool, audit diversity, prove render-compat.

GATE A:
  1. Pool indexed with >= several hundred diverse CSVs.
  2. Print diversity stats (value-range / chart-type / point-count distributions).
  3. Sampled DataFrames feed painlessly into BOTH the deterministic baseline
     builder AND the trainer's real ``_create_baseline_chart`` + render.

Run:
  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
      experiments/red_combo/build_and_audit_data_pool.py [--rebuild] [--n-render 60]

CPU-only (matplotlib Agg). No GPU, no training.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

# repo root on path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.baseline_chart import build_baseline_chart  # noqa: E402
from src.data.data_pool import MisvizDataPool  # noqa: E402
from src.rendering.factory import render_chart  # noqa: E402

RESULTS_DIR = ROOT / "experiments" / "results"


def _trainer_baseline(df):
    """Call the *real* trainer baseline builder. It uses no ``self`` state, so
    we can invoke it unbound with self=None — this proves pool DataFrames feed
    the genuine training callsite, not just our re-implementation."""
    from src.training.trainer import AdversarialTrainer

    return AdversarialTrainer._create_baseline_chart(None, df)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="force re-characterise the index")
    ap.add_argument("--per-type-cap", type=int, default=None, help="cap tables per chart type")
    ap.add_argument("--n-render", type=int, default=60, help="how many sampled tables to render-test")
    args = ap.parse_args()

    t0 = time.time()
    pool = MisvizDataPool(clean_only=True)
    print(f"== Building / loading index (rebuild={args.rebuild}) ==", flush=True)
    pool.build_index(force=args.rebuild, per_type_cap=args.per_type_cap)
    print(f"index ready: {len(pool)} tables in {time.time()-t0:.1f}s", flush=True)

    stats = pool.diversity_stats()
    print("\n== DIVERSITY STATS ==")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    # ---- render-compat validation on a diversity-balanced sample ----
    print(f"\n== RENDER-COMPAT ({args.n_render} balanced samples) ==", flush=True)
    pairs = pool.sample_tables(args.n_render, balanced=True, seed=42)
    det_ok = trn_ok = 0
    det_fail = []
    trn_fail = []
    chart_type_rendered = {}
    for df, meta in pairs:
        # (a) deterministic, chart-type-honouring builder
        try:
            cfg = build_baseline_chart(df, chart_type=meta.chart_type)
            r = render_chart(df, cfg)
            if r.success:
                det_ok += 1
                chart_type_rendered[cfg.chart_type] = chart_type_rendered.get(cfg.chart_type, 0) + 1
            else:
                det_fail.append((meta.table_id, meta.chart_type, r.error_message))
        except Exception as e:  # noqa: BLE001
            det_fail.append((meta.table_id, meta.chart_type, f"EXC {e}"))
        # (b) real trainer baseline builder (randomised), unbound
        try:
            tcfg = _trainer_baseline(df)
            tr = render_chart(df, tcfg)
            if tr.success:
                trn_ok += 1
            else:
                trn_fail.append((meta.table_id, tcfg.chart_type, tr.error_message))
        except Exception as e:  # noqa: BLE001
            trn_fail.append((meta.table_id, "?", f"EXC {e}"))

    n = len(pairs)
    print(f"deterministic builder render: {det_ok}/{n} ok")
    print(f"trainer _create_baseline_chart render: {trn_ok}/{n} ok")
    print(f"chart types exercised (deterministic): {chart_type_rendered}")
    if det_fail:
        print(f"deterministic failures ({len(det_fail)}): {det_fail[:5]}")
    if trn_fail:
        print(f"trainer failures ({len(trn_fail)}): {trn_fail[:5]}")

    # ---- GATE A verdict ----
    n_strata_ct = len(stats["by_chart_type"])
    n_strata_mag = len(stats["by_magnitude_bucket"])
    n_strata_pts = len(stats["by_npoints_bucket"])
    gate = {
        "n_tables": len(pool),
        "ge_several_hundred": len(pool) >= 300,
        "chart_type_buckets": n_strata_ct,
        "magnitude_buckets": n_strata_mag,
        "npoints_buckets": n_strata_pts,
        "diverse": n_strata_ct >= 3 and n_strata_mag >= 4 and n_strata_pts >= 3,
        "det_render_rate": round(det_ok / max(1, n), 3),
        "trainer_render_rate": round(trn_ok / max(1, n), 3),
        "render_ok": (det_ok / max(1, n)) >= 0.95 and (trn_ok / max(1, n)) >= 0.95,
    }
    gate["GATE_A_PASS"] = bool(
        gate["ge_several_hundred"] and gate["diverse"] and gate["render_ok"]
    )
    print("\n== GATE A ==")
    print(json.dumps(gate, indent=2))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "red_combo_stepA_data_pool_audit.json"
    with open(out, "w") as fh:
        json.dump(
            {
                "diversity_stats": stats,
                "render_compat": {
                    "n": n,
                    "deterministic_ok": det_ok,
                    "trainer_ok": trn_ok,
                    "chart_types_rendered": chart_type_rendered,
                    "deterministic_failures": det_fail[:20],
                    "trainer_failures": trn_fail[:20],
                },
                "gate_a": gate,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nwrote {out}")
    return 0 if gate["GATE_A_PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
