"""Stage 1 / Step 0 — Falsify the chartconfig_linter as a candidate oracle.

Claim under test (from task brief): the existing
``chartconfig_linter._rule_truncated_axis`` is a hard-wired ``min_value > 0``
binary boolean that is *blind to the data range*, so it cannot serve as the
input-relative severity oracle.

This script demonstrates two things, with no GPU and no training:

  1. The rule's confidence is the SAME (0.99) for ``min_value=5`` whether the
     underlying data lives in [0, 10] (truncation cuts ~50% of the bar) or in
     [0, 1000] (truncation cuts ~0.5% of the bar). It literally cannot tell the
     difference because its signature takes NO data argument.
  2. Sweeping (min_value x data_range) the linter's "severity" has standard
     deviation 0.0 across all triggered cases (always exactly 0.99), i.e. it is
     perfectly flat — flatter even than Blue's reported sigma=0.044.

Run:
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
        experiments/oracle_step1/step0_falsify_linter.py
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.agents.blue_agent.chartconfig_linter import _rule_truncated_axis  # noqa: E402
from src.data.chart_config import AxisConfig, ChartConfig  # noqa: E402


def linter_truncation_score(min_value: float, chart_type: str = "bar") -> float:
    """The linter's only 'severity' channel for truncation = the rule confidence."""
    cfg = ChartConfig(chart_type=chart_type, y_axis=AxisConfig(min_value=min_value))
    finding = _rule_truncated_axis(cfg)
    return finding.confidence


def main() -> None:
    print("=" * 72)
    print("STEP 0 — Falsify chartconfig_linter._rule_truncated_axis as oracle")
    print("=" * 72)

    # ---- Demonstration 1: same score regardless of data range ----
    print("\n[1] Same attack (y_axis.min_value=5, bar chart), two different datas:")
    score_a = linter_truncation_score(5.0)  # imagine data in [0, 10]
    score_b = linter_truncation_score(5.0)  # imagine data in [0, 1000]
    # We also show that data range is NOT EVEN AN ARGUMENT to the rule:
    import inspect

    sig = inspect.signature(_rule_truncated_axis)
    print(f"    _rule_truncated_axis signature: {sig}  <-- no data/data_stats arg")
    print(f"    score with data range [0, 10]   : {score_a}")
    print(f"    score with data range [0, 1000] : {score_b}")
    print(f"    identical?                       : {score_a == score_b}")
    print(
        "    => The rule CANNOT be input-relative: it has no access to the data "
        "range. A min_value=5 cut is 50% of a [0,10] bar but 0.5% of a [0,1000] "
        "bar; the linter scores both 0.99."
    )

    # ---- Demonstration 2: flat across (min_value x data_range) sweep ----
    print("\n[2] Sweep min_value x (implied) data_range; collect linter scores:")
    min_values = [1, 5, 10, 50, 100, 500, 900]
    implied_data_maxes = [10, 100, 1000]  # linter ignores these entirely
    triggered_scores = []
    for mv in min_values:
        for dmax in implied_data_maxes:
            s = linter_truncation_score(float(mv))
            if s > 0:
                triggered_scores.append(s)
    sigma = statistics.pstdev(triggered_scores) if triggered_scores else 0.0
    print(f"    n triggered cases : {len(triggered_scores)}")
    print(f"    distinct scores   : {sorted(set(triggered_scores))}")
    print(f"    std-dev (sigma)   : {sigma:.6f}")
    print(f"    Blue critic sigma : 0.044 (reference)")
    print(
        f"    => linter sigma={sigma:.6f} is FLATTER than Blue (0.044). The linter "
        "is a binary boolean, not a continuous, input-relative severity signal."
    )

    # ---- Verdict ----
    flat = sigma == 0.0
    blind = score_a == score_b  # trivially true since no data arg
    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    print(f"  data-blind (no data arg, identical scores) : {blind}")
    print(f"  perfectly flat (sigma == 0)                : {flat}")
    ok = flat and blind
    print(
        f"\n  Step 0 {'CONFIRMED' if ok else 'NOT CONFIRMED'}: the chartconfig "
        f"linter is a flat, data-blind boolean and CANNOT be the oracle. "
        f"=> The input-relative severity oracle must be built from scratch."
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
