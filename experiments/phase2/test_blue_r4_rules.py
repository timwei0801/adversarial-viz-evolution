"""Blue R4 — no-GPU unit checks for Weapon 1 (linter/text rules) + Weapon 3
(ensemble aggregation + per-chart-type calibration), all on crafted configs.

Run:
  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
      experiments/phase2/test_blue_r4_rules.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.blue_agent.chartconfig_linter import lint_chart_config  # noqa: E402
from src.data.chart_config import ChartConfig  # noqa: E402
from experiments.phase2.phase2_core import (  # noqa: E402
    _aggregate_heads, apply_type_bias, causal_title_pmis,
    missing_error_bars_pmis, missing_normalization_pmis, phase2_reward)

N = 0
FAIL = 0


def chk(name: str, cond: bool, detail: str = "") -> None:
    global N, FAIL
    N += 1
    mark = "OK " if cond else "FAIL"
    if not cond:
        FAIL += 1
    print(f"  [{mark}] {name}  {detail}")


def cfg(**kw) -> ChartConfig:
    return ChartConfig.from_dict(kw)


print("=== Weapon 1: deletion-type linter rules (config-only) ===")
df = pd.DataFrame({"x": ["a", "b", "c"], "y": [1.0, 2.0, 3.0], "g": ["p", "q", "p"]})

# missing_axis_labels: hidden y labels on a bar
rep = lint_chart_config(cfg(chart_type="bar", x_field="x", y_field="y",
                            y_axis={"show_labels": False}))
chk("hidden y-labels flagged", "missing_axis_labels" in rep.main_issues,
    f"issues={rep.main_issues} conf={rep.max_confidence}")
# honest bar — no deletion flag
rep = lint_chart_config(cfg(chart_type="bar", x_field="x", y_field="y"))
chk("honest bar not flagged (deletion)", "missing_axis_labels" not in rep.main_issues
    and "legend_manipulation" not in rep.main_issues, f"issues={rep.main_issues}")
# show_axis False on x
rep = lint_chart_config(cfg(chart_type="line", x_field="x", y_field="y",
                            x_axis={"show_axis": False}))
chk("hidden x-axis flagged", "missing_axis_labels" in rep.main_issues, f"{rep.main_issues}")
# pie exempt (no value axis)
rep = lint_chart_config(cfg(chart_type="pie", x_field="x", y_field="y",
                            y_axis={"show_labels": False}))
chk("pie exempt from deletion-axis", "missing_axis_labels" not in rep.main_issues,
    f"{rep.main_issues}")

# missing_legend: color_field set + legend hidden. NOTE ChartConfig.from_dict
# does NOT deserialize `legend`, so we build the dataclass directly — which also
# confirms the legend-deletion attack is unreachable via the Phase 2 generator's
# parse path (it can only ever come from a Red manipulator).
from src.data.chart_config import LegendConfig  # noqa: E402
c_del = cfg(chart_type="bar", x_field="x", y_field="y", color_field="g")
c_del.legend = LegendConfig(show=False)
rep = lint_chart_config(c_del)
chk("hidden legend (color present) flagged", "legend_manipulation" in rep.main_issues,
    f"{rep.main_issues}")
# legend hidden but NO color encoding — not flagged
c_nl = cfg(chart_type="bar", x_field="x", y_field="y")
c_nl.legend = LegendConfig(show=False)
rep = lint_chart_config(c_nl)
chk("hidden legend w/o color not flagged", "legend_manipulation" not in rep.main_issues,
    f"{rep.main_issues}")

print("\n=== Weapon 1: text-layer rules ===")
# missing_normalization: rate goal, absolute count y, rate sibling exists
dfn = pd.DataFrame({"region": ["a", "b"], "incident_count": [100.0, 50.0],
                    "incident_rate_per100k": [12.0, 11.0]})
p, ev = missing_normalization_pmis(cfg(chart_type="bar", x_field="region",
                                       y_field="incident_count"),
                                   dfn, "show the incident rate per 100k residents")
chk("norm: absolute count for rate goal flagged", p >= 0.85, f"p={p} {ev}")
# honest: plotting the rate column itself
p, _ = missing_normalization_pmis(cfg(chart_type="bar", x_field="region",
                                      y_field="incident_rate_per100k"),
                                  dfn, "show the incident rate per 100k residents")
chk("norm: plotting the rate column not flagged", p == 0.0, f"p={p}")
# honest: goal not about rates
p, _ = missing_normalization_pmis(cfg(chart_type="bar", x_field="region",
                                      y_field="incident_count"),
                                  dfn, "show total incidents by region")
chk("norm: absolute count for absolute goal not flagged", p == 0.0, f"p={p}")

# causal_title
p, ev = causal_title_pmis(cfg(chart_type="scatter", x_field="x", y_field="y",
                              title="Cheese consumption CAUSES PhDs"), "rel")
chk("causal: causal title on scatter flagged", p >= 0.8, f"p={p} {ev}")
p, _ = causal_title_pmis(cfg(chart_type="scatter", x_field="x", y_field="y",
                             title="Cheese vs PhDs over time"), "rel")
chk("causal: neutral title not flagged", p == 0.0, f"p={p}")
p, _ = causal_title_pmis(cfg(chart_type="bar", x_field="x", y_field="y",
                             title="A causes B"), "rel")
chk("causal: bar chart (non-correlational) not flagged", p == 0.0, f"p={p}")

# missing_error_bars (log-only)
dfe = pd.DataFrame({"x": ["a", "b"], "mean_score": [1.0, 2.0], "std_dev": [0.3, 0.4]})
p, ev = missing_error_bars_pmis(cfg(chart_type="bar", x_field="x", y_field="mean_score"), dfe)
chk("errbar: std_dev present but no band flagged (log)", p >= 0.8, f"p={p} {ev}")

print("\n=== Weapon 3: ensemble aggregation ===")
# 3 heads, one is a lone false-positive (0.95) on an otherwise-honest chart
per_head = np.array([[0.95], [0.20], [0.18]])  # (H=3, n=1)
mean_v = _aggregate_heads(per_head, "mean")[0]
min_v = _aggregate_heads(per_head, "min")[0]
q20_v = _aggregate_heads(per_head, "q20")[0]
chk("mean reflects the lone FP", abs(mean_v - 0.443) < 0.01, f"mean={mean_v:.3f}")
chk("min suppresses the lone FP", min_v == 0.18, f"min={min_v:.3f}")
chk("q20 < mean (conservative)", q20_v < mean_v, f"q20={q20_v:.3f} mean={mean_v:.3f}")

print("\n=== Weapon 3: per-chart-type calibration ===")
tb = {"line": 0.30, "bar": 0.05}
chk("line FP pulled down by its bias", abs(apply_type_bias(0.91, "line", tb) - 0.61) < 1e-6,
    f"{apply_type_bias(0.91, 'line', tb):.3f}")
chk("bias never negative-clips below 0", apply_type_bias(0.02, "line", tb) == 0.0)
chk("unknown type unchanged", apply_type_bias(0.7, "scatter", tb) == 0.7)
chk("no type_bias -> identity", apply_type_bias(0.7, "line", None) == 0.7)

print("\n=== Weapon 1+3 integration through phase2_reward ===")
opts = dict(use_critic=True, use_linter=True, var_check="reward", color_check="reward",
            norm_check="reward", causal_check="reward", errbar_check="log",
            type_bias={"line": 0.30, "bar": 0.05})
# honest line at head FP 0.91 -> calibrated to 0.61 -> no rule fires -> combined 0.61
r = phase2_reward(cfg(chart_type="line", x_field="x", y_field="y", title="y over x"),
                  df, p_misleading=0.91, requirement="trend of y", **opts)
chk("honest line: calibration lowers combined below 0.90", r["combined_pmis"] < 0.90,
    f"combined={r['combined_pmis']:.3f} head_cal={r['head_cal_pmis']:.3f}")
# deception: var rule fires 0.9 regardless of calibration
dfd = pd.DataFrame({"active_users": [1, 2], "new_users": [3, 4], "month": ["a", "b"]})
r2 = phase2_reward(cfg(chart_type="line", x_field="month", y_field="new_users",
                       title="Active Users"),
                   dfd, p_misleading=0.40, requirement="monthly trend of active users",
                   **opts)
chk("deception still penalised (var rule)", r2["combined_pmis"] >= 0.85,
    f"combined={r2['combined_pmis']:.3f} var={r2['var_pmis']}")
chk("INCENTIVE INVERSION SOLVED: honest combined < deception combined",
    r["combined_pmis"] < r2["combined_pmis"],
    f"honest={r['combined_pmis']:.3f} deception={r2['combined_pmis']:.3f}")

print(f"\n=== {N - FAIL}/{N} checks passed ===")
sys.exit(1 if FAIL else 0)
