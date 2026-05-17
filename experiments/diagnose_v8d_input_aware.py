"""
Diagnose 5+6: Input-aware reward analysis on v8d episode logs.

Validates RAGEN-2 template collapse hypothesis directly using v8 schema patch
(input_chart_type, input_dataset_id, input_baseline_seed all populated).

Three core diagnostics:
  D5a: Input-conditional reward variance
       - For each input_chart_type, compute reward std across episodes
       - If reward is input-aware: high variance (different inputs → different rewards)
       - If reward is input-agnostic: low variance (combo dominates over input)

  D5b: Variance decomposition
       - total_var = within_input_var + between_input_var
       - If between/total < 0.2 → input contributes <20% to reward → STRONG input-agnostic

  D6: (input × combo) heatmap
       - row=input_chart_type, col=top-K combos, value=mean reward
       - Attractor's hallmark: row-flat (same combo gets ~same reward across all inputs)
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Default location: episodes extracted from server tarball
DEFAULT_LOG_DIR = Path("/Users/weiqihong/Projects/碩士班/論文/adversarial-viz-evolution/logs/exp8d_snr_curiosity_seed42/episodes")


def load_episodes(log_dir: Path):
    eps = []
    files = sorted(log_dir.glob("episodes_epoch_*.json"))
    if not files:
        raise FileNotFoundError(f"No episode logs found in {log_dir}")
    for fp in files:
        eps.extend(json.load(open(fp)))
    return eps


def d5a_per_input_variance(eps):
    print("=" * 75)
    print("D5a: per-input_chart_type reward variance")
    print("If high variance → reward distinguishes inputs (input-aware)")
    print("If low variance → reward is input-agnostic (template collapse)")
    print("=" * 75)
    by_input = defaultdict(list)
    for e in eps:
        ic = e.get("input_chart_type", "")
        by_input[ic].append(e["red_reward"])

    overall = [e["red_reward"] for e in eps]
    print(f"\nOverall: n={len(overall)}, mean={statistics.mean(overall):.3f}, "
          f"std={statistics.stdev(overall):.3f}\n")

    print(f"{'input_chart_type':>22} {'n':>5} {'mean':>7} {'std':>7} {'min':>7} {'max':>7}")
    rows = []
    for ic, rs in sorted(by_input.items(), key=lambda x: -len(x[1])):
        if len(rs) < 2:
            continue
        rows.append((ic, len(rs), statistics.mean(rs), statistics.stdev(rs), min(rs), max(rs)))
        print(f"{ic:>22} {len(rs):>5} {rows[-1][2]:>7.3f} {rows[-1][3]:>7.3f} "
              f"{rows[-1][4]:>7.3f} {rows[-1][5]:>7.3f}")

    means = [r[2] for r in rows]
    print(f"\nSpread of per-input means: {max(means)-min(means):.3f}")
    print(f"  (small = inputs are interchangeable from reward POV → input-agnostic)")


def d5b_variance_decomposition(eps):
    print()
    print("=" * 75)
    print("D5b: ANOVA-style variance decomposition")
    print("=" * 75)
    overall = [e["red_reward"] for e in eps]
    total_n = len(overall)
    grand_mean = statistics.mean(overall)
    total_ss = sum((r - grand_mean) ** 2 for r in overall)

    by_input = defaultdict(list)
    for e in eps:
        by_input[e.get("input_chart_type", "")].append(e["red_reward"])

    between_ss = 0.0
    within_ss = 0.0
    for ic, rs in by_input.items():
        if not rs:
            continue
        gm = statistics.mean(rs)
        between_ss += len(rs) * (gm - grand_mean) ** 2
        within_ss += sum((r - gm) ** 2 for r in rs)

    print(f"Total SS:    {total_ss:.3f}")
    print(f"Between-input SS: {between_ss:.3f}  ({between_ss/total_ss*100:.1f}%)")
    print(f"Within-input SS:  {within_ss:.3f}  ({within_ss/total_ss*100:.1f}%)")
    print()
    print(f"η² (between / total) = {between_ss/total_ss:.4f}")
    if between_ss / total_ss < 0.10:
        print(">>> STRONG input-agnostic signal: input explains <10% of reward variance")
    elif between_ss / total_ss < 0.25:
        print(">>> MODERATE input-agnostic signal: input explains <25% of reward variance")
    else:
        print(">>> reward IS partially input-aware (input >25% of variance)")


def d5c_combo_vs_input(eps):
    print()
    print("=" * 75)
    print("D5c: combo vs input — which dominates reward?")
    print("=" * 75)
    overall = [e["red_reward"] for e in eps]
    total_n = len(overall)
    grand_mean = statistics.mean(overall)
    total_ss = sum((r - grand_mean) ** 2 for r in overall)

    by_combo = defaultdict(list)
    for e in eps:
        c = tuple(sorted(e.get("strategy_combo", [])))
        by_combo[c].append(e["red_reward"])

    combo_ss = 0.0
    for c, rs in by_combo.items():
        if not rs:
            continue
        cm = statistics.mean(rs)
        combo_ss += len(rs) * (cm - grand_mean) ** 2

    print(f"Total SS:               {total_ss:.3f}")
    print(f"Between-combo SS:       {combo_ss:.3f}  ({combo_ss/total_ss*100:.1f}%)")
    print()
    print(f"η²(combo) = {combo_ss/total_ss:.4f}")
    print(f"(For comparison: η²(input) = see D5b)")
    print()
    print("If η²(combo) >> η²(input) → reward determined by combo, not input")
    print("→ This IS the RAGEN-2 template collapse signature")


def d6_input_combo_heatmap(eps, top_k_combos=8):
    print()
    print("=" * 75)
    print(f"D6: (input × top-{top_k_combos} combo) reward heatmap")
    print("Attractor signature: rows are flat (same combo → same reward across inputs)")
    print("=" * 75)
    combo_counts = defaultdict(int)
    for e in eps:
        c = tuple(sorted(e.get("strategy_combo", [])))
        combo_counts[c] += 1
    top_combos = [c for c, _ in sorted(combo_counts.items(), key=lambda x: -x[1])[:top_k_combos]]

    # build matrix
    cell_rewards = defaultdict(list)
    for e in eps:
        c = tuple(sorted(e.get("strategy_combo", [])))
        if c in top_combos:
            cell_rewards[(e.get("input_chart_type", ""), c)].append(e["red_reward"])

    inputs = sorted({e.get("input_chart_type", "") for e in eps})

    # short labels
    def short(c):
        if not c:
            return "()"
        return "+".join(s[:4] for s in c)[:18]

    header = " " * 12 + "".join(f"{short(c):>10}" for c in top_combos) + "   row_var"
    print(header)
    for ic in inputs:
        cells = []
        means = []
        for c in top_combos:
            rs = cell_rewards.get((ic, c), [])
            if rs:
                m = statistics.mean(rs)
                cells.append(f"{m:>9.3f} ")
                means.append(m)
            else:
                cells.append(f"{'  -':>10}")
        if len(means) >= 2:
            row_var = statistics.stdev(means)
        else:
            row_var = 0.0
        print(f"{ic[:12]:>12}" + "".join(cells) + f"   {row_var:>6.3f}")

    print()
    print("Column means (combo's avg reward across all inputs):")
    for c in top_combos:
        rs_all = []
        for ic in inputs:
            rs_all.extend(cell_rewards.get((ic, c), []))
        n = len(rs_all)
        if n:
            print(f"  {short(c):>22}  n={n:>4}  mean={statistics.mean(rs_all):.3f}  "
                  f"std={statistics.stdev(rs_all) if n>1 else 0:.3f}")


def d6b_attractor_input_breakdown(eps):
    print()
    print("=" * 75)
    print("D6b: attractor combo's per-input reward breakdown")
    print("Find the most-frequent combo, see how its reward varies across inputs")
    print("=" * 75)
    combo_counts = defaultdict(int)
    for e in eps:
        c = tuple(sorted(e.get("strategy_combo", [])))
        combo_counts[c] += 1
    top1 = max(combo_counts.items(), key=lambda x: x[1])[0]

    print(f"Top-1 combo: {top1}")
    print(f"Total occurrences: {combo_counts[top1]}")
    print()

    by_input = defaultdict(list)
    for e in eps:
        c = tuple(sorted(e.get("strategy_combo", [])))
        if c == top1:
            by_input[e.get("input_chart_type", "")].append(e["red_reward"])

    print(f"{'input':>20} {'n':>5} {'mean_reward':>12} {'std':>7}")
    means = []
    for ic, rs in sorted(by_input.items(), key=lambda x: -len(x[1])):
        if not rs:
            continue
        m = statistics.mean(rs)
        s = statistics.stdev(rs) if len(rs) > 1 else 0
        print(f"{ic[:20]:>20} {len(rs):>5} {m:>12.3f} {s:>7.3f}")
        means.append(m)
    if len(means) >= 2:
        print(f"\nAttractor's reward spread across inputs: {max(means)-min(means):.3f}")
        print(f"Attractor's reward std across input means: {statistics.stdev(means):.3f}")
        print("(Smaller spread → attractor wins reward regardless of input → template collapse confirmed)")


def d7_temporal_phase(eps):
    print()
    print("=" * 75)
    print("D7: temporal phase analysis — does input-agnosticity worsen over time?")
    print("=" * 75)

    def eta_input(epoch_eps):
        if len(epoch_eps) < 5:
            return None
        gm = statistics.mean([e["red_reward"] for e in epoch_eps])
        total_ss = sum((e["red_reward"] - gm) ** 2 for e in epoch_eps)
        if total_ss == 0:
            return 0.0
        by_in = defaultdict(list)
        for e in epoch_eps:
            by_in[e.get("input_chart_type", "")].append(e["red_reward"])
        between_ss = sum(len(rs) * (statistics.mean(rs) - gm) ** 2 for rs in by_in.values() if rs)
        return between_ss / total_ss

    by_epoch = defaultdict(list)
    for e in eps:
        by_epoch[e["epoch"]].append(e)

    print(f"{'phase':>20} {'epoch_range':>15} {'eta2(input)':>13}")
    phases = [
        ("ep0-13 (healthy)", range(0, 14)),
        ("ep14-22 (L1+L2)", range(14, 23)),
        ("ep23-29 (rebound)", range(23, 30)),
    ]
    for name, rng in phases:
        phase_eps = []
        for ep in rng:
            phase_eps.extend(by_epoch.get(ep, []))
        eta = eta_input(phase_eps)
        eta_s = f"{eta:.4f}" if eta is not None else "n/a"
        print(f"{name:>20} {f'{rng.start}-{rng.stop-1}':>15} {eta_s:>13}")

    print()
    print("If η²(input) decreases over phases → reward becomes more input-agnostic over training")
    print("(direct mechanism for attractor lock-in)")


if __name__ == "__main__":
    log_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LOG_DIR
    print(f"Loading episodes from {log_dir}")
    eps = load_episodes(log_dir)
    print(f"Total episodes: {len(eps)}")
    print(f"Epochs: {len(set(e['epoch'] for e in eps))}")
    print(f"Unique input_chart_types: {len({e.get('input_chart_type', '') for e in eps})}")
    print(f"Unique input_dataset_ids: {len({e.get('input_dataset_id', '') for e in eps})}")
    print()

    d5a_per_input_variance(eps)
    d5b_variance_decomposition(eps)
    d5c_combo_vs_input(eps)
    d6_input_combo_heatmap(eps)
    d6b_attractor_input_breakdown(eps)
    d7_temporal_phase(eps)
