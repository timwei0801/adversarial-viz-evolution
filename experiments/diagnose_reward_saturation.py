"""
Diagnose 2: Reward saturation & input-agnosticity using existing v6e episode logs.

Goal: validate (or refute) the hypothesis that Phase 1 attractor is driven by
reward signal pathologies, NOT just SFT-paradigm limitations.

Three checks:
  1. Reward saturation per epoch (validity / diversity binary mean)
  2. Per-combo reward dispersion (does same combo get same reward across episodes?)
  3. Cross-combo reward separation (can Red distinguish strong vs weak combos?)

NOTE: v6e episode logs do NOT include input_chart_type (pre-v8 schema).
We use strategy_combo as a proxy: if reward is input-aware, same combo across
many episodes should show high variance (different inputs → different rewards).
If reward is input-agnostic, same combo → near-constant reward.
"""

import json
import statistics
from collections import defaultdict
from pathlib import Path

LOG_DIR = Path("/Users/weiqihong/Projects/碩士班/論文/adversarial-viz-evolution/logs/exp6sysopt_vl7b_adversarial_seed42/episodes")


def load_all_episodes():
    eps = []
    for fp in sorted(LOG_DIR.glob("episodes_epoch_*.json")):
        eps.extend(json.load(open(fp)))
    return eps


def check1_reward_saturation(eps):
    print("=" * 70)
    print("CHECK 1: per-epoch reward dispersion (proxy for saturation)")
    print("=" * 70)
    by_epoch = defaultdict(list)
    for e in eps:
        by_epoch[e["epoch"]].append(e["red_reward"])

    print(f"{'epoch':>5} {'n':>4} {'mean':>7} {'std':>7} {'min':>7} {'max':>7} {'range':>7}")
    for ep in sorted(by_epoch.keys()):
        rs = by_epoch[ep]
        if len(rs) < 2:
            continue
        m = statistics.mean(rs)
        s = statistics.stdev(rs)
        print(f"{ep:>5} {len(rs):>4} {m:>7.3f} {s:>7.3f} {min(rs):>7.3f} {max(rs):>7.3f} {max(rs)-min(rs):>7.3f}")

    # aggregate stats
    all_rewards = [e["red_reward"] for e in eps]
    print()
    print(f"All episodes: n={len(all_rewards)}, mean={statistics.mean(all_rewards):.3f}, "
          f"std={statistics.stdev(all_rewards):.3f}")
    print(f"Reward range: [{min(all_rewards):.3f}, {max(all_rewards):.3f}]")


def check2_per_combo_dispersion(eps):
    print()
    print("=" * 70)
    print("CHECK 2: per-combo reward variance (input-aware proxy)")
    print("If reward is input-aware: high variance within same combo")
    print("If reward is input-agnostic: low variance within same combo")
    print("=" * 70)
    by_combo = defaultdict(list)
    for e in eps:
        combo = tuple(sorted(e.get("strategy_combo", [])))
        by_combo[combo].append(e["red_reward"])

    rows = []
    for combo, rs in by_combo.items():
        if len(rs) < 5:
            continue
        rows.append((len(rs), combo, statistics.mean(rs), statistics.stdev(rs),
                     min(rs), max(rs)))
    rows.sort(reverse=True)

    print(f"{'n':>5} {'mean':>7} {'std':>7} {'min':>7} {'max':>7} {'CV':>5}  combo")
    for n, combo, m, s, lo, hi in rows[:25]:
        cv = s / m if m > 0 else 0
        print(f"{n:>5} {m:>7.3f} {s:>7.3f} {lo:>7.3f} {hi:>7.3f} {cv:>5.2f}  {combo}")

    # aggregate diagnostic: weighted mean of within-combo std
    total_n = sum(n for n, *_ in rows)
    weighted_std = sum(n * s for n, _, _, s, *_ in rows) / total_n
    print()
    print(f"Weighted mean within-combo std: {weighted_std:.4f}")
    print(f"(Compare to overall reward std above. If within-combo << overall, reward depends mostly on combo, not input.)")


def check3_cross_combo_separation(eps):
    print()
    print("=" * 70)
    print("CHECK 3: cross-combo reward separation")
    print("Can Red distinguish strong vs weak combos via reward?")
    print("=" * 70)
    by_combo = defaultdict(list)
    for e in eps:
        combo = tuple(sorted(e.get("strategy_combo", [])))
        by_combo[combo].append(e["red_reward"])

    means = {c: statistics.mean(rs) for c, rs in by_combo.items() if len(rs) >= 5}
    if len(means) < 3:
        print("Not enough combos for separation analysis")
        return
    sorted_combos = sorted(means.items(), key=lambda x: -x[1])

    print("Top 5 combos by mean reward:")
    for c, m in sorted_combos[:5]:
        print(f"  {m:.3f}  {c}")
    print("Bottom 5 combos by mean reward:")
    for c, m in sorted_combos[-5:]:
        print(f"  {m:.3f}  {c}")

    spread = sorted_combos[0][1] - sorted_combos[-1][1]
    print(f"\nMean reward spread (top - bottom): {spread:.3f}")
    print(f"Number of combos with ≥5 samples: {len(means)}")


def check4_attractor_vs_others(eps):
    print()
    print("=" * 70)
    print("CHECK 4: attractor vs non-attractor reward gap")
    print("If reward 'rewards' attractor more, that's part of the lock-in mechanism.")
    print("=" * 70)
    by_combo = defaultdict(list)
    by_combo_detected = defaultdict(list)
    for e in eps:
        combo = tuple(sorted(e.get("strategy_combo", [])))
        by_combo[combo].append(e["red_reward"])
        by_combo_detected[combo].append(1 if e.get("detected") else 0)

    counts = [(c, len(rs)) for c, rs in by_combo.items()]
    counts.sort(key=lambda x: -x[1])

    print(f"{'rank':>4} {'count':>6} {'reward':>7} {'detect_rate':>12}  combo")
    for i, (c, n) in enumerate(counts[:15]):
        m = statistics.mean(by_combo[c])
        dr = statistics.mean(by_combo_detected[c])
        print(f"{i+1:>4} {n:>6} {m:>7.3f} {dr:>12.3f}  {c}")


if __name__ == "__main__":
    print("Loading episodes from", LOG_DIR)
    eps = load_all_episodes()
    print(f"Total episodes: {len(eps)}")
    print(f"Epochs covered: {len(set(e['epoch'] for e in eps))}")
    print()

    check1_reward_saturation(eps)
    check2_per_combo_dispersion(eps)
    check3_cross_combo_separation(eps)
    check4_attractor_vs_others(eps)
