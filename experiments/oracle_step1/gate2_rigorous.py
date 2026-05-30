"""Stage 2 / GATE 2 — RIGOROUS true-win vs fake-win (adversarial against the
global-diversity confound).

The naive cross-input JS divergence is confounded: with high within-group
diversity and few rollouts per chart type, slicing a globally-diverse attack
stream by chart type ALWAYS looks divergent (sparsity). That is NOT input
branching. Two controls:

  (A) PERMUTATION NULL TEST — shuffle the chart-type labels K times and recompute
      the mean pairwise JS divergence. If the observed divergence is not clearly
      above the shuffled null (p > 0.05), the apparent "cross-input divergence"
      is just global diversity. This is the load-bearing fake-win guard.

  (B) APPLICABILITY / r_vuln TREND — the collapse hypothesis says Red emits a
      FIXED (cartesian-axis-heavy) attack distribution regardless of input, so
      non-cartesian charts (pie) get ~0 applicable attacks forever. The branching
      hypothesis says Red learns chart-type-appropriate attacks, so r_vuln on
      non-cartesian charts RISES over epochs. We report the per-epoch r_vuln
      slope, split cartesian vs non-cartesian.

Deterministic permutation (seeded by index parity — no Math.random) so reruns
match. Usage:
  python experiments/oracle_step1/gate2_rigorous.py <rollouts.jsonl> [n_perm]
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List

CARTESIAN = {"bar", "grouped_bar", "stacked_bar", "line", "area", "histogram", "scatter"}
NONCARTESIAN = {"pie", "box", "map", "donut"}


def load(path: str) -> List[Dict[str, Any]]:
    out = []
    for line in open(path):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def ckey(combo) -> str:
    return "+".join(combo) if isinstance(combo, list) and combo else "<none>"


def cnorm(ct) -> str:
    return str(ct or "?").lower().replace(" chart", "").replace(" plot", "").strip()


def mean_pairwise_js(groups: Dict[str, Counter]) -> float:
    keys = [k for k in groups if sum(groups[k].values()) > 0]
    if len(keys) < 2:
        return 0.0
    def js(p, q):
        allk = set(p) | set(q)
        np_, nq = sum(p.values()), sum(q.values())
        def kl(a, na, b, nb):
            s = 0.0
            for k in allk:
                pa = a.get(k, 0) / na
                m = 0.5 * (a.get(k, 0) / na + b.get(k, 0) / nb)
                if pa > 0 and m > 0:
                    s += pa * math.log2(pa / m)
            return s
        return 0.5 * kl(p, np_, q, nq) + 0.5 * kl(q, nq, p, np_)
    vals = [js(groups[keys[i]], groups[keys[j]])
            for i in range(len(keys)) for j in range(i + 1, len(keys))]
    return sum(vals) / len(vals) if vals else 0.0


def lcg(seed: int):
    """Deterministic PRNG (no Math.random / time) for reproducible permutations."""
    state = seed & 0xFFFFFFFF
    while True:
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        yield state / 0x7FFFFFFF


def permute(labels: List[str], rng) -> List[str]:
    a = list(labels)
    for i in range(len(a) - 1, 0, -1):
        j = int(next(rng) * (i + 1))
        a[i], a[j] = a[j], a[i]
    return a


def slope(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((xs[i] - mx) * (ys[i] - my) for i in range(n)) / den


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else \
        "outputs/exp25grpo_oracle_step4_pilot/rvuln_rollouts.jsonl"
    n_perm = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    rows = load(path)
    print("=" * 72)
    print(f"RIGOROUS GATE 2 — {path}")
    print(f"n_rollouts={len(rows)}  n_perm={n_perm}")
    print("=" * 72)
    if len(rows) < 16:
        print("  TOO FEW ROLLOUTS for a meaningful test (need a bigger run).")

    cts = [cnorm(r.get("input_chart_type")) for r in rows]
    combos = [ckey(r.get("combo")) for r in rows]

    # ---- (A) permutation null test on cross-input JS ----
    obs_groups: Dict[str, Counter] = defaultdict(Counter)
    for ct, cmb in zip(cts, combos):
        obs_groups[ct][cmb] += 1
    obs_js = mean_pairwise_js(obs_groups)
    rng = lcg(12345)
    ge = 0
    null_vals = []
    for _ in range(n_perm):
        perm = permute(cts, rng)
        g: Dict[str, Counter] = defaultdict(Counter)
        for ct, cmb in zip(perm, combos):
            g[ct][cmb] += 1
        nj = mean_pairwise_js(g)
        null_vals.append(nj)
        if nj >= obs_js - 1e-12:
            ge += 1
    p_val = ge / n_perm
    null_mean = sum(null_vals) / len(null_vals)
    print("\n(A) PERMUTATION NULL TEST (cross-input combo divergence):")
    print(f"    observed mean pairwise JS = {obs_js:.4f} bits")
    print(f"    null (shuffled) mean JS   = {null_mean:.4f} bits")
    print(f"    p-value (null >= observed) = {p_val:.4f}")
    print(f"    => cross-input structure is {'SIGNIFICANT' if p_val < 0.05 else 'NOT significant (diversity confound)'}")

    # ---- (B) r_vuln applicability + trend, cartesian vs non-cartesian ----
    print("\n(B) APPLICABILITY & r_vuln TREND:")
    def bucket(ct):
        if ct in CARTESIAN:
            return "cartesian"
        if ct in NONCARTESIAN:
            return "noncartesian"
        return "other"
    epochs = sorted({r.get("epoch", 0) for r in rows})
    for grp in ("cartesian", "noncartesian"):
        rv = [float(r.get("r_vuln", 0.0)) for r, ct in zip(rows, cts) if bucket(ct) == grp]
        if not rv:
            print(f"    {grp:13s}: no rollouts")
            continue
        per_ep_x, per_ep_y = [], []
        for e in epochs:
            vals = [float(r.get("r_vuln", 0.0)) for r, ct in zip(rows, cts)
                    if r.get("epoch", 0) == e and bucket(ct) == grp]
            if vals:
                per_ep_x.append(e)
                per_ep_y.append(sum(vals) / len(vals))
        sl = slope(per_ep_x, per_ep_y)
        first = sum(per_ep_y[:max(1, len(per_ep_y)//3)]) / max(1, len(per_ep_y)//3)
        last = sum(per_ep_y[-max(1, len(per_ep_y)//3):]) / max(1, len(per_ep_y)//3)
        print(f"    {grp:13s}: n={len(rv):3d}  mean_rvuln={sum(rv)/len(rv):.3f}  "
              f"applic_frac={sum(1 for v in rv if v>0.01)/len(rv):.2f}  "
              f"trend_slope={sl:+.4f}/ep  (first3rd={first:.3f} -> last3rd={last:.3f})")

    # ---- verdict ----
    print("\n" + "=" * 72)
    print("RIGOROUS VERDICT")
    print("=" * 72)
    sig = p_val < 0.05
    noncart_rv = [float(r.get("r_vuln", 0.0)) for r, ct in zip(rows, cts)
                  if bucket(cnorm(ct)) == "noncartesian"] if False else \
                 [float(r.get("r_vuln", 0.0)) for r, ct in zip(rows, cts)
                  if cnorm(ct) in NONCARTESIAN]
    noncart_mean = (sum(noncart_rv) / len(noncart_rv)) if noncart_rv else 0.0
    print(f"  cross-input combo structure significant (p<0.05): {sig}  (p={p_val:.4f})")
    print(f"  non-cartesian mean r_vuln (branching to pie/box?): {noncart_mean:.3f}")
    if len(rows) < 120:
        print("  ** SAMPLE TOO SMALL for a confident GATE-2 ruling — bigger run needed **")
    print()
    if not sig:
        print("  => Cross-input divergence is NOT distinguishable from global diversity.")
        print("     This is the FAKE-WIN signature (diversity, not input-branching).")
    else:
        print("  => Cross-input structure is statistically real. Check r_vuln trend +")
        print("     non-cartesian applicability to confirm Red BRANCHES (not just")
        print("     fixed-policy applicability of cartesian attacks).")


if __name__ == "__main__":
    main()
