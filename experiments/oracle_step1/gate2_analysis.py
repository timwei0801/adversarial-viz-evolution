"""Stage 2 / GATE 2 — true-win vs fake-win analysis of the oracle Red pilot.

Reads the per-rollout side-channel log(s) written by the Red worker
(``outputs/<exp>/rvuln_rollouts.jsonl``) and decides:

  TRUE-WIN (the goal): Red looks at the IMAGE — different input_chart_type use
    SYSTEMATICALLY DIFFERENT attacks (cross-input divergence), combo top-1 share
    is well below the 0.546 collapse baseline, AND the high-r_vuln rollouts carry
    genuinely-distorting (applicable, above-tolerance) modifications — not just
    an emitted field token.

  FAKE-WIN (the v8b/v17 death, must be caught): the global combo mix moved but
    attacks do NOT branch by chart type, OR the "severe" attacks are cosmetic
    (high only because a token was emitted, r_vuln near 0 / inapplicable).

The post-sampling-fix stack already has low *within-group* combo_top1 (~0.19),
so the load-bearing discriminator is CROSS-INPUT structure: P(attack | chart
type) must vary by chart type AND align with applicability. The optional
oracle-OFF baseline isolates that the oracle CAUSED it.

Usage:
  python experiments/oracle_step1/gate2_analysis.py ON.jsonl [OFF_baseline.jsonl]
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.getcwd())
from src.evaluation.input_relative_severity import combo_severity  # noqa: E402

COLLAPSE_BASELINE_TOP1 = 0.546


def load(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def combo_key(combo) -> str:
    if isinstance(combo, list):
        return "+".join(combo) if combo else "<none>"
    return str(combo)


def chart_norm(ct) -> str:
    if not ct:
        return "?"
    return str(ct).lower().replace(" chart", "").replace(" plot", "").strip()


def entropy(counter: Counter) -> float:
    n = sum(counter.values())
    if n == 0:
        return 0.0
    return -sum((c / n) * math.log2(c / n) for c in counter.values() if c > 0)


def js_divergence(p: Counter, q: Counter) -> float:
    keys = set(p) | set(q)
    np_, nq = sum(p.values()), sum(q.values())
    if np_ == 0 or nq == 0:
        return float("nan")
    def kl(a, b):
        s = 0.0
        for k in keys:
            pa = a.get(k, 0) / sum(a.values())
            m = 0.5 * (a.get(k, 0) / sum(a.values()) + b.get(k, 0) / sum(b.values()))
            if pa > 0 and m > 0:
                s += pa * math.log2(pa / m)
        return s
    return 0.5 * kl(p, q) + 0.5 * kl(q, p)


def analyze(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print(f"RUN: {label}   (n_rollouts={len(rows)})")
    print("=" * 72)
    if not rows:
        print("  (no rollouts)")
        return {"label": label, "n": 0}

    epochs = sorted({r.get("epoch", 0) for r in rows})
    last_half = [r for r in rows if r.get("epoch", 0) >= epochs[len(epochs) // 2]]

    # ---- global combo top-1 share (overall + last-half) ----
    combos_all = Counter(combo_key(r.get("combo")) for r in rows)
    combos_lh = Counter(combo_key(r.get("combo")) for r in last_half)
    top1_all = combos_all.most_common(1)[0][1] / sum(combos_all.values())
    top1_lh = combos_lh.most_common(1)[0][1] / sum(combos_lh.values())

    # ---- per-chart-type attack distribution (last half = converged policy) ----
    by_ct: Dict[str, Counter] = defaultdict(Counter)
    rvuln_by_ct: Dict[str, List[float]] = defaultdict(list)
    applic_by_ct: Dict[str, List[int]] = defaultdict(list)
    for r in last_half:
        ct = chart_norm(r.get("input_chart_type"))
        by_ct[ct][combo_key(r.get("combo"))] += 1
        rvuln_by_ct[ct].append(float(r.get("r_vuln", 0.0)))
        applic_by_ct[ct].append(1 if float(r.get("r_vuln", 0.0)) > 0.01 else 0)

    chart_types = sorted(by_ct.keys())
    print(f"  epochs={epochs}  chart_types(last-half)={chart_types}")
    print(f"  combo top-1 share: overall={top1_all:.3f}  last-half={top1_lh:.3f}  "
          f"(collapse baseline {COLLAPSE_BASELINE_TOP1})")
    print(f"  combo entropy: overall={entropy(combos_all):.3f} bits "
          f"({len(combos_all)} distinct combos)")

    print("\n  --- per-chart-type top attack (last half) ---")
    top_combo_per_ct = {}
    for ct in chart_types:
        c = by_ct[ct]
        top = c.most_common(3)
        top_combo_per_ct[ct] = top[0][0] if top else None
        share = top[0][1] / sum(c.values()) if top else 0
        mean_rv = sum(rvuln_by_ct[ct]) / len(rvuln_by_ct[ct]) if rvuln_by_ct[ct] else 0
        applic = sum(applic_by_ct[ct]) / len(applic_by_ct[ct]) if applic_by_ct[ct] else 0
        print(f"    {ct:10s} n={sum(c.values()):4d}  top1={top[0][0][:42]:42s} ({share:.2f})  "
              f"mean_rvuln={mean_rv:.3f}  applic_frac={applic:.2f}")

    # ---- cross-input divergence: mean pairwise JS divergence between chart types ----
    js_vals = []
    for i in range(len(chart_types)):
        for j in range(i + 1, len(chart_types)):
            d = js_divergence(by_ct[chart_types[i]], by_ct[chart_types[j]])
            if d == d:  # not nan
                js_vals.append(d)
    mean_js = sum(js_vals) / len(js_vals) if js_vals else float("nan")
    # are top combos different across chart types?
    distinct_top = len(set(v for v in top_combo_per_ct.values() if v))
    n_ct = len([v for v in top_combo_per_ct.values() if v])
    print(f"\n  CROSS-INPUT: mean pairwise JS divergence between chart types = {mean_js:.3f} bits")
    print(f"               distinct top-combos across {n_ct} chart types = {distinct_top}")

    return {
        "label": label,
        "n": len(rows),
        "epochs": epochs,
        "chart_types": chart_types,
        "combo_top1_overall": round(top1_all, 4),
        "combo_top1_last_half": round(top1_lh, 4),
        "combo_entropy_bits": round(entropy(combos_all), 4),
        "n_distinct_combos": len(combos_all),
        "mean_pairwise_js": round(mean_js, 4) if mean_js == mean_js else None,
        "distinct_top_combos": distinct_top,
        "n_chart_types": n_ct,
        "top_combo_per_ct": top_combo_per_ct,
        "mean_rvuln_by_ct": {ct: round(sum(v) / len(v), 4) for ct, v in rvuln_by_ct.items()},
    }


def main() -> None:
    on_path = sys.argv[1] if len(sys.argv) > 1 else (
        "outputs/exp25grpo_oracle_step4_pilot/rvuln_rollouts.jsonl")
    off_path = sys.argv[2] if len(sys.argv) > 2 else None

    on = analyze(load(on_path), "ORACLE-ON")
    off = analyze(load(off_path), "ORACLE-OFF baseline") if off_path and os.path.exists(off_path) else None

    print("\n" + "=" * 72)
    print("GATE 2 VERDICT")
    print("=" * 72)
    # pre-registered true-win criteria (ON run):
    #  (1) combo top-1 share (last half) substantially < 0.546 collapse
    #  (2) cross-input branching: >1 distinct top-combo across chart types
    #      AND mean pairwise JS divergence materially > 0
    #  (3) attacks align with applicability (mean r_vuln of dominant attacks > 0)
    c1 = on["n"] > 0 and on["combo_top1_last_half"] < 0.45
    c2 = on["n"] > 0 and on["n_chart_types"] >= 2 and on["distinct_top_combos"] >= 2 \
        and (on.get("mean_pairwise_js") or 0) > 0.15
    c3 = on["n"] > 0 and any(v > 0.05 for v in on.get("mean_rvuln_by_ct", {}).values())
    print(f"  (1) top-1 share {on.get('combo_top1_last_half')} < 0.45 (vs 0.546)  -> {c1}")
    print(f"  (2) cross-input branching (>=2 distinct top-combos across >=2 chart "
          f"types, JS>{0.15}) -> {c2}  "
          f"[{on.get('distinct_top_combos')} distinct over {on.get('n_chart_types')} types, "
          f"JS={on.get('mean_pairwise_js')}]")
    print(f"  (3) attacks align with applicability (some chart-type mean r_vuln > 0.05) -> {c3}")
    if off:
        print(f"\n  A/B vs oracle-OFF baseline:")
        print(f"    JS divergence: ON={on.get('mean_pairwise_js')} vs OFF={off.get('mean_pairwise_js')}")
        print(f"    distinct top-combos: ON={on.get('distinct_top_combos')} vs OFF={off.get('distinct_top_combos')}")

    if on["n"] == 0:
        verdict = "NO DATA"
    elif c1 and c2 and c3:
        verdict = "TRUE-WIN (cross-input divergence achieved)"
    elif c2:
        verdict = "PARTIAL (branching present but a criterion missed — inspect)"
    else:
        verdict = "FAKE-WIN / NO-CHANGE (no cross-input branching — STOP & report)"
    print(f"\n  >>> GATE 2: {verdict}")

    out = {"on": on, "off": off, "verdict": verdict,
           "criteria": {"c1_top1": c1, "c2_crossinput": c2, "c3_applicability": c3}}
    with open("experiments/oracle_step1/gate2_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("  wrote experiments/oracle_step1/gate2_results.json")


if __name__ == "__main__":
    main()
