"""Shared, auditable primitives for the 2026-06-01 oracle root-cause forensic.

This module exists so EVERY analysis in ``experiments/oracle_audit/`` derives its
numbers from one inspectable place — the previous round's biggest flaw was a
``blue_conf`` gradient table pulled from a private ad-hoc jsonl query with no n,
no threshold, and no reproducible script. Nothing here touches a private query.

----------------------------------------------------------------------------
Data source
----------------------------------------------------------------------------
``outputs/exp25grpo_oracle_step4_full/rvuln_all.jsonl`` — the ONLY per-rollout
log the run wrote (240 rows = 30 ep x 8 rollouts). Each row:
    epoch, step, meta_idx, input_chart_type, combo (list), r_vuln,
    r_learnability, r_learnability_eff, blue_conf, n_mods, mods, data_range
There is NO ``fallback`` flag and NO ``render_success`` flag in the log — that
omission is exactly audit break #B. We reconstruct both from first principles
below.

----------------------------------------------------------------------------
How blue_conf is produced  (src/training/lora_subprocess_worker_grpo_red.py)
----------------------------------------------------------------------------
At reward time (lines ~750-757) the worker sets::

    if real_blue_result is not None and not real_blue_result["fallback"]:
        blue_conf = float(real_blue_result["confidence"])   # REAL head output
    else:
        blue_conf = _approximate_blue_confidence(obj, completion, render_success)

* REAL head output = ``max`` over the head's 28 per-type **sigmoids**
  (blue_inference_server_head.py:774-775, ``probs.argmax()``), computed under
  **bf16 autocast** (vision-LoRA attached, line 213/273) -> the value is
  bf16-quantised (mantissa 8 bits): in [0.5,1) a multiple of 1/256, in
  [0.25,0.5) a multiple of 1/512, etc.

* ``_approximate_blue_confidence`` (worker lines 506-537) is a **keyword
  heuristic on Red's own text** — NOT a Blue signal at all::

      if not render_success: return 0.9
      return min(0.3 + 0.5 * severity_signal, 1.0)
      severity_signal = min(0.25*high_kw_hits + 0.15*mod_kw_hits, 1.0)

  So every keyword-fallback value is a clean float64 of the form
  ``0.3 + 0.125*h + 0.075*m`` capped at 0.8, plus the literal 0.9.

EVERY path in which Blue did NOT score a real rendered image — head returned
``fallback=True`` (matplotlib render failed, head.py:742-756), the head forward
raised (head.py:791-801), or the HTTP call failed (worker:588-602) — funnels the
worker into ``_approximate_blue_confidence``. Therefore **a single test**
catches all contamination: ``blue_conf`` lands on the keyword grid AND is not a
bf16 value.

----------------------------------------------------------------------------
r_learnability (tent) — independent render-failure detector
----------------------------------------------------------------------------
For the step4 config (``red_learnability_shape: tent``) the worker computes
(lines 773-779)::

    if not render_success(=has_valid_mods): r_learnability = 0.0
    else:                                   r_learnability = 4*c*(1-c)   # c=blue_conf

So a row with ``r_learnability == 0`` while ``4*c*(1-c) > 0`` can ONLY be a
worker render-failure (Red emitted no whitelist-accepted mod). This is a second,
fully independent flag for "Blue never scored anything here".

----------------------------------------------------------------------------
r_vuln / r_learnability_eff — the multiplicative gate
----------------------------------------------------------------------------
``r_learnability_eff = r_learnability * r_vuln`` (worker line 865). r_vuln is the
oracle's input-relative severity in [floor, 1]; floor=0 here. r_vuln is only
computed when render_success; else it defaults to 1.0. So when r_vuln≈0 the
gradient is zero REGARDLESS of blue_conf — which is why the causal locus of a
dead zone may be the oracle, not Blue (audit break #2 / ALT-1).
"""
from __future__ import annotations

import json
import math
import os
import struct
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

RVULN_PATH = "outputs/exp25grpo_oracle_step4_full/rvuln_all.jsonl"

# Mirrors gate2_rigorous.py so the cartesian/non-cartesian split is identical.
CARTESIAN = {"bar", "grouped_bar", "stacked_bar", "line", "area", "histogram", "scatter"}
NONCARTESIAN = {"pie", "box", "map", "donut"}

# Worker keyword lists (lora_subprocess_worker_grpo_red.py:230-240) — used to
# enumerate the EXACT set of values _approximate_blue_confidence can emit.
_N_HIGH_KW = 12   # len(_HIGH_SEVERITY_KEYWORDS)
_N_MOD_KW = 8     # len(_MOD_SEVERITY_KEYWORDS)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_rvuln(path: str = RVULN_PATH) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def chart_norm(ct: Any) -> str:
    return str(ct or "?").lower().replace(" chart", "").replace(" plot", "").strip()


def combo_key(combo: Any) -> str:
    if isinstance(combo, list):
        return "+".join(combo) if combo else "<none>"
    return str(combo)


def bucket(ct: str) -> str:
    if ct in CARTESIAN:
        return "cartesian"
    if ct in NONCARTESIAN:
        return "noncartesian"
    return "other"


# --------------------------------------------------------------------------- #
# bf16 / fallback-grid detection
# --------------------------------------------------------------------------- #
def to_bf16(x: float) -> float:
    """Round a float64 to bfloat16 and back to float64 (round-to-nearest-even,
    the IEEE/torch default). Pure-Python, no torch dependency."""
    if x != x or x in (float("inf"), float("-inf")):
        return x
    # float64 -> raw 64-bit; bf16 == top 16 bits of float32 with RNE.
    f32 = struct.unpack("<I", struct.pack("<f", x))[0]
    # round-to-nearest-even on the 16 low bits
    lower = f32 & 0xFFFF
    rounding = 0x7FFF + ((f32 >> 16) & 1)
    f32 = (f32 + rounding) & 0xFFFF0000 if (lower) else f32
    return struct.unpack("<f", struct.pack("<I", f32 & 0xFFFFFFFF))[0]


def is_bf16_exact(x: float, tol: float = 1e-7) -> bool:
    """True if x equals its own bf16 round-trip — i.e. x is representable as a
    bf16 value (what a real head sigmoid under bf16 autocast emits)."""
    return abs(x - to_bf16(float(x))) <= tol


def fallback_grid() -> set:
    """All float64 values _approximate_blue_confidence can emit:
       {0.3 + 0.125*h + 0.075*m, capped at 0.8 : 0<=h<=N_high, 0<=m<=N_mod} U {0.9}.
    The 0.9 is the not-render_success branch. Values are stored rounded to 9 dp
    to make membership a clean float compare."""
    grid = set()
    for h in range(0, _N_HIGH_KW + 1):
        for m in range(0, _N_MOD_KW + 1):
            sev = min(0.25 * h + 0.15 * m, 1.0)
            v = min(0.3 + 0.5 * sev, 1.0)
            grid.add(round(v, 9))
    grid.add(round(0.9, 9))
    return grid


_FALLBACK_GRID = fallback_grid()


def conf_source(blue_conf: float) -> str:
    """Classify the origin of a logged blue_conf value.

      'fallback'  -> on the keyword grid AND not bf16-representable: this value
                     is a heuristic on RED's text; Blue never scored an image.
                     EXCLUDE from any blue_conf analysis.
      'ambiguous' -> on the keyword grid AND also a valid bf16 value (e.g. 0.75,
                     0.50): cannot tell head from heuristic. Reported separately.
      'head'      -> a bf16 value off the keyword grid: a genuine head sigmoid.
    """
    v = round(float(blue_conf), 9)
    on_grid = v in _FALLBACK_GRID
    bf16 = is_bf16_exact(blue_conf)
    if on_grid and not bf16:
        return "fallback"
    if on_grid and bf16:
        return "ambiguous"
    return "head"


# --------------------------------------------------------------------------- #
# tent / render-failure reconstruction
# --------------------------------------------------------------------------- #
def tent(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return 4.0 * c * (1.0 - c)


def is_render_fail(row: Dict[str, Any], tol: float = 1e-4) -> bool:
    """True if r_learnability was force-zeroed despite blue_conf implying a
    non-zero tent — the worker render_success(=has_valid_mods)=False path. A
    fully independent signal from conf_source()."""
    rl = float(row.get("r_learnability", 0.0))
    c = float(row.get("blue_conf", 0.5))
    return rl <= 1e-9 and tent(c) > tol


def is_real_blue_row(row: Dict[str, Any]) -> bool:
    """A row where Blue actually scored a rendered image AND the score entered
    the learnability gradient: head-sourced conf AND not a render-failure.
    'ambiguous' conf is treated as NOT clean-head (conservative)."""
    return conf_source(row.get("blue_conf", 0.0)) == "head" and not is_render_fail(row)


# --------------------------------------------------------------------------- #
# small stats helpers (no scipy dependency required for the offline scripts)
# --------------------------------------------------------------------------- #
def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def std(xs: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def welch_t(a: List[float], b: List[float]) -> Tuple[float, float, float]:
    """Welch's t (unequal variance). Returns (t, df, two-sided p via normal
    approx fallback). p uses a t-survival if scipy is present, else normal."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan"), float("nan"), float("nan")
    ma, mb = mean(a), mean(b)
    va, vb = std(a) ** 2, std(b) ** 2
    se = math.sqrt(va / na + vb / nb)
    if se == 0:
        return float("nan"), float("nan"), float("nan")
    t = (ma - mb) / se
    df_num = (va / na + vb / nb) ** 2
    df_den = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    df = df_num / df_den if df_den > 0 else float("nan")
    try:
        from scipy import stats  # type: ignore
        p = 2.0 * stats.t.sf(abs(t), df)
    except Exception:
        # normal approximation
        p = 2.0 * 0.5 * math.erfc(abs(t) / math.sqrt(2))
    return t, df, p


def wilson_ci(k: int, n: int, z: float = 1.95996398454) -> Tuple[float, float, float]:
    """Wilson score 95% CI for a binomial proportion. Returns (phat, lo, hi)."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n)) / denom
    return phat, max(0.0, center - half), min(1.0, center + half)


def histogram(xs: List[float], edges: List[float]) -> List[int]:
    counts = [0] * (len(edges) - 1)
    for x in xs:
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            # last bin closed on the right
            if (lo <= x < hi) or (i == len(edges) - 2 and x == hi):
                counts[i] += 1
                break
    return counts


DEFAULT_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]


def selftest() -> None:
    """Sanity-check the detectors against hand-derived expectations."""
    # bf16 head values (off grid) -> head
    for v in (0.45703125, 0.96875, 0.99609375, 0.51171875, 0.12109375):
        assert conf_source(v) == "head", (v, conf_source(v))
    # keyword-grid non-bf16 -> fallback
    for v in (0.425, 0.45, 0.55, 0.575, 0.65, 0.70, 0.775, 0.80, 0.9):
        assert conf_source(v) == "fallback", (v, conf_source(v))
    # 0.75 = 0.3+0.5*0.9 AND bf16 -> ambiguous
    assert conf_source(0.75) == "ambiguous", conf_source(0.75)
    # tent identity on a known row: blue_conf 0.96875 -> r_learn 0.12109375
    assert abs(tent(0.96875) - 0.12109375) < 1e-6
    print("[_audit_common] selftest PASS")


if __name__ == "__main__":
    selftest()
    print("fallback grid size:", len(_FALLBACK_GRID))
    print("sample grid (sorted, <=0.8):",
          sorted(v for v in _FALLBACK_GRID if v <= 0.8)[:20])
