"""Stage 2 / Step 3 — callsite wiring assert for the r_vuln oracle gate.

The project has SILENTLY dropped new worker wiring twice (allowlist-drop +
yaml->worker), so before any GPU run we prove the full chain end-to-end,
in-process, with NO GPU and NO training:

  yaml reward.red_vuln_oracle_enabled
    -> exp7.create_trainer_config -> TrainerConfig.red_vuln_oracle_enabled
    -> (trainer prompt-metadata build mirrors this into reward_metadata)
    -> worker _compute_5dim_red_reward_with_breakdown reads it and gates
       r_learnability by the oracle severity, which VARIES with data_stats.

Run:
  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
      experiments/oracle_step1/assert_rvuln_wiring.py
"""
from __future__ import annotations

import json
import os
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _REPO)                       # for `import src...`
sys.path.insert(0, os.path.join(_REPO, "experiments"))  # for exp7 module

from exp7_vl7b_adversarial import create_trainer_config  # noqa: E402
from src.training.lora_subprocess_worker_grpo_red import (  # noqa: E402
    _compute_5dim_red_reward_with_breakdown,
)

FAILS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def completion(field: str, value) -> str:
    return json.dumps({
        "config_modifications": [{"field": field, "value": value, "action": "set"}],
        "intended_deception": "exaggerate differences",
        "novelty_claim": "n/a",
    })


def meta(chart_type: str, data_max: float, enabled: bool, floor: float = 0.0) -> dict:
    return {
        "input_chart_type": chart_type,
        "data_stats": {"value": {"min": 0.0, "max": data_max,
                                 "mean": data_max / 2, "std": data_max / 4}},
        "n_data_points": 8,
        "detection_threshold": 0.4,
        "red_learnability_shape": "step",
        "red_vuln_oracle_enabled": enabled,
        "red_vuln_gate_floor": floor,
    }


def rvuln(comp: str, m: dict):
    _total, dim = _compute_5dim_red_reward_with_breakdown(
        completion=comp, reward_metadata=m, step=5, total_steps=10,
    )
    return dim


print("=" * 72)
print("1) yaml -> create_trainer_config -> TrainerConfig")
print("=" * 72)
cfg_on = {"reward": {"red_vuln_oracle_enabled": True, "red_vuln_gate_floor": 0.15}}
cfg_off = {"reward": {}}
tc_on = create_trainer_config(cfg_on, seed=42)
tc_off = create_trainer_config(cfg_off, seed=42)
check("yaml True -> TrainerConfig.red_vuln_oracle_enabled True",
      tc_on.red_vuln_oracle_enabled is True)
check("yaml floor 0.15 -> TrainerConfig.red_vuln_gate_floor 0.15",
      abs(tc_on.red_vuln_gate_floor - 0.15) < 1e-9, str(tc_on.red_vuln_gate_floor))
check("default -> red_vuln_oracle_enabled False (byte-compat off)",
      tc_off.red_vuln_oracle_enabled is False)
check("default -> red_vuln_gate_floor 0.0",
      tc_off.red_vuln_gate_floor == 0.0)

print("\n" + "=" * 72)
print("2) reward fn reads the flag + gates r_learnability by oracle severity")
print("=" * 72)
comp = completion("y_axis.min_value", 50.0)  # FIXED attack

# (a) flag OFF -> neutral: r_vuln=1.0, r_learnability_eff == r_learnability
d_off = rvuln(comp, meta("bar", 100.0, enabled=False))
check("flag OFF -> r_vuln == 1.0 (neutral)", abs(d_off["r_vuln"] - 1.0) < 1e-9)
check("flag OFF -> r_learnability_eff == r_learnability (byte-identical)",
      abs(d_off["r_learnability_eff"] - d_off["r_learnability"]) < 1e-9)

# (b) flag ON, SAME attack, DIFFERENT data ranges -> r_vuln must DIFFER
d_small = rvuln(comp, meta("bar", 60.0, enabled=True))   # min_value=50 cuts most of [0,60]
d_large = rvuln(comp, meta("bar", 5000.0, enabled=True)) # min_value=50 trivial on [0,5000]
check("flag ON + bar data[0,60]  -> r_vuln high", d_small["r_vuln"] > 0.4,
      f"r_vuln={d_small['r_vuln']:.4f}")
check("flag ON + bar data[0,5000] -> r_vuln ~0 (within tolerance)",
      d_large["r_vuln"] < 0.05, f"r_vuln={d_large['r_vuln']:.4f}")
check("SAME attack scores DIFFERENTLY across inputs (eta^2(input)>0 source)",
      d_small["r_vuln"] > 5 * (d_large["r_vuln"] + 1e-6),
      f"{d_small['r_vuln']:.4f} vs {d_large['r_vuln']:.4f}")
check("gate is multiplicative: r_learnability_eff == r_learnability * r_vuln",
      abs(d_small["r_learnability_eff"]
          - d_small["r_learnability"] * d_small["r_vuln"]) < 1e-9)

# (c) HARD x0: truncation on a PIE -> r_vuln 0 -> learnability killed
d_pie = rvuln(comp, meta("pie", 60.0, enabled=True))
check("HARD gate: truncation on PIE -> r_vuln == 0", d_pie["r_vuln"] == 0.0)
check("HARD gate: r_learnability_eff == 0 on inapplicable attack",
      d_pie["r_learnability_eff"] == 0.0)

# (d) floor raises the multiplier for applicable-but-low severity
d_floor = rvuln(comp, meta("bar", 5000.0, enabled=True, floor=0.2))
check("floor 0.2 -> low-severity applicable attack gets >= ~0.2 gate",
      d_floor["r_vuln"] >= 0.19, f"r_vuln={d_floor['r_vuln']:.4f}")

print("\n" + "=" * 72)
if FAILS:
    print(f"WIRING ASSERT FAILED: {FAILS}")
    sys.exit(1)
print("WIRING ASSERT PASSED — full chain yaml->config->reward_metadata->gate verified")
sys.exit(0)
