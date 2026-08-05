"""v16.5 — Cross-phase integration + regression tests.

Master-spec: docs/handoff/2026-05-16-v16-master-spec.html

This file is the integration glue between the v16.1–v16.4 unit suites and the
v15 regression surface.  Its job is NOT to re-test phase-local behaviour
(those each have their own dedicated file) but to assert that the FOUR phases
compose correctly end-to-end:

    v16.3 ground-truth derivation  →  v16.4 TrainerConfig weights  →
    v16.1 Blue reward formula      →  v16.2 Red anti-empty 6th dim

----------------------------------------------------------------------------
Coverage audit — master-spec §4 validation conditions
----------------------------------------------------------------------------

| Spec validation                                          | Covered by                                                       |
|----------------------------------------------------------|------------------------------------------------------------------|
| §4.1 — constant-prediction collapse breaker              | ``test_v16_breaks_blue_constant_prediction_collapse``            |
|                                                          | (tests/test_v16_asymmetric_reward.py)                            |
| §4.2 — Red empty-vs-single-vs-triple monotonic           | ``test_v16_red_empty_lt_single_lt_triple_monotonicity``          |
|                                                          | (tests/test_v16_asymmetric_reward.py)                            |
| §4.3 — training dynamics (Blue variety, Red empty <30%)  | NOT unit-testable; verified post-hoc by v16.6 30-epoch run       |

The §4.1 and §4.2 unit-level conditions are already locked in by v16.1 / v16.2.
The §4.3 dynamics block is a training-outcome predicate (e.g. "ep20-29 Red
empty-mods <30%") and is not amenable to a synchronous unit test — it is
asserted in v16.6 via the supplementary-analysis script.

----------------------------------------------------------------------------
What this file ADDS on top of v16.1-v16.4
----------------------------------------------------------------------------

1. ``test_end_to_end_v16_reward_pipeline``
   Red attack dict (with raw modifications) → trainer._build_blue_training_data
   (v16.3 ground-truth derivation) → compute_blue_reward with TrainerConfig
   defaults (v16.4 wiring) → reward ≈ master-spec §2.2 ceiling 1.25.

2. ``test_v16_vs_v15_reward_divergence_on_perfect_pred``
   Legacy α/β path vs v16 default path on the SAME perfect prediction:
   v15 caps at 1.0, v16 reaches 1.25.  Proves the four-component reward
   does cross the v15 ceiling for high-quality misleading detection.

3. ``test_empty_attack_valid_prediction_combo_reward``
   Red emits empty mods (worth r_mod_count=0.0) AND Blue correctly predicts
   "valid" (a tautology: an empty attack IS a valid chart by classifier
   semantics).  Blue gets ~1.0 — but the misleading-detection reward (1.25)
   is still strictly higher, so the asymmetric reward still favours
   real misleader detection even when Red is exploiting empty mods.

4. ``test_v16_dual_grpo_config_round_trip_through_workers``
   exp16 yaml → TrainerConfig → _build_blue_grpo_config / _build_red_grpo_config
   → all 7 v16 reward fields land in the worker-bound dicts with the
   master-spec values.  Anti-allowlist-drop assertion (see
   memory/feedback_allowlist_drop_antipattern.md).
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest
import yaml

from experiments.exp7_vl7b_adversarial import create_trainer_config
from src.training.blue_reward import (
    DEFAULT_CLASS_WEIGHT_MISLEADING,
    DEFAULT_CLASS_WEIGHT_VALID,
    DEFAULT_W_ASYM,
    DEFAULT_W_AUX,
    DEFAULT_W_BIN,
    DEFAULT_W_CAL,
    compute_blue_reward,
)
from src.training.lora_subprocess_worker_grpo_red import (
    DEFAULT_RED_MOD_COUNT_WEIGHT,
    _compute_mod_count_reward,
)
from src.training.trainer import AdversarialTrainer, TrainerConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXP16_YAML = (
    PROJECT_ROOT / "experiments" / "configs" / "exp16_dual_grpo_asymmetric.yaml"
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def integration_trainer(tmp_path) -> AdversarialTrainer:
    """AdversarialTrainer wired with v16 defaults and stub LoRA finetuners.

    Mirrors the v15 phase-3 fixture so v16.5 integration tests share the
    same construction surface as the unit suites we are integrating.
    """
    cfg = TrainerConfig(
        phase1_epochs=2,
        phase1_episodes_per_epoch=1,
        phase2_epochs=0,
        phase2_episodes_per_epoch=1,
        checkpoint_frequency=1,
        eval_frequency=1,
        output_dir=tmp_path / "outputs",
        checkpoint_dir=tmp_path / "checkpoints",
        log_dir=tmp_path / "logs",
        use_wandb=False,
        save_sample_charts=False,
        training_mode="dual_grpo",
        enable_lora_finetune=True,
        enable_red_lora_finetune=True,
        curriculum_use_fixed_mix=True,
    )
    trainer = AdversarialTrainer(config=cfg)
    trainer.red_lora_finetuner = MagicMock(name="red_lora_finetuner")
    trainer.red_lora_finetuner.coldstart_adapter_path = None
    trainer.blue_lora_finetuner = MagicMock(name="blue_lora_finetuner")
    trainer.blue_lora_finetuner.coldstart_adapter_path = None
    return trainer


@pytest.fixture
def attack_image(tmp_path) -> Path:
    """Tiny on-disk PNG so _build_blue_training_data finds a real path."""
    p = tmp_path / "rendered_attack.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n")
    return p


def _mod(field: str, value: Any = 50) -> Dict[str, Any]:
    return {"field": field, "value": value, "action": "set", "reason": "integration"}


# ---------------------------------------------------------------------------
# 1. End-to-end pipeline — v16.3 ground truth → v16.1 reward
# ---------------------------------------------------------------------------


def test_end_to_end_v16_reward_pipeline(integration_trainer, attack_image) -> None:
    """Red mod → v16.3 ground-truth → v16.1 reward at master-spec ceiling.

    Composes three phases:

      * v16.3 — trainer._build_blue_training_data re-classifies Red mods to
        ``ground_truth_misleader_types``.
      * v16.4 — TrainerConfig defaults supply the master-spec reward weights
        (0.30 / 0.30 / 0.25 / 0.15 / 2.0 / 1.0).
      * v16.1 — compute_blue_reward returns the §2.2 ceiling 1.25 for a
        perfect prediction on a single-type misleading sample.
    """
    red_attack = {
        "rendered_image_path": str(attack_image),
        "modifications": [_mod("y_axis.min_value", 50)],
        "completion_id": "ep0_g0_c0",
        "strategy_combo": ["truncated_axis"],
        "severity": 0.6,
    }
    blue_data = integration_trainer._build_blue_training_data([red_attack], epoch=0)
    assert len(blue_data) == 1
    gt = blue_data[0]
    assert gt["ground_truth_label"] == "misleading"
    assert "truncated_axis" in gt["ground_truth_misleader_types"]

    # Perfect Blue prediction on a single-type misleading chart.
    perfect_pred = {
        "is_misleading": True,
        "confidence": 1.0,
        "main_issues": ["truncated_axis"],
    }
    # Use the trainer's actual config weights (which v16.4 wires from yaml).
    tc = integration_trainer.config
    reward, components = compute_blue_reward(
        perfect_pred,
        gt,
        w_cal=tc.blue_reward_w_cal,
        w_bin=tc.blue_reward_w_bin,
        w_asym=tc.blue_reward_w_asym,
        w_aux=tc.blue_reward_w_aux,
        class_weight_misleading=tc.blue_reward_class_weight_misleading,
        class_weight_valid=tc.blue_reward_class_weight_valid,
    )

    # Master-spec §2.2 ceiling: 0.30*1 + 0.30*1 + 0.25*2*1 + 0.15*1 = 1.25
    assert math.isclose(
        reward, 1.25, abs_tol=1e-9
    ), f"end-to-end v16 reward should hit master-spec ceiling 1.25, got {reward}"
    assert components["class_weight_used"] == 2.0
    assert components["main_issues_hit_rate"] == 1.0


# ---------------------------------------------------------------------------
# 2. v15 ↔ v16 divergence on the same perfect prediction
# ---------------------------------------------------------------------------


def test_v16_vs_v15_reward_divergence_on_perfect_pred() -> None:
    """Same prediction + same gt → v16 > v15, and v16 crosses v15 ceiling.

    v15 2-component reward caps at 1.0 (α*(1-Brier) + β*I[correct] with
    α+β=1.0).  v16 4-component reward reaches 1.25 for the same prediction
    via the asymmetric class_weight=2.0 multiplier.  This is the load-bearing
    invariant the master-spec calls out as breaking the v15 0.5-mean attractor.
    """
    pred = {
        "is_misleading": True,
        "confidence": 0.9,
        "main_issues": ["truncated_axis"],
    }
    gt = {
        "ground_truth_label": "misleading",
        "ground_truth_misleader_types": ["truncated_axis"],
    }

    # v15 legacy path — alpha/beta opt-in triggers the 2-component formula.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        r_v15, c_v15 = compute_blue_reward(pred, gt, alpha=0.6, beta=0.4)

    # v16 default path — no alpha/beta → 4-component formula.
    r_v16, c_v16 = compute_blue_reward(pred, gt)

    # v15 numerics: brier=(0.9-1)^2=0.01, r_cal=0.99, r_class=1
    # → 0.6*0.99 + 0.4*1 = 1.194? No: 0.594 + 0.4 = 0.994
    assert math.isclose(
        r_v15, 0.994, abs_tol=1e-9
    ), f"v15 reward should be 0.994, got {r_v15}"

    # v16 numerics: 0.30*0.99 + 0.30*1 + 0.25*2*1 + 0.15*1
    # = 0.297 + 0.30 + 0.50 + 0.15 = 1.247
    assert math.isclose(
        r_v16, 1.247, abs_tol=1e-9
    ), f"v16 reward should be 1.247, got {r_v16}"

    # The structural claim: v16 strictly exceeds v15 ceiling for perfect
    # misleading detection.
    assert r_v16 > r_v15
    assert r_v16 > 1.0
    assert r_v15 <= 1.0

    # Components dict invariants: v15 legacy zeroes v16-only fields, v16 fills them.
    assert c_v15["r_asymmetric"] == 0.0
    assert c_v15["main_issues_hit_rate"] is None
    assert c_v16["r_asymmetric"] == 2.0  # class_weight 2.0 * r_class 1.0
    assert c_v16["main_issues_hit_rate"] == 1.0


# ---------------------------------------------------------------------------
# 3. Anti-empty + asymmetric combo — Red empty + Blue valid
# ---------------------------------------------------------------------------


def test_empty_attack_valid_prediction_combo_reward() -> None:
    """Red empty-mod exploit: still penalised, even when Blue answers correctly.

    The v15 failure mode was Red emits ``modifications=[]`` (no real attack)
    AND Blue predicts ``is_misleading=False`` (constant predictor) — both
    looked rewarded.  In v16:

      * Red gets r_mod_count = 0.0 (anti-empty penalty kicks in).
      * Blue gets ~1.0 (correct identification of a valid chart) — but
        misleading-correct still scores 1.25, so the asymmetric reward
        favours real misleader detection over correctly identifying
        already-valid samples.
    """
    # --- Red side: empty modifications zero out the 6th-dim reward ---
    red_r = _compute_mod_count_reward([])
    assert red_r == 0.0

    # --- Blue side: predict "valid" on a (semantically) valid chart ---
    # Empty mods → no misleader signature → label "valid" per v16.3 logic.
    gt_valid = {"ground_truth_label": "valid", "ground_truth_misleader_types": []}
    pred_valid = {"is_misleading": False, "confidence": 0.0, "main_issues": []}
    r_blue_valid, c_blue_valid = compute_blue_reward(pred_valid, gt_valid)

    # 0.30*1 + 0.30*1 + 0.25*1*1 + 0.15*1 = 1.00
    assert math.isclose(
        r_blue_valid, 1.00, abs_tol=1e-9
    ), f"perfect valid-call should score 1.00, got {r_blue_valid}"
    assert c_blue_valid["class_weight_used"] == DEFAULT_CLASS_WEIGHT_VALID  # 1.0

    # --- Compare to misleading-correct: must be strictly higher ---
    gt_mis = {
        "ground_truth_label": "misleading",
        "ground_truth_misleader_types": ["truncated_axis"],
    }
    pred_mis = {
        "is_misleading": True,
        "confidence": 0.9,
        "main_issues": ["truncated_axis"],
    }
    r_blue_mis, c_blue_mis = compute_blue_reward(pred_mis, gt_mis)

    assert c_blue_mis["class_weight_used"] == DEFAULT_CLASS_WEIGHT_MISLEADING  # 2.0
    assert r_blue_mis > r_blue_valid, (
        f"Blue should be rewarded MORE for detecting real misleaders "
        f"({r_blue_mis}) than for correctly identifying valid charts "
        f"({r_blue_valid}) — this is the asymmetric break of the v15 attractor"
    )
    # The gap is exactly w_asym * (class_w_mis - class_w_valid) - calibration_loss
    # = 0.25 * (2.0 - 1.0) - 0.30 * 0.01 = 0.25 - 0.003 = 0.247.
    assert math.isclose(r_blue_mis - r_blue_valid, 0.247, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# 4. exp16 yaml round-trip through worker-bound dicts
# ---------------------------------------------------------------------------


def test_v16_dual_grpo_config_round_trip_through_workers(tmp_path) -> None:
    """exp16 yaml → TrainerConfig → _build_*_grpo_config → worker dicts.

    The dicts returned by ``_build_blue_grpo_config`` and
    ``_build_red_grpo_config`` are merged verbatim into the JSON params
    sent to the subprocess workers (memory/feedback_allowlist_drop_antipattern.md).
    Every v16 reward field must appear in those dicts with the value the yaml
    carries.

    This integration test exercises BOTH yaml-loading (v16.4 wiring) AND
    config→worker bridging (also v16.4) in one shot.
    """
    assert EXP16_YAML.exists(), f"missing v16 yaml: {EXP16_YAML}"
    with open(EXP16_YAML) as f:
        raw = yaml.safe_load(f)
    tc = create_trainer_config(raw, seed=42)

    # Build a minimal trainer that uses the exp16-derived config so the
    # worker-bound builders read from a faithful end-to-end config object.
    tc.output_dir = tmp_path / "outputs"
    tc.checkpoint_dir = tmp_path / "checkpoints"
    tc.log_dir = tmp_path / "logs"
    tc.use_wandb = False
    tc.save_sample_charts = False
    trainer = AdversarialTrainer(config=tc)

    bc = trainer._build_blue_grpo_config()
    rc = trainer._build_red_grpo_config()

    # Master-spec §2.2 locked values land in Blue worker params dict
    assert bc["blue_reward_w_cal"] == 0.30
    assert bc["blue_reward_w_bin"] == 0.30
    assert bc["blue_reward_w_asym"] == 0.25
    assert bc["blue_reward_w_aux"] == 0.15
    assert bc["blue_reward_class_weight_misleading"] == 2.0
    assert bc["blue_reward_class_weight_valid"] == 1.0

    # Master-spec §2.4 locked value lands in Red worker params dict
    assert rc["red_mod_count_weight"] == DEFAULT_RED_MOD_COUNT_WEIGHT  # 0.15


# ---------------------------------------------------------------------------
# 5. Module-level sanity — v16 defaults are master-spec values
# ---------------------------------------------------------------------------


def test_v16_module_level_defaults_match_master_spec() -> None:
    """Module-level constants exported by v16.1 / v16.2 = master-spec values.

    A defensive check against accidental tuning of the locked weights — if
    a future commit relaxes any of these, this test fires before the 30-epoch
    run wastes GPU time.
    """
    assert DEFAULT_W_CAL == 0.30
    assert DEFAULT_W_BIN == 0.30
    assert DEFAULT_W_ASYM == 0.25
    assert DEFAULT_W_AUX == 0.15
    assert DEFAULT_CLASS_WEIGHT_MISLEADING == 2.0
    assert DEFAULT_CLASS_WEIGHT_VALID == 1.0
    assert DEFAULT_RED_MOD_COUNT_WEIGHT == 0.15
