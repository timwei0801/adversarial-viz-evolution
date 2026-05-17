"""v16.4 — End-to-end wiring of v16 reward params.

Master-spec: docs/handoff/2026-05-16-v16-master-spec.html §3 (改動清單)
and §6 (yaml template).

These tests assert the full chain:

    yaml (reward:) → exp7.create_trainer_config → TrainerConfig fields →
    trainer._build_red_grpo_config / _build_blue_grpo_config → dicts that
    are merged verbatim into the worker params JSON

Three properties verified:

1. exp16 yaml loads cleanly and propagates all 7 v16 fields with the
   master-spec LOCKED defaults (0.30 / 0.30 / 0.25 / 0.15 / 2.0 / 1.0 +
   red_mod_count_weight=0.15).
2. v15 yaml (which has no v16 keys) still loads — and the TrainerConfig
   dataclass defaults supply the v16 master-spec values.  This is the
   spec'd backward-compat path (v15 yaml → v16 reward behaviour).
3. _build_blue_grpo_config and _build_red_grpo_config round-trip the v16
   fields into the worker-bound dict (anti allowlist-drop assertion).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from experiments.exp7_vl7b_adversarial import create_trainer_config
from src.training.trainer import AdversarialTrainer, TrainerConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXP15_YAML = PROJECT_ROOT / "experiments" / "configs" / "exp15_dual_grpo.yaml"
EXP16_YAML = (
    PROJECT_ROOT / "experiments" / "configs" / "exp16_dual_grpo_asymmetric.yaml"
)


# ---------------------------------------------------------------------------
# Yaml → TrainerConfig
# ---------------------------------------------------------------------------


def test_v16_yaml_wires_all_reward_fields() -> None:
    """exp16 yaml carries every v16 reward field; each routes to its
    matching TrainerConfig attribute with the master-spec value.
    """
    assert EXP16_YAML.exists(), f"missing v16 yaml: {EXP16_YAML}"
    with open(EXP16_YAML) as f:
        cfg = yaml.safe_load(f)

    tc = create_trainer_config(cfg, seed=42)

    # v16 Blue 4-component weights — master-spec §2.2 LOCKED defaults
    assert tc.blue_reward_w_cal == 0.30
    assert tc.blue_reward_w_bin == 0.30
    assert tc.blue_reward_w_asym == 0.25
    assert tc.blue_reward_w_aux == 0.15
    assert tc.blue_reward_class_weight_misleading == 2.0
    assert tc.blue_reward_class_weight_valid == 1.0

    # v16 Red anti-empty 6th dim
    assert tc.red_mod_count_weight == 0.15

    # dual_grpo mode preserved from exp15 base
    assert tc.training_mode == "dual_grpo"


def test_v15_yaml_v16_defaults_apply() -> None:
    """v15 yaml lacks the v16 reward keys → TrainerConfig defaults
    (which are master-spec values) must kick in.  This is the spec'd
    backward-compat path: running v15 yaml on v16 code subtly switches
    Blue reward to v16 behaviour, by design.
    """
    assert EXP15_YAML.exists(), f"missing v15 yaml: {EXP15_YAML}"
    with open(EXP15_YAML) as f:
        cfg = yaml.safe_load(f)

    tc = create_trainer_config(cfg, seed=42)

    # v15 yaml has no v16 keys; defaults must equal master-spec values
    assert tc.blue_reward_w_cal == 0.30
    assert tc.blue_reward_w_bin == 0.30
    assert tc.blue_reward_w_asym == 0.25
    assert tc.blue_reward_w_aux == 0.15
    assert tc.blue_reward_class_weight_misleading == 2.0
    assert tc.blue_reward_class_weight_valid == 1.0
    assert tc.red_mod_count_weight == 0.15

    # dual_grpo carries through
    assert tc.training_mode == "dual_grpo"


# ---------------------------------------------------------------------------
# TrainerConfig → _build_*_grpo_config dicts (worker-bound)
# ---------------------------------------------------------------------------


@pytest.fixture
def v16_trainer(tmp_path) -> AdversarialTrainer:
    """Bare-minimum AdversarialTrainer driven by a default TrainerConfig.

    No mocks needed — _build_red_grpo_config / _build_blue_grpo_config
    are pure functions over self.config and never touch I/O.
    """
    cfg = TrainerConfig(
        phase1_epochs=1,
        phase1_episodes_per_epoch=1,
        phase2_epochs=0,
        phase2_episodes_per_epoch=1,
        output_dir=tmp_path / "outputs",
        checkpoint_dir=tmp_path / "checkpoints",
        log_dir=tmp_path / "logs",
        use_wandb=False,
        save_sample_charts=False,
        training_mode="dual_grpo",
    )
    return AdversarialTrainer(config=cfg)


def test_build_blue_grpo_config_carries_v16_weights(v16_trainer) -> None:
    """Anti allowlist-drop: every v16 Blue weight must appear in the
    dict returned by _build_blue_grpo_config (the dict that's
    verbatim-merged into the worker params JSON by train_grpo_blue).
    """
    # Override one weight to confirm the dict reads from the config (not
    # from a hardcoded constant).
    v16_trainer.config.blue_reward_w_asym = 0.42  # non-default sentinel

    bc = v16_trainer._build_blue_grpo_config()

    for k in (
        "blue_reward_w_cal",
        "blue_reward_w_bin",
        "blue_reward_w_asym",
        "blue_reward_w_aux",
        "blue_reward_class_weight_misleading",
        "blue_reward_class_weight_valid",
    ):
        assert k in bc, f"missing v16 key {k!r} from _build_blue_grpo_config"

    # Sentinel round-trips
    assert bc["blue_reward_w_asym"] == 0.42
    # Defaults still master-spec where untouched
    assert bc["blue_reward_w_cal"] == 0.30
    assert bc["blue_reward_class_weight_misleading"] == 2.0

    # Legacy v15 weights also present for inspectability
    assert "blue_grpo_reward_alpha" in bc
    assert "blue_grpo_reward_beta" in bc


def test_build_red_grpo_config_carries_red_mod_count_weight(v16_trainer) -> None:
    """Red anti-empty: _build_red_grpo_config dict must include
    red_mod_count_weight so the Red worker can read it via params.get(...).
    """
    v16_trainer.config.red_mod_count_weight = 0.07  # non-default sentinel
    rc = v16_trainer._build_red_grpo_config()

    assert "red_mod_count_weight" in rc, (
        "missing red_mod_count_weight from _build_red_grpo_config"
    )
    assert rc["red_mod_count_weight"] == 0.07


# ---------------------------------------------------------------------------
# TrainerConfig defaults (sanity for new fields)
# ---------------------------------------------------------------------------


def test_trainer_config_defaults_match_master_spec() -> None:
    """A bare ``TrainerConfig()`` must materialise the master-spec LOCKED
    values for all 7 new v16 fields — guards against accidental tuning.
    """
    tc = TrainerConfig()

    assert tc.blue_reward_w_cal == 0.30
    assert tc.blue_reward_w_bin == 0.30
    assert tc.blue_reward_w_asym == 0.25
    assert tc.blue_reward_w_aux == 0.15
    assert tc.blue_reward_class_weight_misleading == 2.0
    assert tc.blue_reward_class_weight_valid == 1.0
    assert tc.red_mod_count_weight == 0.15
