"""v18.1 wiring tests — yaml/config → trainer params → worker → result schema.

Verifies the v18 flag plumbing without spinning up TRL / unsloth:
    - TrainerConfig defaults preserve v17/v16/v15 behaviour (all flags off)
    - _build_red_grpo_config emits the v18 keys with correct types
    - _build_blue_grpo_config emits the v18 keys with correct types
    - extract_v18_diagnostics returns empty dict for vanilla trainer
    - extract_v18_diagnostics maps NGRPOTrainer diag → schema kwargs
    - GRPOWorkerResult round-trips v18 fields via to_dict / from_dict
"""

from __future__ import annotations

from src.training.grpo_result_schema import GRPOWorkerResult
from src.training.lora_subprocess_worker_grpo_common import (
    extract_v18_diagnostics,
)
from src.training.trainer import AdversarialTrainer, TrainerConfig

# ---------------------------------------------------------------------------
# TrainerConfig defaults
# ---------------------------------------------------------------------------


def test_trainer_config_v18_flags_default_disabled():
    """All v18 fields default to disabled / safe values."""
    cfg = TrainerConfig()
    assert cfg.use_ngrpo is False
    assert cfg.use_spiral_rae is False
    assert cfg.ngrpo_r_max == 1.0
    assert cfg.rae_alpha == 0.9
    assert cfg.rae_baseline_path == ""


# ---------------------------------------------------------------------------
# _build_*_grpo_config emits v18 keys
# ---------------------------------------------------------------------------


def _make_trainer_with_v18(use_ngrpo: bool = True, use_spiral_rae: bool = True):
    """Create an AdversarialTrainer with v18 flags ON, no agents (light)."""
    cfg = TrainerConfig()
    cfg.use_ngrpo = use_ngrpo
    cfg.ngrpo_r_max = 1.25
    cfg.use_spiral_rae = use_spiral_rae
    cfg.rae_alpha = 0.85
    cfg.rae_baseline_path = "/tmp/test_baselines.json"
    # Build a trainer skeleton without instantiating agents — _build_*_grpo_config
    # only reads self.config.
    trainer = AdversarialTrainer.__new__(AdversarialTrainer)
    trainer.config = cfg
    return trainer


def test_build_red_grpo_config_emits_v18_keys():
    trainer = _make_trainer_with_v18(use_ngrpo=True, use_spiral_rae=True)
    d = trainer._build_red_grpo_config()
    assert d["use_ngrpo"] is True
    assert d["ngrpo_r_max"] == 1.25
    assert d["use_spiral_rae"] is True
    assert d["rae_alpha"] == 0.85
    assert d["rae_baseline_path"] == "/tmp/test_baselines.json"


def test_build_blue_grpo_config_emits_v18_keys():
    trainer = _make_trainer_with_v18(use_ngrpo=True, use_spiral_rae=True)
    d = trainer._build_blue_grpo_config()
    assert d["use_ngrpo"] is True
    assert d["ngrpo_r_max"] == 1.25
    assert d["use_spiral_rae"] is True
    assert d["rae_alpha"] == 0.85
    assert d["rae_baseline_path"] == "/tmp/test_baselines.json"


def test_build_red_grpo_config_v18_disabled_by_default():
    cfg = TrainerConfig()
    trainer = AdversarialTrainer.__new__(AdversarialTrainer)
    trainer.config = cfg
    d = trainer._build_red_grpo_config()
    assert d["use_ngrpo"] is False
    assert d["use_spiral_rae"] is False
    assert d["rae_baseline_path"] == ""


# ---------------------------------------------------------------------------
# extract_v18_diagnostics
# ---------------------------------------------------------------------------


class _VanillaTrainerStub:
    """No get_v18_diagnostics method → extractor returns empty dict."""

    pass


class _NGRPOTrainerStub:
    """Stand-in mimicking NGRPOTrainer.get_v18_diagnostics return shape."""

    def get_v18_diagnostics(self):
        return {
            "use_ngrpo": True,
            "use_spiral_rae": True,
            "ngrpo_r_max": 1.3,
            "rae_alpha": 0.9,
            "role_id": "blue",
            "rae_baseline_initial": 0.0,
            "rae_baseline_final": 0.42,
            "rae_n_updates": 5,
            "n_advantage_recomputes": 5,
            "advantage_sum_negative_groups": 4,
            "last_mode": "ngrpo+rae",
            "last_advantage_sum": -2.1,
            "last_advantage_std": 0.7,
        }


def test_extract_v18_diagnostics_vanilla_returns_empty():
    assert extract_v18_diagnostics(_VanillaTrainerStub(), role="red") == {}


def test_extract_v18_diagnostics_ngrpo_returns_schema_kwargs():
    out = extract_v18_diagnostics(_NGRPOTrainerStub(), role="blue")
    assert out["use_ngrpo"] is True
    assert out["use_spiral_rae"] is True
    assert out["rae_role_id"] == "blue"
    assert out["rae_baseline_final"] == 0.42
    assert out["rae_n_updates"] == 5
    assert out["ngrpo_n_advantage_recomputes"] == 5
    assert out["ngrpo_advantage_sum_negative_groups"] == 4
    assert out["ngrpo_last_advantage_mode"] == "ngrpo+rae"


def test_extract_v18_diagnostics_rae_role_id_none_when_rae_off():
    class RAEOffStub:
        def get_v18_diagnostics(self):
            return {
                "use_ngrpo": True,
                "use_spiral_rae": False,  # RAE off
                "rae_baseline_final": 0.0,
                "rae_n_updates": 0,
            }

    out = extract_v18_diagnostics(RAEOffStub(), role="red")
    assert out["rae_role_id"] is None  # not "red" because RAE disabled


def test_extract_v18_diagnostics_swallows_exceptions():
    class BrokenStub:
        def get_v18_diagnostics(self):
            raise RuntimeError("simulated failure")

    # Should not propagate — degrade gracefully to empty dict.
    assert extract_v18_diagnostics(BrokenStub(), role="red") == {}


# ---------------------------------------------------------------------------
# Schema round-trip
# ---------------------------------------------------------------------------


def test_schema_roundtrip_preserves_v18_fields():
    res = GRPOWorkerResult(
        success=True,
        use_ngrpo=True,
        use_spiral_rae=True,
        ngrpo_r_max=1.3,
        rae_alpha=0.9,
        rae_role_id="blue",
        rae_baseline_initial=0.1,
        rae_baseline_final=0.42,
        rae_n_updates=5,
        ngrpo_n_advantage_recomputes=5,
        ngrpo_advantage_sum_negative_groups=4,
        ngrpo_last_advantage_mode="ngrpo+rae",
        ngrpo_last_advantage_sum=-2.1,
        ngrpo_last_advantage_std=0.7,
    )
    d = res.to_dict()
    res2 = GRPOWorkerResult.from_dict(d)
    assert res2.use_ngrpo is True
    assert res2.use_spiral_rae is True
    assert res2.ngrpo_r_max == 1.3
    assert res2.rae_role_id == "blue"
    assert res2.rae_baseline_final == 0.42
    assert res2.rae_n_updates == 5
    assert res2.ngrpo_advantage_sum_negative_groups == 4
    assert res2.ngrpo_last_advantage_mode == "ngrpo+rae"


def test_schema_v18_fields_default_disabled():
    """A bare GRPOWorkerResult has all v18 fields at safe defaults."""
    res = GRPOWorkerResult(success=True)
    assert res.use_ngrpo is False
    assert res.use_spiral_rae is False
    assert res.rae_role_id is None
    assert res.rae_baseline_initial == 0.0
    assert res.rae_baseline_final == 0.0
    assert res.rae_n_updates == 0
    assert res.ngrpo_last_advantage_mode is None
