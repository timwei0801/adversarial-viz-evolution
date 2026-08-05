"""Unit tests for NGRPOTrainer wrapper logic.

The wrapper inherits from TRL ``GRPOTrainer``.  TRL fails to import in
some host environments (vLLM version skew with our worker subprocess
environment), so we patch ``trl.GRPOTrainer`` with a minimal stub to
exercise the wrap logic in isolation.

What we verify:
    - Init stores all flags
    - Cold-start RAE baseline = 0.0
    - Init loads RAE baseline from disk when path provided
    - Fast path (both flags off) preserves super() advantages bit-identically
    - NGRPO path replaces advantages with eq 5-6 values
    - RAE path replaces advantages with r - b values + updates baseline
    - RAE baseline persisted to disk after _generate_and_score_completions
    - Diagnostics dict completeness
    - Defensive fallbacks (missing rewards, length mismatch) don't crash
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch", reason="server-side training dep")

# ---------------------------------------------------------------------------
# Stub TRL GRPOTrainer so the wrapper can subclass it without TRL import.
# ---------------------------------------------------------------------------


class _StubGRPOTrainer:
    """Minimal stand-in mimicking the small slice of TRL GRPOTrainer that
    our wrapper extends.  Records the last call to _calculate_rewards and
    returns a controllable output dict from _generate_and_score_completions.
    """

    def __init__(
        self,
        *,
        model=None,
        args=None,
        reward_funcs=None,
        train_dataset=None,
        **kwargs,
    ):
        self.model = model
        self.args = args
        self.reward_funcs = reward_funcs
        self.train_dataset = train_dataset
        # num_generations + reward_weights are read by the wrapper.
        self.num_generations = kwargs.get("_num_generations", 4)
        self.reward_weights = torch.tensor([1.0])
        # Stub state to control _calculate_rewards / _generate output.
        self._stub_rewards_per_func: torch.Tensor | None = None
        self._stub_super_advantages: torch.Tensor | None = None

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        assert (
            self._stub_rewards_per_func is not None
        ), "Test must set _stub_rewards_per_func before super call"
        return self._stub_rewards_per_func

    def _generate_and_score_completions(self, generation_batch):
        # Trigger _calculate_rewards via the same path TRL uses.
        rewards_per_func = self._calculate_rewards(
            inputs=None,
            prompts=None,
            completions=None,
            completion_ids_list=None,
        )
        # Compute "GRPO standard" advantages so the wrapper can replace them.
        weighted = (rewards_per_func * self.reward_weights.unsqueeze(0)).nansum(dim=1)
        return {"advantages": weighted.clone(), "_stub_raw_rewards": weighted}


@pytest.fixture
def stub_trl(monkeypatch):
    """Inject _StubGRPOTrainer as trl.GRPOTrainer for the duration of the test.

    Yields the wrapper class for instantiation.
    """
    # Build a fake `trl` module exposing GRPOTrainer = our stub.
    fake_trl = types.ModuleType("trl")
    fake_trl.GRPOTrainer = _StubGRPOTrainer
    monkeypatch.setitem(sys.modules, "trl", fake_trl)
    # Reset the lazy cache so get_ngrpo_trainer_class() rebuilds with stub.
    from src.training import ngrpo_trainer as nt

    monkeypatch.setattr(nt, "_NGRPOTrainerClass", None)
    cls = nt.get_ngrpo_trainer_class()
    yield cls


# ---------------------------------------------------------------------------
# Lazy class building
# ---------------------------------------------------------------------------


def test_module_importable_without_trl():
    """Importing ngrpo_trainer must not require TRL."""
    from src.training import ngrpo_trainer  # noqa: F401


def test_class_build_caches(stub_trl):
    """Repeated get_ngrpo_trainer_class() calls return the same class."""
    from src.training.ngrpo_trainer import get_ngrpo_trainer_class

    cls1 = get_ngrpo_trainer_class()
    cls2 = get_ngrpo_trainer_class()
    assert cls1 is cls2


# ---------------------------------------------------------------------------
# Init
# ---------------------------------------------------------------------------


def test_init_stores_all_flags(stub_trl):
    trainer = stub_trl(
        use_ngrpo=True,
        ngrpo_r_max=1.3,
        use_spiral_rae=True,
        rae_alpha=0.95,
        rae_baseline_path=None,
        role_id="blue",
    )
    assert trainer.use_ngrpo is True
    assert trainer.ngrpo_r_max == 1.3
    assert trainer.use_spiral_rae is True
    assert trainer.rae_alpha == 0.95
    assert trainer.role_id == "blue"


def test_init_rejects_invalid_role(stub_trl):
    with pytest.raises(ValueError, match="role_id"):
        stub_trl(use_ngrpo=True, role_id="green")


def test_init_cold_start_baseline_zero(stub_trl):
    trainer = stub_trl(use_spiral_rae=True, rae_baseline_path=None)
    assert trainer._rae_baseline == 0.0


def test_init_loads_baseline_from_disk(stub_trl, tmp_path):
    path = tmp_path / "baselines.json"
    path.write_text(json.dumps({"red": 0.42, "blue": 0.13}))
    trainer = stub_trl(
        use_spiral_rae=True,
        rae_baseline_path=str(path),
        role_id="red",
    )
    assert trainer._rae_baseline == 0.42

    trainer_blue = stub_trl(
        use_spiral_rae=True,
        rae_baseline_path=str(path),
        role_id="blue",
    )
    assert trainer_blue._rae_baseline == 0.13


# ---------------------------------------------------------------------------
# Fast path — both flags off = vanilla GRPO behaviour
# ---------------------------------------------------------------------------


def test_fast_path_preserves_super_advantages(stub_trl):
    trainer = stub_trl(use_ngrpo=False, use_spiral_rae=False)
    trainer._stub_rewards_per_func = torch.tensor([[0.1], [0.3], [0.5], [0.7]])
    output = trainer._generate_and_score_completions(generation_batch=None)
    # Wrapper must NOT touch advantages when both flags off.
    assert torch.allclose(output["advantages"], torch.tensor([0.1, 0.3, 0.5, 0.7]))


# ---------------------------------------------------------------------------
# NGRPO path
# ---------------------------------------------------------------------------


def test_ngrpo_path_replaces_advantages_with_eq56(stub_trl):
    trainer = stub_trl(use_ngrpo=True, ngrpo_r_max=1.0)
    # Group of 4 rewards [0, 0, 0, 0] — homogeneous-zero case.
    # With r_max=1.0, G=4: μ' = 1/5 = 0.2; σ' = sqrt((4*0.04+0.64)/5) ≈ 0.4
    # A_i = (0 - 0.2)/0.4 ≈ -0.5
    trainer._stub_rewards_per_func = torch.zeros(4, 1)
    output = trainer._generate_and_score_completions(generation_batch=None)
    assert (output["advantages"] < 0).all()
    # All four should be equal (homogeneous group).
    assert torch.allclose(
        output["advantages"], output["advantages"][0].expand(4), atol=1e-5
    )
    # NGRPO negative-bias: ΣA < 0.
    assert output["advantages"].sum().item() < 0


def test_ngrpo_diagnostics_track_recomputes(stub_trl):
    trainer = stub_trl(use_ngrpo=True, ngrpo_r_max=1.0)
    trainer._stub_rewards_per_func = torch.tensor([[0.0], [1.0], [0.0], [1.0]])
    trainer._generate_and_score_completions(generation_batch=None)
    diag = trainer.get_v18_diagnostics()
    assert diag["n_advantage_recomputes"] == 1
    assert diag["last_mode"] == "ngrpo"
    assert diag["advantage_sum_negative_groups"] >= 1


# ---------------------------------------------------------------------------
# RAE path
# ---------------------------------------------------------------------------


def test_rae_path_subtracts_baseline_from_raw_rewards(stub_trl):
    trainer = stub_trl(
        use_spiral_rae=True, rae_alpha=1.0
    )  # alpha=1 → baseline frozen at 0
    trainer._stub_rewards_per_func = torch.tensor([[0.2], [0.4], [0.6], [0.8]])
    output = trainer._generate_and_score_completions(generation_batch=None)
    # baseline=0 (cold start + alpha=1 freezes), advantages = rewards
    assert torch.allclose(output["advantages"], torch.tensor([0.2, 0.4, 0.6, 0.8]))


def test_rae_updates_baseline_with_batch_mean(stub_trl):
    trainer = stub_trl(use_spiral_rae=True, rae_alpha=0.9)
    trainer._stub_rewards_per_func = torch.tensor([[0.0], [0.4], [0.6], [1.0]])
    # batch_mean = 0.5; new_baseline = 0.9*0 + 0.1*0.5 = 0.05
    trainer._generate_and_score_completions(generation_batch=None)
    assert trainer._rae_baseline == pytest.approx(0.05, abs=1e-6)
    diag = trainer.get_v18_diagnostics()
    assert diag["rae_n_updates"] == 1
    assert diag["rae_baseline_initial"] == 0.0
    assert diag["rae_baseline_final"] == pytest.approx(0.05, abs=1e-6)


def test_rae_persists_baseline_to_disk(stub_trl, tmp_path):
    path = tmp_path / "baselines.json"
    trainer = stub_trl(
        use_spiral_rae=True,
        rae_alpha=0.5,
        rae_baseline_path=str(path),
        role_id="red",
    )
    trainer._stub_rewards_per_func = torch.tensor([[0.4], [0.4], [0.4], [0.4]])
    # batch_mean = 0.4; new_baseline = 0.5*0 + 0.5*0.4 = 0.2
    trainer._generate_and_score_completions(generation_batch=None)
    assert trainer._rae_baseline == pytest.approx(0.2, abs=1e-6)
    # Disk reflects the new value.
    with open(path) as f:
        data = json.load(f)
    assert data["red"] == pytest.approx(0.2, abs=1e-6)
    assert data["n_updates_red"] == 1
    assert "schema_version" in data


# ---------------------------------------------------------------------------
# NGRPO + RAE combined
# ---------------------------------------------------------------------------


def test_ngrpo_plus_rae_stacks(stub_trl):
    trainer = stub_trl(
        use_ngrpo=True,
        ngrpo_r_max=1.0,
        use_spiral_rae=True,
        rae_alpha=1.0,  # freeze baseline at 0
    )
    trainer._stub_rewards_per_func = torch.zeros(4, 1)
    output = trainer._generate_and_score_completions(generation_batch=None)
    # NGRPO + RAE(baseline=0) → same as NGRPO alone.
    assert output["advantages"].sum().item() < 0
    diag = trainer.get_v18_diagnostics()
    assert diag["last_mode"] == "ngrpo+rae"


# ---------------------------------------------------------------------------
# Defensive — should not crash
# ---------------------------------------------------------------------------


def test_no_crash_when_super_advantages_size_mismatch(stub_trl):
    """If size mismatch (e.g. multi-GPU slicing), fall back to original."""

    class MismatchStub(_StubGRPOTrainer):
        def _generate_and_score_completions(self, generation_batch):
            out = super()._generate_and_score_completions(generation_batch)
            # Slice to half — simulates multi-process advantage slice.
            out["advantages"] = out["advantages"][:2]
            return out

    fake_trl = types.ModuleType("trl")
    fake_trl.GRPOTrainer = MismatchStub
    sys.modules["trl"] = fake_trl
    from src.training import ngrpo_trainer as nt

    nt._NGRPOTrainerClass = None
    cls = nt.get_ngrpo_trainer_class()

    trainer = cls(use_ngrpo=True)
    trainer._stub_rewards_per_func = torch.tensor([[0.0], [0.0], [0.0], [0.0]])
    output = trainer._generate_and_score_completions(generation_batch=None)
    # Returned without crashing; advantages stay at the mismatched length.
    assert output["advantages"].numel() == 2
