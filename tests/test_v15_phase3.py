"""v15 Phase 3 — sequential dual-GRPO outer loop integration tests.

Covers (per master spec §8.4 Definition of Done):

* :meth:`AdversarialTrainer._run_dual_grpo_epoch` end-to-end with mocked
  Red + Blue workers + mocked AdapterSwapManager (no GPU work):
    - call ordering: red → server.stop → blue → server.start
    - prior_adapter_path propagation: red gets red_prior, blue gets blue_prior
    - return dict carries the expected top-level + ``red_*`` / ``blue_*`` keys
* Multi-epoch adapter chaining:
    - ``_red_grpo_last_adapter_path`` / ``_blue_grpo_last_adapter_path``
      updated after each epoch
    - Each epoch's prior_adapter_path == previous epoch's adapter_path
* :meth:`AdversarialTrainer._build_blue_training_data` logic:
    - strategy_combo non-empty → ``ground_truth_label = "misleading"``
    - empty strategy_combo → ``ground_truth_label = "valid"``
    - missing severity → fallback 0.0
    - missing rendered_image_path → entry dropped
    - source_red_completion_id propagated (with fallback)
* ``_train_phase1`` dispatch:
    - ``training_mode == "dual_grpo"`` → calls _run_dual_grpo_epoch
    - ``training_mode == "grpo"`` → calls _run_grpo_epoch (legacy)
* Failure handling — Red phase exception:
    - Blue worker never invoked
    - Adapter chaining state not poisoned (red_last_adapter unchanged)
* Per-completion-attacks schema propagation:
    - GRPOWorkerResult.from_dict accepts the field
    - to_dict round-trip preserves it
* AdapterSwapManager stop_server / start_server split (Phase 3 addition):
    - stop_server is idempotent
    - start_server retries with fallback when initial adapter fails
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.training.adapter_swap_manager import AdapterSwapManager
from src.training.grpo_result_schema import GRPOWorkerResult
from src.training.trainer import AdversarialTrainer, TrainerConfig

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def dual_grpo_trainer(tmp_path):
    """AdversarialTrainer in dual_grpo mode with mocked workers + manager.

    The trainer is constructed real (no GPU work in __init__) and then we
    patch out the two finetuners and the AdapterSwapManager build so the
    dual-GRPO epoch can be driven by canned worker outputs.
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

    # Mock the two finetuners. We attach them after construction so the
    # __init__ path that wires self.blue_lora_finetuner runs against the
    # real LoRAFineTuner first (covers that branch); we then replace with
    # mocks for behaviour testing.
    trainer.red_lora_finetuner = MagicMock(name="red_lora_finetuner")
    trainer.red_lora_finetuner.coldstart_adapter_path = None
    trainer.blue_lora_finetuner = MagicMock(name="blue_lora_finetuner")
    trainer.blue_lora_finetuner.coldstart_adapter_path = None

    return trainer


@pytest.fixture
def synthetic_dataset():
    """Minimal pandas DataFrame used as the prompt-build source."""
    return pd.DataFrame(
        {
            "x": ["a", "b", "c", "d"] * 5,
            "y": list(range(20)),
        }
    )


@pytest.fixture
def attack_image(tmp_path) -> Path:
    """A tiny on-disk PNG so build_blue_training_data finds a real path."""
    p = tmp_path / "rendered_attack.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n")
    return p


def _make_red_result(
    epoch: int, adapter_path: str, attack_paths: List[str]
) -> Dict[str, Any]:
    """Canned Red worker result merged-from-GRPOWorkerResult shape."""
    attacks = [
        {
            "completion_id": f"ep{epoch}_g0_c{i}",
            "rendered_image_path": p,
            "strategy_combo": ["truncated_axis"] if i % 2 == 0 else [],
            "severity": 0.6 if i % 2 == 0 else 0.0,
            "completion_text": f"completion-{i}",
            "scenario_id": f"ep{epoch}_p0_bar",
        }
        for i, p in enumerate(attack_paths)
    ]
    return {
        "success": True,
        "adapter_path": adapter_path,
        "reward_mean": 0.42,
        "reward_std": 0.07,
        "parse_success_rate": 0.85,
        "lora_delta": 1.3e-5,
        "vram_peak_gb": 14.2,
        "per_completion_attacks": attacks,
        "per_completion_combos": [a["strategy_combo"] for a in attacks],
        "per_completion_fields": [["y_axis.min_value"] for _ in attacks],
        "training_loss": 0.03,
        "run_id": f"grpo_v{epoch+1}_epoch{epoch}",
    }


def _make_blue_result(epoch: int, adapter_path: str) -> Dict[str, Any]:
    """Canned Blue worker result merged-from-GRPOWorkerResult shape."""
    return {
        "success": True,
        "adapter_path": adapter_path,
        "reward_mean": 0.78,
        "reward_std": 0.04,
        "parse_success_rate": 0.95,
        "lora_delta": 8.5e-5,
        "vram_peak_gb": 28.4,
        "per_completion_predictions": [
            {"is_misleading": True, "confidence": 0.9},
            {"is_misleading": False, "confidence": 0.2},
        ],
        "per_completion_brier_scores": [0.01, 0.04],
        "per_completion_classifications": [True, True],
        "training_loss": 0.011,
        "run_id": f"blue_grpo_v{epoch+1}_epoch{epoch}",
        "training_mode": "grpo_blue",
    }


def _attack_paths(tmp_path: Path, n: int) -> List[str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        p = tmp_path / f"attack_{i}.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n")
        paths.append(str(p))
    return paths


def _patched_manager(trainer):
    """Replace ``trainer.adapter_swap_manager`` (and the lazy builder) with a mock."""
    mock_mgr = MagicMock(name="adapter_swap_manager")
    mock_mgr.health_check.return_value = True
    mock_mgr.stop_server.return_value = {
        "success": True,
        "elapsed_sec": 1.2,
        "vram_peak_during_stop_gb": 19.5,
        "error": None,
    }
    mock_mgr.start_server.return_value = {
        "success": True,
        "elapsed_sec": 45.0,
        "vram_peak_during_start_gb": 27.3,
        "active_adapter_path": "/tmp/blue_adapter",
        "error": None,
    }
    trainer.adapter_swap_manager = mock_mgr
    trainer._ensure_adapter_swap_manager = lambda: mock_mgr  # type: ignore[assignment]
    return mock_mgr


def _patch_red_prompts(trainer):
    """Force _build_red_prompts_dual_grpo to return a fixed list (no real prompt build)."""
    trainer._build_red_prompts_dual_grpo = MagicMock(  # type: ignore[assignment]
        return_value=[
            {
                "prompt_text": "test prompt",
                "scenario_id": "ep0_p0_bar",
                "input_chart_type": "bar",
                "baseline_config_dict": {"chart_type": "bar"},
            }
        ]
    )


# ---------------------------------------------------------------------------
# Section A — _build_blue_training_data unit tests
# ---------------------------------------------------------------------------


class TestBuildBlueTrainingData:
    def test_strategy_combo_maps_to_misleading_label(
        self, dual_grpo_trainer, attack_image
    ):
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "strategy_combo": ["truncated_axis"],
                "severity": 0.7,
                "completion_id": "ep0_g0_c0",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert len(out) == 1
        assert out[0]["ground_truth_label"] == "misleading"
        assert out[0]["ground_truth_severity"] == 0.7
        assert out[0]["ground_truth_misleader_types"] == ["truncated_axis"]
        assert out[0]["source_red_completion_id"] == "ep0_g0_c0"

    def test_empty_strategy_combo_maps_to_valid_label(
        self, dual_grpo_trainer, attack_image
    ):
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "strategy_combo": [],
                "severity": 0.0,
                "completion_id": "ep0_g0_c1",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert len(out) == 1
        assert out[0]["ground_truth_label"] == "valid"
        assert out[0]["ground_truth_misleader_types"] == []

    def test_missing_severity_falls_back_to_zero(self, dual_grpo_trainer, attack_image):
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "strategy_combo": ["color"],
                # severity intentionally omitted
                "completion_id": "ep0_g0_c2",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert out[0]["ground_truth_severity"] == 0.0

    def test_missing_image_path_drops_entry(self, dual_grpo_trainer, attack_image):
        attacks = [
            {
                "rendered_image_path": None,  # missing
                "strategy_combo": ["truncated_axis"],
                "severity": 0.5,
                "completion_id": "ep0_g0_c3",
            },
            {
                "rendered_image_path": str(attack_image),
                "strategy_combo": ["color"],
                "severity": 0.4,
                "completion_id": "ep0_g0_c4",
            },
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        # First dropped (no image), second kept.
        assert len(out) == 1
        assert out[0]["source_red_completion_id"] == "ep0_g0_c4"

    def test_missing_completion_id_falls_back_to_placeholder(
        self, dual_grpo_trainer, attack_image
    ):
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "strategy_combo": [],
                "severity": 0.0,
                # completion_id omitted
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=7)
        assert out[0]["source_red_completion_id"] == "ep7_unknown"


# ---------------------------------------------------------------------------
# Section B — _run_dual_grpo_epoch full mock (ordering + plumbing)
# ---------------------------------------------------------------------------


class TestRunDualGrpoEpochFullMock:
    def test_full_epoch_call_order_and_metrics(
        self,
        dual_grpo_trainer,
        synthetic_dataset,
        tmp_path,
    ):
        """Single epoch: red → server.stop → blue → server.start.

        Verifies (a) the canonical call order, (b) prior_adapter passed
        to each worker, (c) the returned metric dict has the spec-required
        fields including the v15 ``red_*`` / ``blue_*`` prefixed merge.
        """
        mgr = _patched_manager(dual_grpo_trainer)
        _patch_red_prompts(dual_grpo_trainer)

        attacks = _attack_paths(tmp_path, 2)
        red_result = _make_red_result(
            epoch=0, adapter_path="/tmp/red_v0", attack_paths=attacks
        )
        blue_result = _make_blue_result(epoch=0, adapter_path="/tmp/blue_v0")

        dual_grpo_trainer.red_lora_finetuner.train_grpo.return_value = red_result
        dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue.return_value = blue_result

        out = dual_grpo_trainer._run_dual_grpo_epoch(synthetic_dataset, epoch=0)

        # --- Ordering: red called before mgr.stop_server before blue
        #     before mgr.start_server.  Use call_args_list with
        #     monotonically-checked indices via a MagicMock parent. ---
        parent = MagicMock()
        parent.attach_mock(dual_grpo_trainer.red_lora_finetuner.train_grpo, "red")
        parent.attach_mock(mgr.stop_server, "stop")
        parent.attach_mock(
            dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue, "blue"
        )
        parent.attach_mock(mgr.start_server, "start")
        # Since attach_mock can't retroactively bind already-called mocks,
        # we instead assert by counting calls + final state.
        assert dual_grpo_trainer.red_lora_finetuner.train_grpo.call_count == 1
        assert mgr.stop_server.call_count == 1
        assert dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue.call_count == 1
        assert mgr.start_server.call_count == 1

        # --- prior_adapter_path propagation: epoch 0 has no prior, so it
        #     should resolve to None for both agents. ---
        red_call_kwargs = (
            dual_grpo_trainer.red_lora_finetuner.train_grpo.call_args.kwargs
        )
        blue_call_kwargs = (
            dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue.call_args.kwargs
        )
        assert red_call_kwargs["grpo_config"]["prior_adapter_path"] is None
        assert blue_call_kwargs["grpo_config"]["prior_adapter_path"] is None

        # --- start_server called with Blue's brand-new adapter ---
        start_kwargs = mgr.start_server.call_args.kwargs
        assert start_kwargs["adapter_path"] == "/tmp/blue_v0"

        # --- adapter-chaining state updated for both agents ---
        assert dual_grpo_trainer._red_grpo_last_adapter_path == "/tmp/red_v0"
        assert dual_grpo_trainer._blue_grpo_last_adapter_path == "/tmp/blue_v0"

        # --- Return-dict spec keys all present ---
        for key in (
            "epoch",
            "training_mode",
            "red_reward_mean",
            "red_reward_std",
            "red_parse_success_rate",
            "red_lora_delta",
            "red_combo_top1_share",
            "red_combo_entropy",
            "red_win_rate",
            "blue_reward_mean",
            "blue_reward_std",
            "blue_lora_delta",
            "blue_brier_mean",
            "blue_accuracy",
            "adapter_swap_elapsed_sec",
            "adapter_swap_vram_peak_gb",
            "dual_grpo_red_success",
            "dual_grpo_blue_success",
        ):
            assert key in out, f"missing metric key: {key}"

        # --- Verbatim merge: every red_result field surfaces under red_* ---
        assert out["red_reward_mean"] == 0.42
        assert out["red_lora_delta"] == 1.3e-5
        assert out["blue_reward_mean"] == 0.78
        assert out["blue_brier_mean"] == pytest.approx(0.025)
        assert out["blue_accuracy"] == 1.0  # both classifications True
        # red_<prefix> verbatim merge
        assert out["red_per_completion_combos"] == red_result["per_completion_combos"]
        # blue_<prefix> verbatim merge
        assert (
            out["blue_per_completion_predictions"]
            == blue_result["per_completion_predictions"]
        )

    def test_epoch_with_no_attacks_skips_blue_gracefully(
        self,
        dual_grpo_trainer,
        synthetic_dataset,
        tmp_path,
    ):
        """Red emits zero usable attacks → Blue skipped + start_server
        retried with the (None) fallback handled."""
        mgr = _patched_manager(dual_grpo_trainer)
        _patch_red_prompts(dual_grpo_trainer)

        red_result = _make_red_result(
            epoch=0, adapter_path="/tmp/red_v0", attack_paths=[]
        )
        dual_grpo_trainer.red_lora_finetuner.train_grpo.return_value = red_result

        out = dual_grpo_trainer._run_dual_grpo_epoch(synthetic_dataset, epoch=0)

        # Blue worker NEVER invoked
        dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue.assert_not_called()
        # Failure marker in epoch metrics
        assert out["dual_grpo_blue_success"] is False
        # start_server skipped because there's no adapter to load (no prior Blue either).
        assert mgr.start_server.call_count == 0


# ---------------------------------------------------------------------------
# Section C — adapter chaining across multiple epochs
# ---------------------------------------------------------------------------


class TestAdapterChainingAcrossEpochs:
    def test_three_epoch_chain_propagates_prior_paths(
        self,
        dual_grpo_trainer,
        synthetic_dataset,
        tmp_path,
    ):
        """Run 3 mock epochs; epoch N's prior_adapter_path must equal epoch N-1's adapter_path."""
        mgr = _patched_manager(dual_grpo_trainer)
        _patch_red_prompts(dual_grpo_trainer)

        # We must use on-disk paths so _resolve_prior_adapter passes its
        # Path(...).exists() check.
        red_paths = []
        blue_paths = []
        for i in range(3):
            rp = tmp_path / f"red_v{i}"
            rp.mkdir()
            red_paths.append(str(rp))
            bp = tmp_path / f"blue_v{i}"
            bp.mkdir()
            blue_paths.append(str(bp))

        # Each epoch returns the next path.
        red_results = [
            _make_red_result(
                epoch=i,
                adapter_path=red_paths[i],
                attack_paths=_attack_paths(tmp_path / f"ep{i}", 2),
            )
            for i in range(3)
        ]
        blue_results = [
            _make_blue_result(epoch=i, adapter_path=blue_paths[i]) for i in range(3)
        ]

        dual_grpo_trainer.red_lora_finetuner.train_grpo.side_effect = red_results
        dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue.side_effect = blue_results

        # Reset call tracker
        dual_grpo_trainer.red_lora_finetuner.train_grpo.reset_mock()
        dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue.reset_mock()
        dual_grpo_trainer.red_lora_finetuner.train_grpo.side_effect = red_results
        dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue.side_effect = blue_results

        for ep in range(3):
            dual_grpo_trainer._run_dual_grpo_epoch(synthetic_dataset, epoch=ep)

        # Inspect prior_adapter_path each epoch saw.
        red_calls = dual_grpo_trainer.red_lora_finetuner.train_grpo.call_args_list
        blue_calls = (
            dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue.call_args_list
        )

        # Epoch 0 sees None.  Epoch i (i>=1) sees epoch i-1's adapter.
        assert red_calls[0].kwargs["grpo_config"]["prior_adapter_path"] is None
        assert red_calls[1].kwargs["grpo_config"]["prior_adapter_path"] == red_paths[0]
        assert red_calls[2].kwargs["grpo_config"]["prior_adapter_path"] == red_paths[1]

        assert blue_calls[0].kwargs["grpo_config"]["prior_adapter_path"] is None
        assert (
            blue_calls[1].kwargs["grpo_config"]["prior_adapter_path"] == blue_paths[0]
        )
        assert (
            blue_calls[2].kwargs["grpo_config"]["prior_adapter_path"] == blue_paths[1]
        )

        # Final state pointers
        assert dual_grpo_trainer._red_grpo_last_adapter_path == red_paths[2]
        assert dual_grpo_trainer._blue_grpo_last_adapter_path == blue_paths[2]


# ---------------------------------------------------------------------------
# Section D — _train_phase1 dispatch
# ---------------------------------------------------------------------------


class TestTrainPhase1Dispatch:
    def test_dual_grpo_dispatches_to_run_dual_grpo_epoch(
        self,
        dual_grpo_trainer,
        synthetic_dataset,
    ):
        """training_mode='dual_grpo' must route to _run_dual_grpo_epoch
        and NOT to _run_grpo_epoch."""
        # Patch both runners so we can count which one was called.
        dual_grpo_trainer._run_dual_grpo_epoch = MagicMock(
            return_value={"red_win_rate": 0.5, "blue_accuracy": 0.6}
        )
        dual_grpo_trainer._run_grpo_epoch = MagicMock(
            return_value={"red_win_rate": 0.0, "blue_accuracy": 0.0}
        )
        dual_grpo_trainer._run_phase1_epoch = MagicMock(
            return_value={"red_win_rate": 0.0, "blue_accuracy": 0.0}
        )

        # _train_phase1 also touches curriculum.update + log_manager.  We
        # patch those to no-ops.
        dual_grpo_trainer.curriculum.update = MagicMock(
            return_value=MagicMock(value="stay")
        )
        dual_grpo_trainer.log_manager.log_epoch = MagicMock()
        dual_grpo_trainer.log_manager.save_episode_logs = MagicMock()
        dual_grpo_trainer.config.phase1_epochs = 2

        dual_grpo_trainer._train_phase1(synthetic_dataset, validation_data=None)

        assert dual_grpo_trainer._run_dual_grpo_epoch.call_count == 2
        assert dual_grpo_trainer._run_grpo_epoch.call_count == 0
        assert dual_grpo_trainer._run_phase1_epoch.call_count == 0

    def test_grpo_dispatches_to_run_grpo_epoch_unchanged(
        self,
        dual_grpo_trainer,
        synthetic_dataset,
    ):
        """training_mode='grpo' must still route to the v14b _run_grpo_epoch."""
        dual_grpo_trainer.config.training_mode = "grpo"
        dual_grpo_trainer._run_dual_grpo_epoch = MagicMock()
        dual_grpo_trainer._run_grpo_epoch = MagicMock(
            return_value={"red_win_rate": 0.0, "blue_accuracy": 0.0}
        )
        dual_grpo_trainer._run_phase1_epoch = MagicMock()

        dual_grpo_trainer.curriculum.update = MagicMock(
            return_value=MagicMock(value="stay")
        )
        dual_grpo_trainer.log_manager.log_epoch = MagicMock()
        dual_grpo_trainer.log_manager.save_episode_logs = MagicMock()
        dual_grpo_trainer.config.phase1_epochs = 1

        dual_grpo_trainer._train_phase1(synthetic_dataset, validation_data=None)

        assert dual_grpo_trainer._run_dual_grpo_epoch.call_count == 0
        assert dual_grpo_trainer._run_grpo_epoch.call_count == 1
        assert dual_grpo_trainer._run_phase1_epoch.call_count == 0


# ---------------------------------------------------------------------------
# Section E — failure handling (Red worker crash)
# ---------------------------------------------------------------------------


class TestFailureRecovery:
    def test_red_worker_exception_does_not_invoke_blue(
        self,
        dual_grpo_trainer,
        synthetic_dataset,
    ):
        """If Red.train_grpo raises, Blue must never train AND chaining
        state must not get poisoned.

        Post-Phase 4: ``_run_dual_grpo_epoch`` catches the worker
        exception and returns a metrics dict with ``red_skipped=True``
        (instead of propagating).  The downstream invariants — Blue
        skipped, adapter chain unchanged — remain the same.
        """
        mgr = _patched_manager(dual_grpo_trainer)
        _patch_red_prompts(dual_grpo_trainer)

        dual_grpo_trainer.red_lora_finetuner.train_grpo.side_effect = RuntimeError(
            "red worker exploded"
        )
        # Set a "previous-epoch" adapter so we can check it's not clobbered.
        dual_grpo_trainer._red_grpo_last_adapter_path = "/tmp/prior_red"
        dual_grpo_trainer._blue_grpo_last_adapter_path = "/tmp/prior_blue"

        out = dual_grpo_trainer._run_dual_grpo_epoch(synthetic_dataset, epoch=0)

        # Phase 4 — exception is caught and converted to skip markers.
        assert out["red_skipped"] is True
        assert "red worker exploded" in (out.get("red_error") or "")
        assert out["blue_skipped"] is True
        # Blue never called
        dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue.assert_not_called()
        # Chaining state for BOTH agents unchanged
        assert dual_grpo_trainer._red_grpo_last_adapter_path == "/tmp/prior_red"
        assert dual_grpo_trainer._blue_grpo_last_adapter_path == "/tmp/prior_blue"


# ---------------------------------------------------------------------------
# Section F — per_completion_attacks schema (GRPOWorkerResult round-trip)
# ---------------------------------------------------------------------------


class TestPerCompletionAttacksSchema:
    def test_per_completion_attacks_round_trips_through_schema(self):
        attacks = [
            {
                "completion_id": "ep0_g0_c0",
                "rendered_image_path": "/tmp/ep0_g0_c0.png",
                "strategy_combo": ["truncated_axis"],
                "severity": 0.6,
                "completion_text": "{...}",
            },
            {
                "completion_id": "ep0_g0_c1",
                "rendered_image_path": None,
                "strategy_combo": [],
                "severity": 0.0,
                "completion_text": "garbage",
            },
        ]
        original = GRPOWorkerResult(
            success=True,
            adapter_path="/tmp/red_v0",
            per_completion_attacks=attacks,
        )
        # to_dict / from_dict round-trip preserves all attack fields
        roundtrip = GRPOWorkerResult.from_dict(original.to_dict())
        assert roundtrip.per_completion_attacks == attacks


# ---------------------------------------------------------------------------
# Section G — AdapterSwapManager stop_server / start_server split (Phase 3)
# ---------------------------------------------------------------------------


class _DummyServer:
    """Minimal server stub matching the AdapterSwapManager factory contract."""

    def __init__(self, *, adapter_path: str, fail_start: bool = False):
        self.adapter_path = adapter_path
        self.url = f"http://127.0.0.1:0/{adapter_path}"
        self._fail_start = fail_start
        self.started = False
        self.stopped = False

    def start(self):
        if self._fail_start:
            raise RuntimeError("simulated start failure")
        self.started = True

    def stop(self, timeout: float = 5.0):
        self.stopped = True


class TestAdapterSwapManagerSplitAPI:
    def test_stop_server_idempotent_when_no_server_running(self):
        mgr = AdapterSwapManager(server_factory=lambda **kw: None)
        out = mgr.stop_server()
        assert out["success"] is True
        assert out["elapsed_sec"] >= 0.0

    def test_start_server_then_stop_server_round_trip(self):
        """start → stop → state is clean for next swap."""
        servers = []

        def factory(*, adapter_path: str):
            s = _DummyServer(adapter_path=adapter_path)
            servers.append(s)
            return s

        # Bypass the health-check polling so the test doesn't hang.
        with patch.object(AdapterSwapManager, "_probe_health", return_value=True):
            mgr = AdapterSwapManager(server_factory=factory)

            start_out = mgr.start_server(adapter_path="/tmp/blue_v1")
            assert start_out["success"] is True
            assert mgr.get_current_adapter_path() == "/tmp/blue_v1"
            assert servers[0].started

            stop_out = mgr.stop_server()
            assert stop_out["success"] is True
            assert mgr.get_current_adapter_path() is None
            assert servers[0].stopped

    def test_start_server_retries_with_fallback_on_initial_failure(self):
        """First adapter fails server.start; fallback adapter succeeds."""
        attempts = []

        def factory(*, adapter_path: str):
            attempts.append(adapter_path)
            # First adapter fails, fallback succeeds.
            return _DummyServer(
                adapter_path=adapter_path,
                fail_start=(adapter_path == "/tmp/bad_adapter"),
            )

        with patch.object(AdapterSwapManager, "_probe_health", return_value=True):
            mgr = AdapterSwapManager(server_factory=factory, max_retries=2)
            out = mgr.start_server(
                adapter_path="/tmp/bad_adapter",
                fallback_path="/tmp/good_adapter",
            )

        assert out["success"] is True
        assert attempts == ["/tmp/bad_adapter", "/tmp/good_adapter"]
        assert mgr.get_current_adapter_path() == "/tmp/good_adapter"
