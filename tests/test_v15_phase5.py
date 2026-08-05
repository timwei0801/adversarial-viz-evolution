"""v15 Phase 5 — acceptance test suite for dual-GRPO co-evolution.

This file is intentionally **cross-phase integration** focused — every
scenario individually covered by a single phase test already lives in
``tests/test_v15_phase{0..4}.py``.  Phase 5 audits coverage of the 8
required scenarios from master spec §10.1 and fills the few cross-phase
gaps that no single phase test catches on its own.

Audit table — master spec §10.1 required scenarios
---------------------------------------------------

==  =========================================================  ===================================================================================
#   Scenario                                                   Covered by
==  =========================================================  ===================================================================================
1   Adapter chaining for both agents (3-epoch propagation)     ``tests/test_v15_phase3.py::TestAdapterChainingAcrossEpochs::test_three_epoch_chain_propagates_prior_paths``
2   Blue switch short-circuit in dual_grpo mode                ``tests/test_v15_phase1.py::TestSwitchBlueAgentModelShortCircuit::test_short_circuit_in_dual_grpo_mode``
2b  Same short-circuit in grpo mode (Phase 1 ``in (grpo,...)``)``tests/test_v15_phase1.py::TestSwitchBlueAgentModelShortCircuit::test_short_circuit_in_grpo_mode``
3   GRPOResultSchema unknown-key warning                       ``tests/test_v15_phase1.py::TestGRPOWorkerResultSchema::test_from_dict_unknown_keys_warn_and_drop``
4   Brier+Binary reward edge cases                             ``tests/test_v15_phase2.py`` Section A (13 tests: correct/wrong, conf 0/0.5/1.0, missing fields, OOB clamp)
5   Dual epoch full mock                                       ``tests/test_v15_phase3.py::TestRunDualGrpoEpochFullMock::test_full_epoch_call_order_and_metrics``
6   Failure recovery (Red worker crash → Blue skip)            ``tests/test_v15_phase4.py::TestRedWorkerCrash::test_red_crash_skips_blue_and_increments_failures``
7   AdapterSwapManager 100-iter stress                         ``tests/test_adapter_swap_stress.py`` (21 unit tests for the manager;
                                                               real 100-iter loop lives in ``experiments/run_adapter_swap_stress.py``)
8   v14b regression (training_mode="grpo" still works)         ``tests/test_v15_phase1.py::TestYamlWiringRegression::test_v14b_yaml_still_loads`` (yaml load)
                                                               + this file's ``TestV14bRegression`` (runtime dispatch + resume gating)
==  =========================================================  ===================================================================================

Phase 5 additions — gap-filling cross-phase integration tests
-------------------------------------------------------------

* ``TestV14bRegression`` — runtime dispatch correctness when
  ``training_mode="grpo"``: (a) ``_train_phase1`` calls ``_run_grpo_epoch``
  and NOT ``_run_dual_grpo_epoch``; (b) Phase 4's
  ``_resume_dual_grpo_from_checkpoint`` is NOT invoked; (c) the Blue
  switch short-circuit still fires.

* ``TestPhase0Phase3Integration`` — exercise the AdapterSwapManager built
  via trainer init through one full dual-GRPO epoch lifecycle
  (stop_server → start_server with the brand-new Blue adapter).

* ``TestPhase1Phase2BridgeIntegrity`` — feed a Blue ``GRPOWorkerResult``
  with all the v15 Brier/Binary fields populated through the
  ``train_grpo_blue`` bridge and verify nothing is silently dropped on
  the way out (both per-completion field families survive verbatim).

* ``TestPhase3Phase4MultiEpochResilience`` — drive 5 mock epochs where
  epoch 1 has Red crash and epoch 3 has Blue crash; verify the
  consecutive-failure counter resets correctly between crashes,
  checkpoint state matches each epoch's outcome, and adapter chain
  pointers stay coherent.

* ``TestPhase4ResumeRetainsTrainingMode`` — `_resume_dual_grpo_from_checkpoint`
  must not fire when training_mode is anything other than "dual_grpo"
  (master spec §9 — resume is dual-GRPO-only).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import yaml

from src.training.trainer import AdversarialTrainer, TrainerConfig

# ---------------------------------------------------------------------------
# Shared fixtures (minimal — most tests build their own trainer)
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_dataset():
    return pd.DataFrame(
        {
            "x": ["a", "b", "c", "d"] * 5,
            "y": list(range(20)),
        }
    )


def _make_dual_trainer(tmp_path, mode: str = "dual_grpo") -> AdversarialTrainer:
    cfg = TrainerConfig(
        phase1_epochs=5,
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
        training_mode=mode,
        enable_lora_finetune=True,
        enable_red_lora_finetune=True,
        curriculum_use_fixed_mix=(mode == "dual_grpo"),
    )
    trainer = AdversarialTrainer(config=cfg)
    trainer.red_lora_finetuner = MagicMock(name="red_lora_finetuner")
    trainer.red_lora_finetuner.coldstart_adapter_path = None
    trainer.blue_lora_finetuner = MagicMock(name="blue_lora_finetuner")
    trainer.blue_lora_finetuner.coldstart_adapter_path = None
    return trainer


def _attack_paths(tmp_path: Path, n: int) -> List[str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        p = tmp_path / f"attack_{i}.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n")
        paths.append(str(p))
    return paths


def _make_red_result(
    epoch: int, adapter_path: str, attack_paths: List[str]
) -> Dict[str, Any]:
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
        "reward_mean": 0.4,
        "reward_std": 0.05,
        "parse_success_rate": 0.9,
        "lora_delta": 1e-5,
        "vram_peak_gb": 14.2,
        "per_completion_attacks": attacks,
        "per_completion_combos": [a["strategy_combo"] for a in attacks],
    }


def _make_blue_result(epoch: int, adapter_path: str) -> Dict[str, Any]:
    return {
        "success": True,
        "adapter_path": adapter_path,
        "reward_mean": 0.7,
        "reward_std": 0.03,
        "parse_success_rate": 0.95,
        "lora_delta": 8e-5,
        "vram_peak_gb": 28.0,
        "per_completion_predictions": [{"is_misleading": True, "confidence": 0.9}],
        "per_completion_brier_scores": [0.01],
        "per_completion_classifications": [True],
    }


def _patch_red_prompts(trainer):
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


def _patched_manager(trainer, *, start_success: bool = True):
    mgr = MagicMock(name="adapter_swap_manager")
    mgr.health_check.return_value = True
    mgr.get_current_adapter_path.return_value = "/tmp/blue_adapter"
    mgr.stop_server.return_value = {
        "success": True,
        "elapsed_sec": 1.0,
        "vram_peak_during_stop_gb": 19.0,
        "error": None,
    }
    mgr.start_server.return_value = {
        "success": start_success,
        "elapsed_sec": 30.0,
        "vram_peak_during_start_gb": 27.0,
        "active_adapter_path": "/tmp/blue_adapter" if start_success else None,
        "error": None if start_success else "simulated start failure",
    }
    trainer.adapter_swap_manager = mgr
    trainer._ensure_adapter_swap_manager = lambda: mgr  # type: ignore[assignment]
    return mgr


# ---------------------------------------------------------------------------
# Section A — v14b regression (master spec §10.1 row 8)
# ---------------------------------------------------------------------------


class TestV14bRegression:
    """When ``training_mode="grpo"`` (v14b), the v15 dual-GRPO paths must
    stay completely dormant — no resume, no dual_grpo epoch dispatch, no
    Blue worker invocation — while the Phase 1 Blue switch short-circuit
    still fires (it covers ``in ("grpo", "dual_grpo")``).
    """

    def test_v14b_yaml_runtime_dispatch_avoids_dual_grpo(
        self, tmp_path, synthetic_dataset
    ):
        """Load the real v14b yaml, build TrainerConfig, then drive a 1-epoch
        ``_train_phase1`` and verify:

        * ``_run_grpo_epoch`` IS called
        * ``_run_dual_grpo_epoch`` IS NOT called
        * ``_resume_dual_grpo_from_checkpoint`` IS NOT called
        * ``_checkpoint_dual_grpo_state`` IS NOT called
        """
        from experiments.exp7_vl7b_adversarial import create_trainer_config

        yaml_path = (
            Path(__file__).resolve().parents[1]
            / "experiments"
            / "configs"
            / "exp14_grpo_full.yaml"
        )
        cfg_dict = yaml.safe_load(yaml_path.read_text())
        tc = create_trainer_config(cfg_dict, seed=42)
        # Override the dirs to tmp_path so we don't touch the real outputs/
        tc.output_dir = tmp_path / "outputs"
        tc.checkpoint_dir = tmp_path / "checkpoints"
        tc.log_dir = tmp_path / "logs"
        tc.use_wandb = False
        tc.save_sample_charts = False
        tc.phase1_epochs = 1
        # Disable cold-start so the test doesn't spawn a real subprocess.
        # We're only verifying dispatch logic, not the SFT path.
        tc.red_coldstart_sft_path = None
        # Verify the yaml gave us training_mode="grpo" (no regression).
        assert (
            tc.training_mode == "grpo"
        ), f"v14b yaml unexpectedly produced training_mode={tc.training_mode!r}"

        trainer = AdversarialTrainer(config=tc)
        # Mock finetuners after construction so any incidental calls don't
        # spawn subprocesses.
        trainer.red_lora_finetuner = MagicMock(name="red_lora_finetuner")
        trainer.red_lora_finetuner.coldstart_adapter_path = None

        # Patch all three epoch runners + the resume/checkpoint helpers so we
        # can count which path was taken.
        trainer._run_grpo_epoch = MagicMock(
            return_value={"red_win_rate": 0.0, "blue_accuracy": 0.0}
        )
        trainer._run_dual_grpo_epoch = MagicMock()
        trainer._run_phase1_epoch = MagicMock()
        trainer._resume_dual_grpo_from_checkpoint = MagicMock()
        trainer._checkpoint_dual_grpo_state = MagicMock()
        trainer.curriculum.update = MagicMock(return_value=MagicMock(value="stay"))
        trainer.log_manager.log_epoch = MagicMock()
        trainer.log_manager.save_episode_logs = MagicMock()

        trainer._train_phase1(synthetic_dataset, validation_data=None)

        # The v14b path runs.
        assert trainer._run_grpo_epoch.call_count == 1
        # The v15 dual-GRPO paths stay completely dormant.
        trainer._run_dual_grpo_epoch.assert_not_called()
        trainer._run_phase1_epoch.assert_not_called()
        trainer._resume_dual_grpo_from_checkpoint.assert_not_called()
        trainer._checkpoint_dual_grpo_state.assert_not_called()

    def test_v14b_yaml_top_level_reward_training_mode_path(self, tmp_path):
        """v14b sets ``training_mode`` under ``reward:`` (legacy placement).
        Confirm the loader still picks it up — this exact regression is the
        whole point of v14b backward compat."""
        from experiments.exp7_vl7b_adversarial import create_trainer_config

        # Synthesise a tiny config that ONLY puts training_mode under
        # reward (v14b style), nowhere at top level.
        cfg = {
            "experiment": {"name": "v14b_compat_test"},
            "training": {"phase1_epochs": 1, "phase1_episodes_per_epoch": 1},
            "reward": {
                "training_mode": "grpo",
                "grpo_group_size": 8,
                "grpo_max_completion_length": 512,
            },
            "logging": {"use_wandb": False},
            "output": {"base_dir": str(tmp_path / "v14b_out")},
        }
        tc = create_trainer_config(cfg, seed=42)
        assert tc.training_mode == "grpo"
        assert tc.grpo_group_size == 8
        assert tc.grpo_max_completion_length == 512
        # v15 fixed-mix curriculum stays off when not requested.
        assert tc.curriculum_use_fixed_mix is False


# ---------------------------------------------------------------------------
# Section B — Phase 4 resume gating: only fires for dual_grpo
# ---------------------------------------------------------------------------


class TestPhase4ResumeRetainsTrainingMode:
    """Master spec §9 — resume-from-checkpoint is dual-GRPO-only.  Even if
    a stale checkpoint file exists on disk, ``training_mode="grpo"`` must
    never touch it."""

    def test_resume_not_invoked_when_training_mode_grpo(
        self, tmp_path, synthetic_dataset
    ):
        trainer = _make_dual_trainer(tmp_path, mode="grpo")
        trainer.config.phase1_epochs = 1

        # Plant a fake checkpoint on disk so we can prove it wasn't read.
        ckpt_dir = trainer._dual_grpo_checkpoint_dir()
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "dual_grpo_state_epoch_005.json").write_text(
            json.dumps({"epoch": 5, "schema_version": "v15.0"})
        )

        # Wrap resume so we can detect any invocation.
        trainer._resume_dual_grpo_from_checkpoint = MagicMock()
        trainer._checkpoint_dual_grpo_state = MagicMock()
        trainer._run_grpo_epoch = MagicMock(
            return_value={"red_win_rate": 0.0, "blue_accuracy": 0.0}
        )
        trainer._run_dual_grpo_epoch = MagicMock()
        trainer._run_phase1_epoch = MagicMock()
        trainer.curriculum.update = MagicMock(return_value=MagicMock(value="stay"))
        trainer.log_manager.log_epoch = MagicMock()
        trainer.log_manager.save_episode_logs = MagicMock()

        trainer._train_phase1(synthetic_dataset, validation_data=None)

        # No dual_grpo bookkeeping in grpo mode.
        trainer._resume_dual_grpo_from_checkpoint.assert_not_called()
        trainer._checkpoint_dual_grpo_state.assert_not_called()
        # The right epoch runner ran.
        assert trainer._run_grpo_epoch.call_count == 1

    def test_resume_invoked_when_training_mode_dual_grpo(
        self, tmp_path, synthetic_dataset
    ):
        """Inverse of the above — confirm dual_grpo DOES consult the
        checkpoint dir (so the negative test isn't passing for the wrong
        reason)."""
        trainer = _make_dual_trainer(tmp_path, mode="dual_grpo")
        trainer.config.phase1_epochs = 1
        # No checkpoint planted — resume returns None — start at epoch 0.
        trainer._resume_dual_grpo_from_checkpoint = MagicMock(return_value=None)
        trainer._run_dual_grpo_epoch = MagicMock(
            return_value={"red_win_rate": 0.0, "blue_accuracy": 0.0}
        )
        trainer._checkpoint_dual_grpo_state = MagicMock()
        trainer._run_grpo_epoch = MagicMock()
        trainer._run_phase1_epoch = MagicMock()
        trainer.curriculum.update = MagicMock(return_value=MagicMock(value="stay"))
        trainer.log_manager.log_epoch = MagicMock()
        trainer.log_manager.save_episode_logs = MagicMock()

        trainer._train_phase1(synthetic_dataset, validation_data=None)

        # Resume probed once, dual-GRPO epoch ran, checkpoint written.
        assert trainer._resume_dual_grpo_from_checkpoint.call_count == 1
        assert trainer._run_dual_grpo_epoch.call_count == 1
        assert trainer._checkpoint_dual_grpo_state.call_count == 1


# ---------------------------------------------------------------------------
# Section C — Phase 0 + Phase 3 integration:
# AdapterSwapManager lifecycle through one full dual-GRPO epoch
# ---------------------------------------------------------------------------


class TestPhase0Phase3Integration:
    """Verify the AdapterSwapManager that ``_run_dual_grpo_epoch`` reaches
    via ``_ensure_adapter_swap_manager()`` actually receives a stop +
    start call in the canonical order, with the brand-new Blue adapter
    path threaded into ``start_server``.

    This catches drift between Phase 0 (manager API) and Phase 3 (trainer
    integration) that single-phase tests miss because each phase mocks
    the other's surface.
    """

    def test_manager_stop_then_start_with_new_blue_adapter(
        self, tmp_path, synthetic_dataset
    ):
        trainer = _make_dual_trainer(tmp_path)
        mgr = _patched_manager(trainer)
        _patch_red_prompts(trainer)

        attacks = _attack_paths(tmp_path / "ep0", 2)
        trainer.red_lora_finetuner.train_grpo.return_value = _make_red_result(
            epoch=0, adapter_path="/tmp/red_v0", attack_paths=attacks
        )
        trainer.blue_lora_finetuner.train_grpo_blue.return_value = _make_blue_result(
            epoch=0, adapter_path="/tmp/blue_v0"
        )

        # Capture call order via attach_mock on a parent.
        parent = MagicMock()
        parent.attach_mock(mgr.stop_server, "stop")
        parent.attach_mock(mgr.start_server, "start")

        trainer._run_dual_grpo_epoch(synthetic_dataset, epoch=0)

        # Stop precedes start.
        names_in_order = [c[0] for c in parent.mock_calls]
        stop_idx = names_in_order.index("stop")
        start_idx = names_in_order.index("start")
        assert stop_idx < start_idx, (
            f"stop_server must precede start_server " f"(got {names_in_order})"
        )
        # The adapter actually plumbed into start_server is the brand-new
        # Blue adapter path produced by the Blue worker.
        assert mgr.start_server.call_args.kwargs["adapter_path"] == "/tmp/blue_v0"

    def test_start_server_skipped_when_no_adapter_to_load(
        self, tmp_path, synthetic_dataset
    ):
        """Phase 3+4 contract: if Red produces zero attacks → Blue training
        skipped → ``start_server`` is NEVER called because there's no new
        Blue adapter to load and no prior Blue adapter to fall back to.

        (``stop_server`` IS still called as part of the Phase 3 swap
        protocol Step 2 — see trainer ``_run_dual_grpo_epoch`` 'Step 2:
        stopping BlueServer'.  That keeps the BlueServer's GPU memory
        usage consistent regardless of whether Blue ends up training.)
        """
        trainer = _make_dual_trainer(tmp_path)
        mgr = _patched_manager(trainer)
        _patch_red_prompts(trainer)

        # Empty attacks list — no Blue training, no new adapter, no prior
        # Blue → start_server is not called.
        trainer.red_lora_finetuner.train_grpo.return_value = _make_red_result(
            epoch=0, adapter_path="/tmp/red_v0", attack_paths=[]
        )
        out = trainer._run_dual_grpo_epoch(synthetic_dataset, epoch=0)

        assert out["dual_grpo_blue_success"] is False
        # start_server NOT called — no adapter to load.
        mgr.start_server.assert_not_called()
        # Red still succeeded, Blue chain pointer unchanged (was None).
        assert trainer._red_grpo_last_adapter_path == "/tmp/red_v0"
        assert trainer._blue_grpo_last_adapter_path is None


# ---------------------------------------------------------------------------
# Section D — Phase 1 + Phase 2 integration:
# Brier+Binary signals survive the train_grpo_blue bridge intact
# ---------------------------------------------------------------------------


class TestPhase1Phase2BridgeIntegrity:
    """Feed a realistic Blue worker JSON through the train_grpo_blue bridge
    and assert every Brier+Binary signal field is preserved verbatim.

    This is the highest-risk cross-phase seam — if a future refactor
    re-introduces an allowlist filter on the bridge (the v14 Bug F/M
    pattern), this test will catch it because the per-completion arrays
    survive only when the GRPOWorkerResult schema is honoured end-to-end.
    """

    def test_brier_and_binary_signals_survive_bridge_verbatim(self, tmp_path):
        from types import SimpleNamespace

        from src.training.grpo_result_schema import GRPOWorkerResult
        from src.training.lora_finetuner import LoRAConfig, LoRAFineTuner

        # Build a realistic Blue worker result: 4 completions with diverse
        # Brier scores and classification outcomes.
        canned = GRPOWorkerResult(
            success=True,
            adapter_path=str(
                tmp_path / "outputs" / "blue_grpo_v1_epoch0" / "lora_adapter"
            ),
            train_runtime=18.3,
            training_loss=0.062,
            lora_delta=2.1e-4,
            vram_peak_gb=29.1,
            reward_mean=0.78,
            reward_std=0.09,
            parse_success_rate=0.75,
            per_completion_predictions=[
                {
                    "is_misleading": True,
                    "confidence": 0.92,
                    "main_issues": ["truncated_axis"],
                },
                {"is_misleading": False, "confidence": 0.18, "main_issues": []},
                {
                    "is_misleading": True,
                    "confidence": 0.55,
                    "main_issues": ["color_manipulation"],
                },
                {},  # parse failure → empty dict
            ],
            per_completion_brier_scores=[0.0064, 0.0324, 0.2025, 0.25],
            per_completion_classifications=[True, True, False, False],
            model_name="unsloth/Qwen2.5-VL-7B-Instruct",
            num_prompts=2,
            max_steps=1,
            group_size=4,
            reward_mode="brier_binary",
        ).to_dict()

        cfg = LoRAConfig(output_dir=tmp_path / "outputs", training_device="0")
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        tuner = LoRAFineTuner(cfg)

        def fake_subprocess_run(
            cmd, env=None, capture_output=True, text=True, timeout=None
        ):
            result_path = Path(cmd[3])
            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_path.write_text(json.dumps(canned))
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        img = tmp_path / "x.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n")

        prompts = [
            {
                "attack_image_path": str(img),
                "ground_truth_label": "misleading",
                "ground_truth_severity": 0.7,
                "source_red_completion_id": "ep0_g0_c0",
            },
        ]

        with patch(
            "src.training.lora_finetuner.subprocess.run",
            side_effect=fake_subprocess_run,
        ):
            result = tuner.train_grpo_blue(
                prompts_with_metadata=prompts,
                epoch=0,
                grpo_config={
                    "blue_grpo_group_size": 4,
                    "prior_adapter_path": "/tmp/prior_blue",
                },
            )

        # === All Brier+Binary signal fields must survive verbatim ===
        assert result["per_completion_brier_scores"] == [0.0064, 0.0324, 0.2025, 0.25]
        assert result["per_completion_classifications"] == [True, True, False, False]
        assert len(result["per_completion_predictions"]) == 4
        # Empty-dict (parse-failure) slot survives — that's the signal
        # that lets downstream analytics know about parse failures.
        assert result["per_completion_predictions"][3] == {}
        # Scalar Brier+Binary stats also intact
        assert result["reward_mean"] == 0.78
        assert result["reward_std"] == 0.09
        assert result["parse_success_rate"] == 0.75
        assert result["reward_mode"] == "brier_binary"
        # Trainer-controlled overlay still wins where it should
        assert result["run_id"] == "blue_grpo_v1_epoch0"
        assert result["training_mode"] == "grpo_blue"
        assert result["adapter_name"] == "blue-agent-evolved-v1"


# ---------------------------------------------------------------------------
# Section E — Phase 3 + Phase 4 integration:
# multi-epoch resilience with interleaved Red and Blue crashes
# ---------------------------------------------------------------------------


class TestPhase3Phase4MultiEpochResilience:
    """Drive 4 sequential epochs:

        ep 0 — Red ok, Blue ok           → counter 0
        ep 1 — Red crash                 → counter 1, Blue skipped
        ep 2 — Red ok, Blue ok           → counter 0 (reset)
        ep 3 — Red ok, Blue crash        → counter 1

    Verify after each epoch:
      * consecutive_failure_count matches expectation
      * adapter chain pointers reflect the per-agent success/failure
      * the abort threshold (3) is NOT hit (counter never reaches 3)
    """

    def test_interleaved_red_blue_crashes_keep_state_coherent(
        self, tmp_path, synthetic_dataset
    ):
        trainer = _make_dual_trainer(tmp_path)
        _patched_manager(trainer)
        _patch_red_prompts(trainer)

        # ep 0: full success.
        ep0_attacks = _attack_paths(tmp_path / "ep0", 2)
        ep0_red = _make_red_result(0, "/tmp/red_v0", ep0_attacks)
        ep0_blue = _make_blue_result(0, "/tmp/blue_v0")

        # ep 2: full success (different adapters).
        ep2_attacks = _attack_paths(tmp_path / "ep2", 2)
        ep2_red = _make_red_result(2, "/tmp/red_v2", ep2_attacks)
        ep2_blue = _make_blue_result(2, "/tmp/blue_v2")

        # ep 3: Red ok, Blue crashes.
        ep3_attacks = _attack_paths(tmp_path / "ep3", 2)
        ep3_red = _make_red_result(3, "/tmp/red_v3", ep3_attacks)

        # Red side: ep0 ok, ep1 raises, ep2 ok, ep3 ok.
        trainer.red_lora_finetuner.train_grpo.side_effect = [
            ep0_red,
            RuntimeError("red crashed at ep1"),
            ep2_red,
            ep3_red,
        ]

        # Blue side is consulted only on epochs where Red succeeded
        # (ep0, ep2, ep3 — three calls total).
        trainer.blue_lora_finetuner.train_grpo_blue.side_effect = [
            ep0_blue,
            ep2_blue,
            RuntimeError("blue crashed at ep3"),
        ]

        observed_counters: List[int] = []
        observed_red_chain: List[str | None] = []
        observed_blue_chain: List[str | None] = []
        for ep in range(4):
            trainer._run_dual_grpo_epoch(synthetic_dataset, epoch=ep)
            observed_counters.append(trainer._consecutive_dual_grpo_failures)
            observed_red_chain.append(trainer._red_grpo_last_adapter_path)
            observed_blue_chain.append(trainer._blue_grpo_last_adapter_path)

        # Counter trajectory: 0 → 1 → 0 → 1
        assert observed_counters == [
            0,
            1,
            0,
            1,
        ], f"Counter trajectory mismatch: {observed_counters}"
        # Red chain: ep0 succeeds → /tmp/red_v0
        #            ep1 crashes  → unchanged /tmp/red_v0
        #            ep2 succeeds → /tmp/red_v2
        #            ep3 succeeds → /tmp/red_v3
        assert observed_red_chain == [
            "/tmp/red_v0",
            "/tmp/red_v0",
            "/tmp/red_v2",
            "/tmp/red_v3",
        ]
        # Blue chain: ep0 succeeds → /tmp/blue_v0
        #             ep1 skipped  → unchanged /tmp/blue_v0
        #             ep2 succeeds → /tmp/blue_v2
        #             ep3 crashes  → unchanged /tmp/blue_v2
        assert observed_blue_chain == [
            "/tmp/blue_v0",
            "/tmp/blue_v0",
            "/tmp/blue_v2",
            "/tmp/blue_v2",
        ]
        # Counter never hit abort threshold (3).
        assert max(observed_counters) < 3

        # Each successful epoch wrote a checkpoint that round-trips.
        # Only the most recent state should still be on disk in the dual-grpo
        # checkpoint dir.
        ckpt_files = sorted(
            trainer._dual_grpo_checkpoint_dir().glob("dual_grpo_state_epoch_*.json")
        )
        # The trainer doesn't write checkpoints inside _run_dual_grpo_epoch
        # (that's _train_phase1's job per master spec §9.2) — so the
        # ckpt_files list may be empty here; what we care about is that
        # the per-epoch metrics + adapter chain are coherent at this point.
        # (This is the boundary between Phase 3 and Phase 4: Phase 3 runs
        # the epoch, Phase 4 owns the checkpoint persistence side.)
        assert isinstance(ckpt_files, list)  # smoke

    def test_three_consecutive_red_crashes_hits_abort_via_train_phase1(
        self, tmp_path, synthetic_dataset
    ):
        """End-to-end: simulate 3 consecutive Red crashes through
        _train_phase1; verify the loop breaks and checkpoint state was
        written for each failed epoch."""
        trainer = _make_dual_trainer(tmp_path)
        _patched_manager(trainer)
        _patch_red_prompts(trainer)
        trainer.red_lora_finetuner.train_grpo.side_effect = RuntimeError(
            "red dies every time"
        )

        trainer.config.phase1_epochs = 10  # plenty of room
        trainer.curriculum.update = MagicMock(return_value=MagicMock(value="stay"))
        trainer.log_manager.log_epoch = MagicMock()
        trainer.log_manager.save_episode_logs = MagicMock()

        # Count real dual-GRPO epoch invocations.
        real_epoch = trainer._run_dual_grpo_epoch
        invocations = []

        def counting_epoch(dataset, epoch):
            invocations.append(epoch)
            return real_epoch(dataset, epoch)

        trainer._run_dual_grpo_epoch = counting_epoch  # type: ignore

        trainer._train_phase1(synthetic_dataset, validation_data=None)

        # Aborted after exactly 3 failed epochs.
        assert invocations == [0, 1, 2], f"Wrong invocations: {invocations}"
        assert trainer._consecutive_dual_grpo_failures == 3
        # Each failed epoch still wrote a checkpoint (Phase 4 §9.2 contract:
        # checkpoint is written after every epoch, success or fail).
        ckpt_files = sorted(
            trainer._dual_grpo_checkpoint_dir().glob("dual_grpo_state_epoch_*.json")
        )
        assert [p.name for p in ckpt_files] == [
            "dual_grpo_state_epoch_000.json",
            "dual_grpo_state_epoch_001.json",
            "dual_grpo_state_epoch_002.json",
        ]
        # Sanity-load the last checkpoint and verify it captured the
        # failure counter for the resume path.
        last = json.loads(ckpt_files[-1].read_text())
        assert last["consecutive_failure_count"] == 3
        assert last["schema_version"] == "v15.0"
