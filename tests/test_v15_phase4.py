"""v15 Phase 4 — failure recovery + state checkpoint tests.

Covers (per master spec §9 + handoff prompt):

* Checkpoint write/read round-trip — single epoch + latest-checkpoint
  resolution across multiple epoch files.
* Resume with missing-on-disk adapter — loud warning, sets field to None.
* Per-phase failure injection:
    - Red worker crash → red_skipped=True, blue_skipped=True (no new
      attacks), consecutive_failure_count incremented, no adapter chain
      poisoning.
    - Blue worker crash → red ok, blue_skipped=True, Blue chain unchanged,
      consecutive_failure_count incremented.
    - AdapterSwapManager.start_server failure → dual_grpo_blue_server_healthy
      False, blue_server_needs_recovery=True, consecutive_failure_count
      NOT incremented (infra ≠ training).
* Successful epoch after partial failures → counter reset to 0.
* 3 consecutive failures → ``_train_phase1`` aborts early (loop runs
  exactly 3 epochs, then breaks).
* Atomic checkpoint write — injected ``os.rename`` failure leaves no
  partial JSON on disk.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.training.trainer import AdversarialTrainer, TrainerConfig

# ---------------------------------------------------------------------------
# Fixtures (small variant of Phase 3 fixtures — duplicated here so Phase 4
# stays self-contained and we don't have to import private helpers across
# test modules).
# ---------------------------------------------------------------------------


@pytest.fixture
def dual_grpo_trainer(tmp_path):
    """AdversarialTrainer in dual_grpo mode with mocked workers + manager."""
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
def synthetic_dataset():
    return pd.DataFrame(
        {
            "x": ["a", "b", "c", "d"] * 5,
            "y": list(range(20)),
        }
    )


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
# Section A — Checkpoint write/read round-trip
# ---------------------------------------------------------------------------


class TestCheckpointRoundTrip:
    def test_write_then_resume_returns_next_epoch(self, dual_grpo_trainer, tmp_path):
        """Write a checkpoint at epoch 5 → resume returns 6 + state restored."""
        # Set state that the checkpoint should capture.
        red_dir = tmp_path / "red_v5"
        red_dir.mkdir()
        blue_dir = tmp_path / "blue_v5"
        blue_dir.mkdir()

        dual_grpo_trainer._red_grpo_last_adapter_path = str(red_dir)
        dual_grpo_trainer._blue_grpo_last_adapter_path = str(blue_dir)
        dual_grpo_trainer._consecutive_dual_grpo_failures = 1

        epoch_metrics = {
            "epoch": 5,
            "red_reward_mean": 0.42,
            "blue_reward_mean": 0.81,
        }
        ckpt_path = dual_grpo_trainer._checkpoint_dual_grpo_state(5, epoch_metrics)
        assert ckpt_path.exists()
        assert ckpt_path.name == "dual_grpo_state_epoch_005.json"

        # Sanity: file is real JSON, has the spec keys.
        with open(ckpt_path) as f:
            state = json.load(f)
        for key in (
            "epoch",
            "timestamp",
            "red_adapter_path",
            "blue_adapter_path",
            "red_grpo_last_adapter_path",
            "blue_grpo_last_adapter_path",
            "blue_server_adapter_path_active",
            "wandb_run_id",
            "consecutive_failure_count",
            "results_so_far",
            "schema_version",
        ):
            assert key in state, f"missing checkpoint key: {key}"
        assert state["epoch"] == 5
        assert state["schema_version"] == "v15.0"
        assert state["consecutive_failure_count"] == 1

        # Clear state, then resume — verify restore.
        dual_grpo_trainer._red_grpo_last_adapter_path = None
        dual_grpo_trainer._blue_grpo_last_adapter_path = None
        dual_grpo_trainer._consecutive_dual_grpo_failures = 0

        next_epoch = dual_grpo_trainer._resume_dual_grpo_from_checkpoint()
        assert next_epoch == 6
        assert dual_grpo_trainer._red_grpo_last_adapter_path == str(red_dir)
        assert dual_grpo_trainer._blue_grpo_last_adapter_path == str(blue_dir)
        assert dual_grpo_trainer._consecutive_dual_grpo_failures == 1

    def test_latest_checkpoint_resolution_picks_highest_epoch(
        self, dual_grpo_trainer, tmp_path
    ):
        """Write epoch 3 + 5; resume picks epoch 5 (returns 6)."""
        red_dir = tmp_path / "red_dir"
        red_dir.mkdir()
        blue_dir = tmp_path / "blue_dir"
        blue_dir.mkdir()

        # Write epoch 3 then epoch 5 (also testing that picking is NOT
        # by mtime — but here we just verify order).
        dual_grpo_trainer._red_grpo_last_adapter_path = str(red_dir)
        dual_grpo_trainer._blue_grpo_last_adapter_path = str(blue_dir)

        dual_grpo_trainer._checkpoint_dual_grpo_state(3, {"epoch": 3})
        dual_grpo_trainer._checkpoint_dual_grpo_state(5, {"epoch": 5})

        next_epoch = dual_grpo_trainer._resume_dual_grpo_from_checkpoint()
        assert next_epoch == 6  # 5 + 1

    def test_resume_with_no_checkpoints_returns_none(self, dual_grpo_trainer):
        """Empty / missing checkpoint dir → resume returns None."""
        next_epoch = dual_grpo_trainer._resume_dual_grpo_from_checkpoint()
        assert next_epoch is None


# ---------------------------------------------------------------------------
# Section B — Resume with missing-on-disk adapter
# ---------------------------------------------------------------------------


class TestResumeMissingAdapter:
    def test_missing_red_adapter_path_is_cleared_with_warning(
        self, dual_grpo_trainer, tmp_path, caplog
    ):
        """Checkpoint references a Red adapter path that no longer exists
        on disk → resume logs warning + sets field to None so Phase 1's
        ``_resolve_prior_adapter`` falls back to coldstart."""
        ghost_red = tmp_path / "ghost_red_v5"  # does NOT mkdir
        real_blue = tmp_path / "real_blue_v5"
        real_blue.mkdir()

        dual_grpo_trainer._red_grpo_last_adapter_path = str(ghost_red)
        dual_grpo_trainer._blue_grpo_last_adapter_path = str(real_blue)

        dual_grpo_trainer._checkpoint_dual_grpo_state(
            5, {"epoch": 5, "red_reward_mean": 0.4}
        )

        # Wipe state and resume.
        dual_grpo_trainer._red_grpo_last_adapter_path = None
        dual_grpo_trainer._blue_grpo_last_adapter_path = None

        with patch("src.training.trainer.logger") as mock_logger:
            next_epoch = dual_grpo_trainer._resume_dual_grpo_from_checkpoint()

        assert next_epoch == 6
        assert dual_grpo_trainer._red_grpo_last_adapter_path is None  # ghost cleared
        assert dual_grpo_trainer._blue_grpo_last_adapter_path == str(real_blue)
        # Loud warning about missing path.
        warning_calls = [
            c
            for c in mock_logger.warning.call_args_list
            if "no longer exists" in str(c)
        ]
        assert len(warning_calls) >= 1


# ---------------------------------------------------------------------------
# Section C — Red worker crash → Blue skipped
# ---------------------------------------------------------------------------


class TestRedWorkerCrash:
    def test_red_crash_skips_blue_and_increments_failures(
        self, dual_grpo_trainer, synthetic_dataset
    ):
        mgr = _patched_manager(dual_grpo_trainer)
        _patch_red_prompts(dual_grpo_trainer)

        dual_grpo_trainer._red_grpo_last_adapter_path = "/tmp/prior_red"
        dual_grpo_trainer._blue_grpo_last_adapter_path = "/tmp/prior_blue"
        dual_grpo_trainer._consecutive_dual_grpo_failures = 0

        dual_grpo_trainer.red_lora_finetuner.train_grpo.side_effect = RuntimeError(
            "red worker exploded"
        )

        out = dual_grpo_trainer._run_dual_grpo_epoch(synthetic_dataset, epoch=0)

        # Red caught, Blue auto-skipped.
        assert out["red_skipped"] is True
        assert "red worker exploded" in (out.get("red_error") or "")
        assert out["blue_skipped"] is True
        # No new attacks built → Blue worker never invoked.
        dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue.assert_not_called()
        # No swap performed (Red was skipped so BlueServer wasn't stopped).
        mgr.stop_server.assert_not_called()
        mgr.start_server.assert_not_called()
        # Adapter chain pointers unchanged.
        assert dual_grpo_trainer._red_grpo_last_adapter_path == "/tmp/prior_red"
        assert dual_grpo_trainer._blue_grpo_last_adapter_path == "/tmp/prior_blue"
        # Consecutive-failure counter bumped to 1.
        assert dual_grpo_trainer._consecutive_dual_grpo_failures == 1


# ---------------------------------------------------------------------------
# Section D — Blue worker crash → Red succeeds, Blue skipped
# ---------------------------------------------------------------------------


class TestBlueWorkerCrash:
    def test_blue_crash_red_ok_blue_chain_unchanged(
        self, dual_grpo_trainer, synthetic_dataset, tmp_path
    ):
        mgr = _patched_manager(dual_grpo_trainer)
        _patch_red_prompts(dual_grpo_trainer)

        dual_grpo_trainer._red_grpo_last_adapter_path = None
        dual_grpo_trainer._blue_grpo_last_adapter_path = "/tmp/prior_blue"
        dual_grpo_trainer._consecutive_dual_grpo_failures = 0

        attacks = _attack_paths(tmp_path / "ep0", 2)
        red_result = _make_red_result(
            epoch=0, adapter_path="/tmp/red_v0", attack_paths=attacks
        )
        dual_grpo_trainer.red_lora_finetuner.train_grpo.return_value = red_result
        dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue.side_effect = (
            RuntimeError("blue worker OOM")
        )

        out = dual_grpo_trainer._run_dual_grpo_epoch(synthetic_dataset, epoch=0)

        # Red ok.
        assert out["red_skipped"] is False
        # Blue skipped due to worker exception.
        assert out["blue_skipped"] is True
        assert "blue worker OOM" in (out.get("blue_error") or "")
        # Red adapter chain updated (Red succeeded).
        assert dual_grpo_trainer._red_grpo_last_adapter_path == "/tmp/red_v0"
        # Blue adapter chain unchanged (Blue failed).
        assert dual_grpo_trainer._blue_grpo_last_adapter_path == "/tmp/prior_blue"
        # Consecutive-failure counter bumped to 1 (Blue counts as a failure).
        assert dual_grpo_trainer._consecutive_dual_grpo_failures == 1


# ---------------------------------------------------------------------------
# Section E — start_server failure → recovery flag set, NO counter increment
# ---------------------------------------------------------------------------


class TestStartServerFailure:
    def test_swap_failure_sets_recovery_flag_no_counter_bump(
        self, dual_grpo_trainer, synthetic_dataset, tmp_path
    ):
        """Red + Blue both succeed but AdapterSwapManager.start_server
        returns success=False → server marked unhealthy + recovery flag
        set + consecutive_failure_count UNCHANGED (infra, not training)."""
        mgr = _patched_manager(dual_grpo_trainer, start_success=False)
        _patch_red_prompts(dual_grpo_trainer)

        dual_grpo_trainer._consecutive_dual_grpo_failures = 0

        attacks = _attack_paths(tmp_path / "ep0", 2)
        dual_grpo_trainer.red_lora_finetuner.train_grpo.return_value = _make_red_result(
            epoch=0, adapter_path="/tmp/red_v0", attack_paths=attacks
        )
        dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue.return_value = (
            _make_blue_result(epoch=0, adapter_path="/tmp/blue_v0")
        )

        out = dual_grpo_trainer._run_dual_grpo_epoch(synthetic_dataset, epoch=0)

        assert out["red_skipped"] is False
        assert out["blue_skipped"] is False
        # The infra failure surfaces in two ways:
        assert out["dual_grpo_blue_server_healthy"] is False
        assert out["blue_server_needs_recovery"] is True
        assert dual_grpo_trainer._blue_server_needs_recovery is True
        # AND it does NOT count as a training failure.
        assert dual_grpo_trainer._consecutive_dual_grpo_failures == 0


# ---------------------------------------------------------------------------
# Section F — 3 consecutive failures abort _train_phase1 early
# ---------------------------------------------------------------------------


class TestThreeConsecutiveFailuresAbort:
    def test_three_consecutive_red_crashes_abort_loop(
        self, dual_grpo_trainer, synthetic_dataset
    ):
        """Three consecutive Red crashes → ``_train_phase1`` breaks early
        (no 4th epoch). Verified via ``_run_dual_grpo_epoch`` call count."""
        # Mock the inner epoch to always crash Red — but we need the
        # ``_consecutive_dual_grpo_failures`` increment + checkpoint write
        # to happen, so we drive through the real method.
        _patch_red_prompts(dual_grpo_trainer)
        dual_grpo_trainer.red_lora_finetuner.train_grpo.side_effect = RuntimeError(
            "red worker exploded (always)"
        )
        # Need adapter_swap_manager wired even though Red-skipped path
        # won't call it — keeps _ensure_adapter_swap_manager from running.
        _patched_manager(dual_grpo_trainer)

        # Wrap the real method so we can count invocations.
        real_epoch = dual_grpo_trainer._run_dual_grpo_epoch
        call_counter = {"n": 0}

        def counting_epoch(dataset, epoch):
            call_counter["n"] += 1
            return real_epoch(dataset, epoch)

        dual_grpo_trainer._run_dual_grpo_epoch = counting_epoch  # type: ignore

        # _train_phase1 has many side-effects; stub the cosmetic bits.
        dual_grpo_trainer.curriculum.update = MagicMock(
            return_value=MagicMock(value="stay")
        )
        dual_grpo_trainer.log_manager.log_epoch = MagicMock()
        dual_grpo_trainer.log_manager.save_episode_logs = MagicMock()
        dual_grpo_trainer.config.phase1_epochs = 10  # plenty of room

        dual_grpo_trainer._train_phase1(synthetic_dataset, validation_data=None)

        # Should have exited after exactly 3 failed epochs.
        assert call_counter["n"] == 3
        assert dual_grpo_trainer._consecutive_dual_grpo_failures == 3


# ---------------------------------------------------------------------------
# Section G — Successful epoch resets the consecutive-failure counter
# ---------------------------------------------------------------------------


class TestSuccessResetsCounter:
    def test_success_after_two_failures_resets_counter(
        self, dual_grpo_trainer, synthetic_dataset, tmp_path
    ):
        """Pre-set counter=2; run a successful epoch → counter back to 0."""
        mgr = _patched_manager(dual_grpo_trainer)
        _patch_red_prompts(dual_grpo_trainer)

        dual_grpo_trainer._consecutive_dual_grpo_failures = 2

        attacks = _attack_paths(tmp_path / "ep0", 2)
        dual_grpo_trainer.red_lora_finetuner.train_grpo.return_value = _make_red_result(
            epoch=0, adapter_path="/tmp/red_v0", attack_paths=attacks
        )
        dual_grpo_trainer.blue_lora_finetuner.train_grpo_blue.return_value = (
            _make_blue_result(epoch=0, adapter_path="/tmp/blue_v0")
        )

        out = dual_grpo_trainer._run_dual_grpo_epoch(synthetic_dataset, epoch=0)
        assert out["red_skipped"] is False
        assert out["blue_skipped"] is False
        assert dual_grpo_trainer._consecutive_dual_grpo_failures == 0


# ---------------------------------------------------------------------------
# Section H — Atomic checkpoint write (rename failure leaves no partial file)
# ---------------------------------------------------------------------------


class TestAtomicCheckpointWrite:
    def test_rename_failure_leaves_no_partial_json(self, dual_grpo_trainer, tmp_path):
        """Inject ``os.rename`` failure mid-write → final path absent, tmp
        sibling may still exist (cleanup-able) but the real .json never
        materialises in half-written form."""
        red_dir = tmp_path / "red_v0"
        red_dir.mkdir()
        dual_grpo_trainer._red_grpo_last_adapter_path = str(red_dir)

        with patch("src.training.trainer.os.rename", side_effect=OSError("disk full")):
            with pytest.raises(OSError, match="disk full"):
                dual_grpo_trainer._checkpoint_dual_grpo_state(
                    0, {"epoch": 0, "red_reward_mean": 0.3}
                )

        ckpt_dir = dual_grpo_trainer._dual_grpo_checkpoint_dir()
        final_path = ckpt_dir / "dual_grpo_state_epoch_000.json"
        # Real final path was never created because rename failed.
        assert not final_path.exists()
