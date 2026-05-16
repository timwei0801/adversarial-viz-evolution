"""v15 Phase 1 — bug-prevention scaffolding tests.

Covers (per master spec §6, mapped to §4 trap prevention):

* GRPOWorkerResult schema (master spec §4 trap 2):
    - from_dict with known keys
    - from_dict with unknown keys (warning + drop)
    - to_dict round-trip
    - from_dict rejects non-dict input
    - schema_version constant exposed

* AdversarialTrainer._resolve_prior_adapter helper (master spec §4 trap 1):
    - red: returns ``_red_grpo_last_adapter_path`` when it exists on disk
    - red: falls through to coldstart when last not set
    - blue: mirror of red
    - returns None when neither path exists on disk
    - raises ValueError on unknown agent string

* AdversarialTrainer._switch_blue_agent_model short-circuit (master spec §4 trap 3):
    - dual_grpo mode: short-circuits, vLLM register_adapter NOT called
    - grpo mode (Phase 0 stress test): also short-circuits
    - sft mode: falls through to existing path

* End-to-end yaml wiring (master spec §6.3 DoD):
    - v14b production yaml still loads and produces training_mode="grpo"
    - minimal v15 yaml with top-level training_mode=dual_grpo wires
      every new TrainerConfig field
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from loguru import logger

from src.training.grpo_result_schema import (
    SCHEMA_VERSION,
    GRPOWorkerResult,
)
from src.training.trainer import AdversarialTrainer, TrainerConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def trainer_config(tmp_path):
    """Minimal TrainerConfig that won't try to touch external services."""
    return TrainerConfig(
        phase1_epochs=1,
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
    )


@pytest.fixture
def trainer(trainer_config):
    """Real AdversarialTrainer instance (no GPU work happens in __init__)."""
    return AdversarialTrainer(config=trainer_config)


@pytest.fixture
def fake_adapter_dir(tmp_path):
    """Existing on-disk dir to simulate a saved LoRA adapter."""
    d = tmp_path / "fake_adapter_dir"
    d.mkdir()
    return d


# ---------------------------------------------------------------------------
# GRPOWorkerResult schema tests (master spec §4 trap 2)
# ---------------------------------------------------------------------------


class TestGRPOWorkerResultSchema:
    """Schema round-trip and unknown-key warning behaviour."""

    def test_schema_version_constant(self):
        assert SCHEMA_VERSION == "v15.0"
        assert GRPOWorkerResult().schema_version == SCHEMA_VERSION

    def test_from_dict_all_known_keys(self):
        """from_dict populates all known fields and emits no warning."""
        payload = {
            "success": True,
            "schema_version": "v15.0",
            "adapter_path": "/tmp/abc",
            "train_runtime": 12.5,
            "training_loss": 0.123,
            "lora_delta": 1.5e-5,
            "vram_peak_gb": 14.1,
            "reward_mean": 0.42,
            "reward_std": 0.07,
            "parse_success_rate": 0.83,
            "per_completion_combos": [["truncated_axis"], []],
            "per_completion_predictions": [],
            "per_completion_attacks": [],
            "per_completion_brier_scores": [],
            # v14 compat fields the v14b Red worker actually writes
            "model_name": "Qwen2.5-VL-3B-Instruct",
            "num_prompts": 5,
            "max_steps": 1,
            "group_size": 8,
            "reward_mode": "full",
            "parse_stats": {"total": 8, "success": 7},
            "step_rewards": [{"mean": 0.42, "n": 8}],
            "grpo_beta": 0.04,
            "blue_mode": "real",
            "blue_real_critiques": 5,
            "blue_fallback_critiques": 3,
            "per_completion_fields": [["y_axis.min_value"], []],
        }
        captured: list = []
        handler_id = logger.add(lambda m: captured.append(m), level="WARNING")
        try:
            r = GRPOWorkerResult.from_dict(payload)
        finally:
            logger.remove(handler_id)

        assert r.success is True
        assert r.adapter_path == "/tmp/abc"
        assert r.reward_mean == 0.42
        assert r.per_completion_combos == [["truncated_axis"], []]
        assert r.model_name == "Qwen2.5-VL-3B-Instruct"
        assert r.blue_real_critiques == 5
        assert r.per_completion_fields == [["y_axis.min_value"], []]
        # No unknown-key warning for v14b-shaped payload
        assert not any("unknown keys" in str(m) for m in captured), (
            f"Unexpected warnings: {captured}"
        )

    def test_from_dict_unknown_keys_warn_and_drop(self):
        """Unknown keys trigger a loguru warning and are dropped."""
        payload = {
            "success": True,
            "adapter_path": "/tmp/abc",
            "totally_new_field": 123,  # not in schema
            "another_drifted": "oops",
        }
        captured: list = []
        handler_id = logger.add(lambda m: captured.append(m), level="WARNING")
        try:
            r = GRPOWorkerResult.from_dict(payload)
        finally:
            logger.remove(handler_id)

        # Known keys still populated
        assert r.success is True
        assert r.adapter_path == "/tmp/abc"
        # Unknown keys not on the dataclass
        assert not hasattr(r, "totally_new_field")
        # Warning fired and mentions the dropped keys
        warn_text = "\n".join(str(m) for m in captured)
        assert "unknown keys" in warn_text
        assert "totally_new_field" in warn_text
        assert "another_drifted" in warn_text

    def test_to_dict_round_trip_preserves_data(self):
        """to_dict ↔ from_dict round-trip preserves every field."""
        orig = GRPOWorkerResult(
            success=True,
            adapter_path="/tmp/x",
            reward_mean=0.5,
            per_completion_combos=[["color_manipulation"]],
            parse_stats={"a": 1},
            blue_mode="keyword",
        )
        d = orig.to_dict()
        # JSON-safe (no non-serialisable types)
        import json
        roundtripped = GRPOWorkerResult.from_dict(json.loads(json.dumps(d)))
        assert roundtripped == orig

    def test_from_dict_rejects_non_dict(self):
        """from_dict must reject non-dict input rather than silently producing junk."""
        with pytest.raises(TypeError):
            GRPOWorkerResult.from_dict([1, 2, 3])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# _resolve_prior_adapter helper tests (master spec §4 trap 1)
# ---------------------------------------------------------------------------


class TestResolvePriorAdapter:
    """Adapter-chaining resolution for both Red and Blue agents."""

    def test_red_returns_last_when_disk_path_exists(
        self, trainer, fake_adapter_dir
    ):
        trainer._red_grpo_last_adapter_path = str(fake_adapter_dir)
        # Mock finetuner so the second branch can't accidentally win
        trainer.red_lora_finetuner = MagicMock(coldstart_adapter_path=None)
        assert trainer._resolve_prior_adapter("red") == str(fake_adapter_dir)

    def test_red_falls_through_to_coldstart(self, trainer, fake_adapter_dir):
        # No last-path set
        trainer._red_grpo_last_adapter_path = None
        # Coldstart points to an existing dir
        finetuner = MagicMock()
        finetuner.coldstart_adapter_path = str(fake_adapter_dir)
        trainer.red_lora_finetuner = finetuner
        assert trainer._resolve_prior_adapter("red") == str(fake_adapter_dir)

    def test_blue_mirror_of_red(self, trainer, fake_adapter_dir):
        """Blue uses its own ``_blue_grpo_last_adapter_path`` (not Red's)."""
        trainer._red_grpo_last_adapter_path = None
        trainer._blue_grpo_last_adapter_path = str(fake_adapter_dir)
        # Even with Blue coldstart set, last should win.
        finetuner = MagicMock()
        finetuner.coldstart_adapter_path = "/nonexistent/never/use"
        trainer.lora_finetuner = finetuner
        assert trainer._resolve_prior_adapter("blue") == str(fake_adapter_dir)

    def test_returns_none_when_neither_exists(self, trainer, tmp_path):
        """tmp_path-only paths that don't exist on disk → None."""
        trainer._red_grpo_last_adapter_path = str(tmp_path / "does_not_exist")
        finetuner = MagicMock()
        finetuner.coldstart_adapter_path = str(tmp_path / "also_missing")
        trainer.red_lora_finetuner = finetuner
        assert trainer._resolve_prior_adapter("red") is None

    def test_unknown_agent_raises(self, trainer):
        with pytest.raises(ValueError, match="unknown agent"):
            trainer._resolve_prior_adapter("invalid")


# ---------------------------------------------------------------------------
# _switch_blue_agent_model short-circuit tests (master spec §4 trap 3)
# ---------------------------------------------------------------------------


class TestSwitchBlueAgentModelShortCircuit:
    """v15 Phase 1 — Blue switch must mirror Red's GRPO short-circuit.

    The pre-v15 code called ``llm_client.register_adapter`` even when no
    vLLM server was running (Bug E: 4-minute hang). v15 must skip that
    call entirely in both ``grpo`` and ``dual_grpo`` modes.
    """

    def _make_vllm_client(self):
        from src.llm.vllm_client import VLLMClient

        client = MagicMock(spec=VLLMClient)
        client.model = "Qwen/Qwen2.5-VL-7B-Instruct"

        # asyncio.run needs an awaitable. AsyncMock returns a coroutine when
        # called, satisfying the SFT-mode fall-through path. The short-circuit
        # tests only assert .assert_not_called(), which works for either kind.
        async def _async_register(*args, **kwargs):
            return None

        client.register_adapter = MagicMock(side_effect=_async_register)
        return client

    def test_short_circuit_in_dual_grpo_mode(self, trainer):
        trainer.config.training_mode = "dual_grpo"
        client = self._make_vllm_client()
        trainer.blue_agent._llm_client = client

        trainer._switch_blue_agent_model(
            "new-adapter", adapter_path="/tmp/blue_adapter"
        )

        # The short-circuit must NOT touch the vLLM client at all.
        client.register_adapter.assert_not_called()
        # Blue agent's model field unchanged.
        assert client.model == "Qwen/Qwen2.5-VL-7B-Instruct"

    def test_short_circuit_in_grpo_mode(self, trainer):
        """Phase 0 stress test path also flows through this helper."""
        trainer.config.training_mode = "grpo"
        client = self._make_vllm_client()
        trainer.blue_agent._llm_client = client

        trainer._switch_blue_agent_model(
            "new-adapter", adapter_path="/tmp/blue_adapter"
        )

        client.register_adapter.assert_not_called()
        assert client.model == "Qwen/Qwen2.5-VL-7B-Instruct"

    def test_sft_mode_falls_through(self, trainer):
        """SFT mode must continue to do the actual model swap."""
        trainer.config.training_mode = "sft"
        client = self._make_vllm_client()
        trainer.blue_agent._llm_client = client

        trainer._switch_blue_agent_model(
            "new-adapter", adapter_path="/tmp/blue_adapter"
        )

        # SFT path actually invokes register_adapter when adapter_path given.
        client.register_adapter.assert_called_once()
        # And mutates the client model field.
        assert client.model == "new-adapter"


# ---------------------------------------------------------------------------
# _switch_red_agent_model short-circuit (mirror of Blue trap 3) — added after
# v15 Phase 7a dry-run revealed that the Red switch only short-circuited on
# training_mode == "grpo", not "dual_grpo", and vLLM register_adapter hung
# trying to talk to a server that wasn't running.
# ---------------------------------------------------------------------------


class TestSwitchRedAgentModelShortCircuit:
    """Red switch must skip vLLM register_adapter in grpo / dual_grpo modes."""

    def _make_red_with_vllm(self, trainer):
        from src.llm.vllm_client import VLLMClient

        client = MagicMock(spec=VLLMClient)
        client.model = "Qwen/Qwen2.5-VL-3B-Instruct"

        async def _async_register(*args, **kwargs):
            return None

        client.register_adapter = MagicMock(side_effect=_async_register)

        manipulator = MagicMock()
        manipulator.llm_client = client
        trainer.red_agent._freeform_manipulator = manipulator
        return client

    def test_short_circuit_in_dual_grpo_mode(self, trainer):
        trainer.config.training_mode = "dual_grpo"
        client = self._make_red_with_vllm(trainer)

        trainer._switch_red_agent_model(
            "new-adapter", adapter_path="/tmp/red_adapter"
        )

        client.register_adapter.assert_not_called()
        assert client.model == "Qwen/Qwen2.5-VL-3B-Instruct"

    def test_short_circuit_in_grpo_mode(self, trainer):
        trainer.config.training_mode = "grpo"
        client = self._make_red_with_vllm(trainer)

        trainer._switch_red_agent_model(
            "new-adapter", adapter_path="/tmp/red_adapter"
        )

        client.register_adapter.assert_not_called()
        assert client.model == "Qwen/Qwen2.5-VL-3B-Instruct"


# ---------------------------------------------------------------------------
# End-to-end yaml wiring (master spec §6.3 DoD #6)
# ---------------------------------------------------------------------------


class TestYamlWiringRegression:
    """Yaml → create_trainer_config → TrainerConfig attribute round-trip."""

    def test_v14b_yaml_still_loads(self):
        """Real v14b yaml must produce a valid TrainerConfig with no regression."""
        from experiments.exp7_vl7b_adversarial import create_trainer_config

        yaml_path = (
            Path(__file__).resolve().parents[1]
            / "experiments"
            / "configs"
            / "exp14_grpo_full.yaml"
        )
        cfg = yaml.safe_load(yaml_path.read_text())
        tc = create_trainer_config(cfg, seed=42)

        # v14b sets training_mode under reward: — that path must still win.
        assert tc.training_mode == "grpo"
        # v14b reward.grpo_max_completion_length = 512 (Bug L fix)
        assert tc.grpo_max_completion_length == 512
        # v15 Red mirror defaults to v14 grpo_* when unset
        assert tc.red_grpo_group_size == tc.grpo_group_size
        # v15 fixed mix defaults off (v14b doesn't set it)
        assert tc.curriculum_use_fixed_mix is False
        # v15 adapter swap defaults populated
        assert tc.adapter_swap_max_retries == 2
        assert tc.adapter_swap_startup_timeout == 120.0

    def test_minimal_v15_yaml_wires_new_fields(self, tmp_path):
        """A minimal v15 yaml with new top-level fields wires everything."""
        from experiments.exp7_vl7b_adversarial import create_trainer_config

        # Build a minimal v15-shaped yaml as a dict (the loader doesn't care
        # whether it came from a file or in-memory).
        v15_cfg = {
            "experiment": {"name": "exp15_phase1_test"},
            "training": {"phase1_epochs": 1, "phase1_episodes_per_epoch": 1},
            "training_mode": "dual_grpo",  # top-level v15 placement
            "reward": {
                "blue_grpo_group_size": 8,
                "blue_grpo_temperature": 0.7,
                "blue_grpo_beta": 0.10,
                "blue_grpo_max_completion_length": 512,
                "blue_grpo_reward_alpha": 0.6,
                "blue_grpo_reward_beta": 0.4,
            },
            "curriculum": {
                "use_dynamic": False,
                "use_fixed_mix": True,
                "fixed_mix_l1": 0.30,
                "fixed_mix_l2": 0.50,
                "fixed_mix_l3": 0.20,
            },
            "adapter_swap": {
                "max_retries": 3,
                "shutdown_timeout_sec": 45.0,
                "startup_timeout_sec": 90.0,
                "gpu_release_timeout_sec": 20.0,
            },
            "logging": {"use_wandb": False},
            "output": {"base_dir": str(tmp_path / "v15_out")},
        }
        tc = create_trainer_config(v15_cfg, seed=42)

        # Top-level training_mode wins over (absent) reward.training_mode
        assert tc.training_mode == "dual_grpo"
        # Blue GRPO fields
        assert tc.blue_grpo_group_size == 8
        assert tc.blue_grpo_temperature == 0.7
        assert tc.blue_grpo_beta == 0.10
        assert tc.blue_grpo_max_completion_length == 512
        assert tc.blue_grpo_reward_alpha == 0.6
        assert tc.blue_grpo_reward_beta == 0.4
        # Fixed curriculum mix
        assert tc.curriculum_use_fixed_mix is True
        assert tc.fixed_mix_l1 == 0.30
        assert tc.fixed_mix_l2 == 0.50
        assert tc.fixed_mix_l3 == 0.20
        # AdapterSwapManager
        assert tc.adapter_swap_max_retries == 3
        assert tc.adapter_swap_shutdown_timeout == 45.0
        assert tc.adapter_swap_startup_timeout == 90.0
        assert tc.adapter_swap_gpu_release_timeout == 20.0
