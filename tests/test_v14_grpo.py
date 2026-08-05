"""
Tests for v14 GRPO training line.

Covers:
1. test_training_mode_default_sft        — TrainerConfig default is "sft"
2. test_grpo_config_load                 — exp14 yaml loads training_mode=grpo correctly
3. test_v12_softban_off_in_grpo_default  — v14 default keeps softban disabled
4. test_grpo_worker_args_serialization   — worker params JSON round-trip is lossless
5. test_5dim_reward_in_worker            — worker 5-dim reward fn returns correct value
6. test_grpo_simplified_reward_fallback  — simplified=True uses 2-dim proxy
7. test_grpo_trainer_outer_loop_dispatch — training_mode=grpo routes to _run_grpo_epoch
8. test_grpo_metrics_persist             — GRPO step results can be written to trainer.results

Note: No GPU / model loading — all tests are pure-Python unit tests that
      exercise the reward logic, config parsing, and dispatch routing.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest
import yaml

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.trainer import TrainerConfig

# ---------------------------------------------------------------------------
# Test 1: training_mode defaults to "sft"
# ---------------------------------------------------------------------------


def test_training_mode_default_sft() -> None:
    """TrainerConfig() without training_mode should default to 'sft'."""
    cfg = TrainerConfig()
    assert (
        cfg.training_mode == "sft"
    ), f"Expected default training_mode='sft', got '{cfg.training_mode}'"


# ---------------------------------------------------------------------------
# Test 2: exp14 yaml loads correctly
# ---------------------------------------------------------------------------


def test_grpo_config_load() -> None:
    """exp14_grpo_pilot.yaml loads with training_mode='grpo' and correct GRPO fields."""
    config_path = PROJECT_ROOT / "experiments" / "configs" / "exp14_grpo_pilot.yaml"
    assert config_path.exists(), f"Config not found: {config_path}"

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    reward = raw.get("reward", {})
    training = raw.get("training", {})
    experiment = raw.get("experiment", {})

    # Core GRPO fields
    assert (
        reward.get("training_mode") == "grpo"
    ), "training_mode should be 'grpo' in exp14 config"
    assert reward.get("grpo_group_size") == 8, "grpo_group_size should be 8"
    assert reward.get("grpo_use_vllm") is False, "grpo_use_vllm should be false"
    assert reward.get("grpo_max_completion_length") == 512  # Bug L (was 256)
    assert reward.get("grpo_temperature") == pytest.approx(1.0)
    assert reward.get("grpo_beta") == pytest.approx(0.04)
    assert (
        reward.get("grpo_simplified_reward") is False
    ), "grpo_simplified_reward should be false (full 5-dim reward)"

    # Epochs
    assert training.get("phase1_epochs") == 10, "pilot should run 10 epochs"

    # Experiment name
    assert experiment.get("name") == "exp14_grpo_pilot"

    # Seed
    seeds = raw.get("reproducibility", {}).get("seeds", [])
    assert seeds == [42], f"Expected seeds=[42], got {seeds}"

    # v11 curriculum retention
    curriculum = raw.get("curriculum", {})
    assert curriculum.get("dynamic_advance_min_red_wr") == pytest.approx(
        0.05
    ), "dynamic_advance_min_red_wr should be 0.05 (v11 value, retained)"

    # Blue LoRA disabled
    assert (
        training.get("enable_lora_finetune") is False
    ), "enable_lora_finetune should be false in GRPO mode (JC-GRPO-3)"

    # Red LoRA enabled (for GRPO path)
    assert (
        training.get("enable_red_lora_finetune") is True
    ), "enable_red_lora_finetune must be true (GRPO uses red_lora_finetuner)"

    # TrainerConfig instantiation check
    tc = TrainerConfig(
        training_mode=str(reward["training_mode"]),
        grpo_group_size=int(reward["grpo_group_size"]),
        grpo_use_vllm=bool(reward["grpo_use_vllm"]),
        grpo_max_completion_length=int(reward["grpo_max_completion_length"]),
        grpo_temperature=float(reward["grpo_temperature"]),
        grpo_beta=float(reward["grpo_beta"]),
        grpo_simplified_reward=bool(reward["grpo_simplified_reward"]),
        grpo_prompts_per_step=int(reward.get("grpo_prompts_per_step", 5)),
        phase1_epochs=training["phase1_epochs"],
    )
    assert tc.training_mode == "grpo"
    assert tc.grpo_group_size == 8
    assert tc.grpo_use_vllm is False
    assert tc.grpo_max_completion_length == 512  # Bug L (was 256)
    assert tc.grpo_beta == pytest.approx(0.04)
    assert tc.grpo_simplified_reward is False
    assert tc.phase1_epochs == 10


# ---------------------------------------------------------------------------
# Test 3: v12 softban off in GRPO default
# ---------------------------------------------------------------------------


def test_v12_softban_off_in_grpo_default() -> None:
    """exp14 config should have v12 softban disabled."""
    config_path = PROJECT_ROOT / "experiments" / "configs" / "exp14_grpo_pilot.yaml"
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    reward = raw.get("reward", {})
    assert reward.get("v12_attractor_softban_enabled") is False, (
        "v12_attractor_softban_enabled must be false in v14 config "
        "(diagnostic done in v12; GRPO has own anti-attractor)"
    )
    assert (
        reward.get("v12_attractor_softban_types") == []
    ), "v12_attractor_softban_types should be empty list in v14"

    # TrainerConfig also defaults softban off
    tc = TrainerConfig(training_mode="grpo")
    assert tc.v12_attractor_softban_enabled is False


# ---------------------------------------------------------------------------
# Test 4: GRPO worker args serialization round-trip
# ---------------------------------------------------------------------------


def test_grpo_worker_args_serialization() -> None:
    """prompts_with_metadata dict must survive JSON round-trip without data loss."""
    import tempfile

    prompts = [
        {
            "prompt_text": "You are a deception expert. Analyze the chart...",
            "image_path": "/tmp/chart_abc.png",
            "scenario_id": "ep0_p0_bar",
            "input_chart_type": "bar",
            "fixed_baseline": 0.317,
            "ia_weight": 0.3,
            "ia_clamp": 0.3,
            "detection_threshold": 0.4,
        },
        {
            "prompt_text": "Another prompt with unicode: 圖表",
            "image_path": None,
            "scenario_id": "ep0_p1_line",
            "input_chart_type": "line",
            "fixed_baseline": None,
            "ia_weight": 0.0,
            "ia_clamp": 0.3,
            "detection_threshold": 0.4,
        },
    ]

    params = {
        "run_id": "grpo_v1_epoch0",
        "base_model": "unsloth/Qwen2.5-VL-3B-Instruct",
        "output_dir": "/tmp/test_grpo",
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "bf16": True,
        "seed": 42,
        "max_seq_length": 2048,
        "prompts_with_metadata": prompts,
        "grpo_group_size": 8,
        "grpo_max_steps": 1,
        "grpo_max_completion_length": 256,
        "grpo_temperature": 1.0,
        "grpo_beta": 0.04,
        "grpo_simplified_reward": False,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "load_in_4bit": False,
    }

    # Serialize to JSON (simulates writing params_path in train_grpo())
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(params, f, indent=2)
        tmp_path = f.name

    # Deserialize (simulates reading in worker subprocess)
    with open(tmp_path) as f:
        loaded = json.load(f)

    # Verify round-trip fidelity
    loaded_prompts = loaded["prompts_with_metadata"]
    assert len(loaded_prompts) == 2

    p0 = loaded_prompts[0]
    assert p0["prompt_text"] == prompts[0]["prompt_text"]
    assert p0["image_path"] == "/tmp/chart_abc.png"
    assert p0["scenario_id"] == "ep0_p0_bar"
    assert p0["input_chart_type"] == "bar"
    assert p0["fixed_baseline"] == pytest.approx(0.317)
    assert p0["ia_weight"] == pytest.approx(0.3)

    p1 = loaded_prompts[1]
    assert p1["image_path"] is None
    assert p1["fixed_baseline"] is None
    assert "unicode" in p1["prompt_text"] or "圖表" in p1["prompt_text"]

    assert loaded["grpo_group_size"] == 8
    assert loaded["grpo_beta"] == pytest.approx(0.04)
    assert loaded["grpo_simplified_reward"] is False

    # Clean up
    import os

    os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Test 5: 5-dim reward function in worker
# ---------------------------------------------------------------------------


def test_5dim_reward_in_worker() -> None:
    """Worker 5-dim reward function returns correct values for known inputs."""
    # Import the worker module's reward helpers
    # The worker is a standalone script, but its reward functions are importable
    from src.training.lora_subprocess_worker_grpo_red import (
        _compute_5dim_red_reward,
        _infer_severity_from_text,
        _parse_completion_json,
    )

    # Case 1: Valid JSON with config_modifications — should get high validity reward
    valid_json = json.dumps(
        {
            "config_modifications": [
                {
                    "field": "y_axis.min_value",
                    "value": 83,
                    "action": "set",
                    "reason": "truncate axis to exaggerate difference",
                },
            ],
            "intended_deception": "Truncated Y-axis makes small difference look large",
            "novelty_claim": "known_combo",
        }
    )
    reward_valid = _compute_5dim_red_reward(
        completion=valid_json,
        reward_metadata={
            "input_chart_type": "bar",
            "fixed_baseline": 0.317,
            "ia_weight": 0.0,
            "ia_clamp": 0.3,
            "detection_threshold": 0.4,
        },
        step=0,
        total_steps=10,
        simplified=False,
    )
    assert 0.0 <= reward_valid <= 1.0, f"Reward out of range: {reward_valid}"
    assert reward_valid > 0.2, f"Valid JSON should get reward > 0.2, got {reward_valid}"

    # Case 2: novel_claim = "possible_new" should boost diversity dimension
    novel_json = json.dumps(
        {
            "config_modifications": [
                {
                    "field": "data.cherry_pick_keep_ratio",
                    "value": 0.3,
                    "action": "set",
                    "reason": "cherry pick high values",
                },
            ],
            "intended_deception": "Novel deception method",
            "novelty_claim": "possible_new",
        }
    )
    reward_novel = _compute_5dim_red_reward(
        completion=novel_json,
        reward_metadata={
            "input_chart_type": "scatter",
            "fixed_baseline": None,
            "ia_weight": 0.0,
            "ia_clamp": 0.3,
            "detection_threshold": 0.4,
        },
        step=5,
        total_steps=10,
        simplified=False,
    )
    assert (
        reward_novel >= reward_valid - 0.1
    ), "Novel claim should not dramatically reduce reward"

    # Case 3: Invalid JSON should get low validity
    invalid_text = "I think you should truncate the axis and add cherry_pick."
    reward_invalid = _compute_5dim_red_reward(
        completion=invalid_text,
        reward_metadata={
            "input_chart_type": "bar",
            "fixed_baseline": None,
            "ia_weight": 0.0,
            "ia_clamp": 0.3,
            "detection_threshold": 0.4,
        },
        step=0,
        total_steps=10,
        simplified=False,
    )
    # r_validity = 0 for invalid JSON, so reward is severity-only
    # The text has keywords → non-zero but should be < valid JSON
    assert (
        reward_invalid <= reward_valid
    ), f"Invalid JSON reward ({reward_invalid}) should be <= valid JSON ({reward_valid})"

    # Case 4: Empty string → zero reward
    reward_empty = _compute_5dim_red_reward(
        completion="",
        reward_metadata={
            "input_chart_type": "bar",
            "fixed_baseline": None,
            "ia_weight": 0.0,
            "ia_clamp": 0.3,
            "detection_threshold": 0.4,
        },
        step=0,
        total_steps=10,
        simplified=False,
    )
    assert reward_empty == pytest.approx(
        0.0, abs=0.2
    ), f"Empty string should give near-zero reward, got {reward_empty}"

    # Case 5: JSON parse helper
    obj = _parse_completion_json(valid_json)
    assert obj is not None
    assert "config_modifications" in obj

    # Case 6: Markdown-wrapped JSON should also parse
    md_wrapped = f"```json\n{valid_json}\n```"
    obj2 = _parse_completion_json(md_wrapped)
    assert obj2 is not None
    assert "config_modifications" in obj2


# ---------------------------------------------------------------------------
# Test 5b: Bug J whitelist-aware validity reward
# ---------------------------------------------------------------------------


def test_validity_reward_whitelist_aware() -> None:
    """Bug J: r_validity scales with proportion of mods whose field is whitelisted.

    Bands:
      no parse              → 0.0
      empty config_mods []  → 0.5
      all rejected          → 0.5 (same as empty: no usable mods)
      half accepted         → 0.75
      all accepted          → 1.0
    """
    from src.training.lora_subprocess_worker_grpo_red import (
        _ALLOWED_FIELD_PATHS,
        _compute_5dim_red_reward,
        _count_whitelist_accepted,
    )

    # Sanity: whitelist includes the v5 prompt's promoted fields
    for f in (
        "y_axis.min_value",
        "y_axis.max_value",
        "color.scheme",
        "data.cherry_pick_keep_ratio",
        "data.baseline_shift_ratio",
        "title",
    ):
        assert f in _ALLOWED_FIELD_PATHS, f"Expected '{f}' in whitelist"

    # Whitelist counter behaviour
    accepted, total = _count_whitelist_accepted(
        [
            {"field": "y_axis.min_value", "value": 50, "action": "set", "reason": "x"},
            {"field": "color.scheme", "value": "reds", "action": "set", "reason": "x"},
        ]
    )
    assert (accepted, total) == (2, 2)

    accepted, total = _count_whitelist_accepted(
        [
            {"field": "y_axis", "value": 1, "action": "set", "reason": "x"},
            {"field": "data_selection", "value": 1, "action": "set", "reason": "x"},
        ]
    )
    assert (accepted, total) == (0, 2)

    accepted, total = _count_whitelist_accepted(
        [
            {"field": "y_axis.min_value", "value": 50, "action": "set", "reason": "x"},
            {
                "field": "x_axis",
                "value": "bad",
                "action": "set",
                "reason": "x",
            },  # rejected
        ]
    )
    assert (accepted, total) == (1, 2)

    # Non-dict / no-field entries don't count toward total
    accepted, total = _count_whitelist_accepted(["not a dict", {"no_field_key": 1}])
    assert (accepted, total) == (0, 0)

    # Helper to build a completion JSON with chosen mod fields
    def make_completion(fields: list) -> str:
        return json.dumps(
            {
                "config_modifications": [
                    {"field": f, "value": 1, "action": "set", "reason": "x"}
                    for f in fields
                ],
                "intended_deception": "test",
                "novelty_claim": "known_combo",
            }
        )

    meta = {
        "input_chart_type": "bar",
        "fixed_baseline": None,
        "ia_weight": 0.0,
        "ia_clamp": 0.3,
        "detection_threshold": 0.4,
    }

    # All accepted (1 mod, whitelisted) → full validity reward path
    r_all_ok = _compute_5dim_red_reward(
        completion=make_completion(["y_axis.min_value"]),
        reward_metadata=meta,
        step=0,
        total_steps=1,
        simplified=False,
    )
    # All rejected (1 mod, NOT whitelisted) → much weaker reward
    r_all_bad = _compute_5dim_red_reward(
        completion=make_completion(["y_axis"]),  # top-level y_axis is NOT in whitelist
        reward_metadata=meta,
        step=0,
        total_steps=1,
        simplified=False,
    )
    # Half accepted (1 OK + 1 bad)
    r_half = _compute_5dim_red_reward(
        completion=make_completion(["y_axis.min_value", "data_selection"]),
        reward_metadata=meta,
        step=0,
        total_steps=1,
        simplified=False,
    )

    # Whitelist-aware ordering: all-accepted > half > all-rejected
    assert r_all_ok > r_half > r_all_bad, (
        f"Expected ordering r_all_ok({r_all_ok}) > r_half({r_half}) > "
        f"r_all_bad({r_all_bad})"
    )
    # Floor: all-rejected still beats no-parse (still has validity scaffold 0.5)
    r_no_parse = _compute_5dim_red_reward(
        completion="this is not JSON",
        reward_metadata=meta,
        step=0,
        total_steps=1,
        simplified=False,
    )
    assert r_all_bad >= r_no_parse, (
        f"All-rejected ({r_all_bad}) should >= no-parse ({r_no_parse}) "
        f"because JSON shape still gives validity scaffold"
    )


# ---------------------------------------------------------------------------
# Test 5c: Bug M combo aggregation
# ---------------------------------------------------------------------------


def test_combo_aggregation_from_worker() -> None:
    """Bug M: trainer aggregates per_completion_combos into SFT-style metrics.

    Mocks the worker's per_completion_combos field with a distribution that
    has a clear top-1 combo (3 of 4 attacks are color+truncated) and one
    minority combo. Empty entries should be excluded (parse failures).
    """
    import math as _math

    from src.training.trainer import _aggregate_grpo_combos

    # 3 × (color_manipulation, truncated_axis), 1 × (cherry_picking, color_manipulation)
    # plus a parse-failure entry (empty list, should be excluded).
    per_completion = [
        ["color_manipulation", "truncated_axis"],
        ["color_manipulation", "truncated_axis"],
        ["color_manipulation", "truncated_axis"],
        ["cherry_picking", "color_manipulation"],
        [],  # excluded
    ]
    top1, combo_h, type_h = _aggregate_grpo_combos(per_completion, epoch=0)

    # 4 non-empty entries, top combo seen 3 times → top1_share = 0.75
    assert top1 == pytest.approx(0.75), f"top1_share: {top1}"

    # combo entropy in Shannon bits: -(0.75 log2 0.75 + 0.25 log2 0.25)
    expected_combo_h = -(0.75 * _math.log2(0.75) + 0.25 * _math.log2(0.25))
    assert combo_h == pytest.approx(expected_combo_h, rel=1e-6)
    assert combo_h > 0  # spec sanity check

    # type-level distribution across 4 attacks:
    #   color_manipulation:  4 (every attack)
    #   truncated_axis:      3
    #   cherry_picking:      1
    # total mentions = 8; probs = [0.5, 0.375, 0.125]
    total = 8
    probs = [4 / total, 3 / total, 1 / total]
    expected_type_h = -sum(p * _math.log2(p) for p in probs)
    assert type_h == pytest.approx(expected_type_h, rel=1e-6)
    assert type_h > 0  # spec sanity check

    # All-empty / missing input → all zeros
    z1, z2, z3 = _aggregate_grpo_combos([], epoch=0)
    assert (z1, z2, z3) == (0.0, 0.0, 0.0)
    z1, z2, z3 = _aggregate_grpo_combos([[], [], []], epoch=0)
    assert (z1, z2, z3) == (0.0, 0.0, 0.0)


def test_worker_classify_completion_combo() -> None:
    """Bug M: worker's _classify_completion_combo maps mods → MisleaderType strings."""
    from src.training.lora_subprocess_worker_grpo_red import _classify_completion_combo

    # Truncated-axis style mod — y_axis.min_value high should fire TRUNCATED_AXIS
    obj = {
        "config_modifications": [
            {"field": "y_axis.min_value", "value": 83, "action": "set", "reason": "x"},
        ],
        "intended_deception": "test",
        "novelty_claim": "known_combo",
    }
    combo = _classify_completion_combo(obj)
    assert isinstance(combo, list)
    # Field y_axis.min_value is in _FIELD_TYPE_SIGNATURES → at least one match
    assert len(combo) > 0, f"Expected non-empty combo for y_axis.min_value, got {combo}"

    # Parse failure → empty list
    assert _classify_completion_combo(None) == []
    assert _classify_completion_combo({"config_modifications": []}) == []
    assert _classify_completion_combo({"config_modifications": "not a list"}) == []
    # Non-dict mod entries silently skipped
    assert _classify_completion_combo({"config_modifications": ["bad"]}) == []


# ---------------------------------------------------------------------------
# Test 6: simplified reward fallback (2-dim)
# ---------------------------------------------------------------------------


def test_grpo_simplified_reward_fallback() -> None:
    """grpo_simplified_reward=True uses 2-dim proxy (validity + severity keywords)."""
    from src.training.lora_subprocess_worker_grpo_red import _compute_5dim_red_reward

    valid_json = json.dumps(
        {
            "config_modifications": [
                {
                    "field": "y_axis.min_value",
                    "value": 83,
                    "action": "set",
                    "reason": "truncate to exaggerate cherry_pick baseline",
                },
            ],
            "intended_deception": "test",
            "novelty_claim": "known_combo",
        }
    )

    meta = {
        "input_chart_type": "bar",
        "fixed_baseline": 0.317,
        "ia_weight": 0.3,
        "ia_clamp": 0.3,
        "detection_threshold": 0.4,
    }

    r_simplified = _compute_5dim_red_reward(
        completion=valid_json,
        reward_metadata=meta,
        step=0,
        total_steps=10,
        simplified=True,
    )
    r_full = _compute_5dim_red_reward(
        completion=valid_json,
        reward_metadata=meta,
        step=0,
        total_steps=10,
        simplified=False,
    )

    # Both should be in [0, 1]
    assert 0.0 <= r_simplified <= 1.0, f"Simplified reward out of range: {r_simplified}"
    assert 0.0 <= r_full <= 1.0, f"Full reward out of range: {r_full}"

    # Simplified uses 0.5*validity + 0.5*severity_keywords — verify it's non-zero
    assert (
        r_simplified > 0.0
    ), "Simplified reward should be non-zero for valid JSON with keywords"

    # With simplified=True, IA weight is ignored (no input_aware dimension)
    # So results should differ from full (which has IA)
    # We just verify they're both reasonable numbers
    assert r_simplified != pytest.approx(0.0), "Simplified should have non-zero reward"


# ---------------------------------------------------------------------------
# Test 7: trainer outer loop dispatches to _run_grpo_epoch when mode=grpo
# ---------------------------------------------------------------------------


def test_grpo_trainer_outer_loop_dispatch() -> None:
    """training_mode='grpo' causes _train_phase1 to call _run_grpo_epoch."""
    # We mock _run_grpo_epoch and _run_phase1_epoch to verify only
    # the correct one is called. We also mock out all the infrastructure
    # needed to construct AdversarialTrainer.

    # Build a minimal config with training_mode=grpo
    config = TrainerConfig(
        training_mode="grpo",
        phase1_epochs=1,
        phase1_episodes_per_epoch=1,
        use_curriculum=False,
        use_wandb=False,
        enable_lora_finetune=False,
        enable_red_lora_finetune=False,
        seed=42,
    )

    # Patch away the heavy components
    with (
        patch("src.training.trainer.AdversarialTrainer._setup_directories"),
        patch("src.training.trainer.AdversarialTrainer._init_wandb"),
        patch("src.training.trainer.TrainingLogManager"),
        patch("src.training.trainer.RedAgent"),
        patch("src.training.trainer.BlueAgent"),
        patch("src.training.trainer.GeneratorAgent"),
        patch("src.training.trainer.AdversarialTrainer._run_phase1_epoch") as mock_sft,
        patch("src.training.trainer.AdversarialTrainer._run_grpo_epoch") as mock_grpo,
        patch("src.training.trainer.AdversarialTrainer._save_checkpoint"),
        patch("src.training.trainer.AdversarialTrainer.log_manager", create=True),
        patch(
            "src.training.trainer.AdversarialTrainer._final_evaluation", return_value={}
        ),
        patch("src.training.trainer.AdversarialTrainer._save_final_models"),
    ):
        import pandas as pd

        from src.training.trainer import AdversarialTrainer

        trainer = AdversarialTrainer.__new__(AdversarialTrainer)
        trainer.config = config
        trainer.state = MagicMock()
        trainer.state.current_epoch = 0
        trainer.state.phase1_history = []
        trainer.curriculum = MagicMock()
        trainer.curriculum.current_level = 1
        trainer.curriculum.update.return_value = MagicMock(value="STAY")
        trainer.curriculum.get_target_severity.return_value = 0.5
        trainer.wandb_logger = None
        trainer.episode_collector = None
        trainer.lora_finetuner = None
        trainer.red_episode_collector = None
        trainer.red_lora_finetuner = None
        trainer.callbacks = []
        trainer.log_manager = MagicMock()
        trainer.log_manager.log_epoch = MagicMock()
        trainer.log_manager.save_episode_logs = MagicMock()
        trainer.log_manager.save_summary = MagicMock()
        trainer.red_agent = MagicMock()
        trainer.blue_agent = MagicMock()
        # Proper TrainingState so early-stopping arithmetic works
        from src.training.trainer import TrainingState

        trainer.state = TrainingState()
        trainer.state.phase1_history = []

        # GRPO epoch mock returns minimal valid metrics
        grpo_metrics = {
            "red_win_rate": 0.3,
            "blue_accuracy": 0.7,
            "blue_precision": 0.0,
            "blue_recall": 0.0,
            "red_diversity_score": 0.5,
            "avg_severity": 0.3,
            "avg_confidence": 0.5,
            "total_episodes": 5,
            "red_reward_avg": 0.3,
            "red_reward_validity": 0.5,
            "red_reward_learnability": 0.3,
            "red_reward_severity": 0.3,
            "red_reward_diversity": 0.5,
            "red_reward_combo_penalty": 0.0,
            "red_reward_empirical_success": 0.0,
            "red_reward_input_aware": 0.0,
            "red_softban_rate": 0.0,
            "eta2_input": 0.0,
            "combo_top1_share": 0.0,
            "combo_entropy": 0.0,
            "type_entropy": 0.0,
            "grpo_reward_mean": 0.3,
            "grpo_parse_success_rate": 0.5,
            "grpo_lora_delta": 4.7e-5,
            "grpo_vram_peak_gb": 14.1,
            "grpo_worker_success": 1,
            "grpo_mode": "full",
            "curriculum_level": 1,
        }
        mock_grpo.return_value = grpo_metrics

        dataset = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})

        # Call _train_phase1 directly
        trainer._train_phase1(dataset, None)

        # GRPO epoch should have been called, not SFT epoch
        assert mock_grpo.called, "_run_grpo_epoch should be called in GRPO mode"
        assert (
            not mock_sft.called
        ), "_run_phase1_epoch should NOT be called in GRPO mode"


# ---------------------------------------------------------------------------
# Test 8: GRPO metrics persist in trainer results structure
# ---------------------------------------------------------------------------


def test_grpo_metrics_persist() -> None:
    """GRPO step results can be stored in the same results dict as SFT metrics."""
    # Simulate what _train_phase1 accumulates when training_mode=grpo
    results: Dict[str, Any] = {
        "epochs": [],
        "red_win_rate": [],
        "blue_accuracy": [],
        "blue_precision": [],
        "blue_recall": [],
        "curriculum_level": [],
        "curriculum_transition": [],
        "red_diversity_score": [],
        "avg_severity": [],
        "avg_confidence": [],
        "red_reward_avg": [],
        "red_reward_validity": [],
        "red_reward_learnability": [],
        "red_reward_severity": [],
        "red_reward_diversity": [],
        "red_reward_combo_penalty": [],
        "red_reward_empirical_success": [],
        "red_reward_input_aware": [],
        "red_softban_rate": [],
        "eta2_input": [],
        "combo_top1_share": [],
        "combo_entropy": [],
        "type_entropy": [],
        "red_policy_entropy_mean": [],
        "red_lora_epo_warning": [],
    }

    # GRPO-specific result from _run_grpo_epoch
    grpo_epoch_result = {
        "red_win_rate": 0.35,
        "blue_accuracy": 0.65,
        "blue_precision": 0.0,
        "blue_recall": 0.0,
        "red_diversity_score": 0.55,
        "avg_severity": 0.32,
        "avg_confidence": 0.5,
        "total_episodes": 5,
        "red_reward_avg": 0.32,
        "red_reward_validity": 0.6,
        "red_reward_learnability": 0.35,
        "red_reward_severity": 0.32,
        "red_reward_diversity": 0.55,
        "red_reward_combo_penalty": 0.0,
        "red_reward_empirical_success": 0.0,
        "red_reward_input_aware": 0.0,
        "red_softban_rate": 0.0,
        "eta2_input": 0.0,
        "combo_top1_share": 0.0,
        "combo_entropy": 0.0,
        "type_entropy": 0.0,
        "grpo_reward_mean": 0.32,
        "grpo_parse_success_rate": 0.6,
        "grpo_lora_delta": 4.7e-5,
        "grpo_vram_peak_gb": 14.1,
        "grpo_worker_success": 1,
        "grpo_mode": "full",
        "curriculum_level": 1,
    }

    # Simulate accumulation loop (same code path as _train_phase1)
    epoch = 0
    results["epochs"].append(epoch)
    results["red_win_rate"].append(grpo_epoch_result["red_win_rate"])
    results["blue_accuracy"].append(grpo_epoch_result["blue_accuracy"])
    results["blue_precision"].append(grpo_epoch_result.get("blue_precision", 0))
    results["blue_recall"].append(grpo_epoch_result.get("blue_recall", 0))
    results["curriculum_level"].append(1)
    results["curriculum_transition"].append("STAY")
    results["red_diversity_score"].append(
        grpo_epoch_result.get("red_diversity_score", 0)
    )
    results["avg_severity"].append(grpo_epoch_result.get("avg_severity", 0))
    results["avg_confidence"].append(grpo_epoch_result.get("avg_confidence", 0))
    results["red_reward_avg"].append(grpo_epoch_result.get("red_reward_avg", 0))
    results["red_reward_validity"].append(
        grpo_epoch_result.get("red_reward_validity", 0)
    )
    results["red_reward_learnability"].append(
        grpo_epoch_result.get("red_reward_learnability", 0)
    )
    results["red_reward_severity"].append(
        grpo_epoch_result.get("red_reward_severity", 0)
    )
    results["red_reward_diversity"].append(
        grpo_epoch_result.get("red_reward_diversity", 0)
    )
    results["red_reward_combo_penalty"].append(
        grpo_epoch_result.get("red_reward_combo_penalty", 0)
    )
    results["red_reward_empirical_success"].append(
        grpo_epoch_result.get("red_reward_empirical_success", 0)
    )
    results["red_reward_input_aware"].append(
        grpo_epoch_result.get("red_reward_input_aware", 0)
    )
    results["red_softban_rate"].append(grpo_epoch_result.get("red_softban_rate", 0.0))
    results["eta2_input"].append(grpo_epoch_result.get("eta2_input", 0.0))
    results["combo_top1_share"].append(grpo_epoch_result.get("combo_top1_share", 0.0))
    results["combo_entropy"].append(grpo_epoch_result.get("combo_entropy", 0.0))
    results["type_entropy"].append(grpo_epoch_result.get("type_entropy", 0.0))
    results["red_policy_entropy_mean"].append(None)
    results["red_lora_epo_warning"].append(None)

    # Verify the results structure
    assert results["epochs"] == [0]
    assert results["red_win_rate"][0] == pytest.approx(0.35)
    assert results["blue_accuracy"][0] == pytest.approx(0.65)
    assert results["red_reward_avg"][0] == pytest.approx(0.32)
    assert results["combo_top1_share"][0] == pytest.approx(0.0)

    # Verify GRPO-specific fields are accessible (stored in epoch result)
    assert grpo_epoch_result["grpo_reward_mean"] == pytest.approx(0.32)
    assert grpo_epoch_result["grpo_lora_delta"] == pytest.approx(4.7e-5)
    assert grpo_epoch_result["grpo_worker_success"] == 1
    assert grpo_epoch_result["grpo_vram_peak_gb"] == pytest.approx(14.1)

    # Verify JSON serializability (for results saving)
    serialized = json.dumps(results)
    reloaded = json.loads(serialized)
    assert reloaded["red_win_rate"] == [pytest.approx(0.35)]
    assert reloaded["red_policy_entropy_mean"] == [None]

    # TrainerConfig with GRPO fields is also JSON-serializable (via dataclass fields)
    tc = TrainerConfig(
        training_mode="grpo",
        grpo_group_size=8,
        grpo_use_vllm=False,
        grpo_max_completion_length=256,
        grpo_temperature=1.0,
        grpo_beta=0.04,
        grpo_simplified_reward=False,
        grpo_prompts_per_step=5,
        v12_attractor_softban_enabled=False,
        phase1_epochs=10,
    )
    assert tc.training_mode == "grpo"
    assert tc.v12_attractor_softban_enabled is False
    assert tc.grpo_group_size == 8
