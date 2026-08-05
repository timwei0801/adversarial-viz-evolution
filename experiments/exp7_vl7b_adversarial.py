#!/usr/bin/env python
"""
Experiment 7: VL-7B Adversarial — Entropy-regularized Policy Optimization (EPO)

Extends exp5/exp6sysopt with:
- EPO entropy regularization on Red LoRA finetune (arXiv:2509.22576)
- Top-level `epo:` yaml block → TrainerConfig + LoRAConfig
- entropy_mean logged to wandb (phase1/red_policy_entropy_mean)
- EPO warning system (entropy too high → suggest reduce coef)

Two configs:
  experiments/configs/exp7_epo_vl7b_adversarial.yaml    (coef=0.05, treatment)
  experiments/configs/exp7_baseline_vl7b_adversarial.yaml (coef=0.0, control)

Usage:
    # EPO treatment
    python exp7_vl7b_adversarial.py

    # Baseline ablation control
    python exp7_vl7b_adversarial.py \\
        --config experiments/configs/exp7_baseline_vl7b_adversarial.yaml

    # Single seed
    python exp7_vl7b_adversarial.py --seed 42

    # Dry run (minimal, no GPU needed)
    python exp7_vl7b_adversarial.py --dry-run --seed 42

ADR: docs/dev_log/2026-05-03-epo-implementation.md
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import yaml
from loguru import logger

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.agents.blue_agent.agent import BlueAgent  # noqa: E402
from src.agents.red_agent.agent import RedAgent, RedAgentConfig  # noqa: E402
from src.llm.config import reload_settings  # noqa: E402
from src.llm.vllm_client import VLLMClient  # noqa: E402
from src.training.curriculum import CurriculumConfig  # noqa: E402
from src.training.episode_collector import EpisodeCollectorConfig  # noqa: E402
from src.training.lora_finetuner import LoRAConfig  # noqa: E402
from src.training.red_episode_collector import RedEpisodeCollectorConfig  # noqa: E402
from src.training.reward import RewardConfig  # noqa: E402
from src.training.trainer import AdversarialTrainer, TrainerConfig  # noqa: E402

# Default config for exp7 EPO treatment
DEFAULT_CONFIG = (
    Path(__file__).parent / "configs" / "exp7_epo_vl7b_adversarial.yaml"
)
SEEDS = [42, 123, 456]


def load_config(config_path: Path | None = None) -> Dict[str, Any]:
    """Load experiment config from YAML."""
    if config_path is None:
        config_path = DEFAULT_CONFIG
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _inject_vllm_env_settings(config: Dict[str, Any]) -> None:
    """Inject vLLM settings from YAML into environment variables.

    VLLMClient reads settings via pydantic-settings (from env vars).
    Must be called BEFORE creating any VLLMClient instances.
    """
    vllm_config = config.get("vllm", {})
    env_mapping = {
        "gpu_id": "VLLM_GPU_ID",
        "gpu_memory_utilization": "VLLM_GPU_MEMORY_UTILIZATION",
        "max_model_len": "VLLM_MAX_MODEL_LEN",
        "min_gpu_free_mb": "VLLM_MIN_GPU_FREE_MB",
        "enable_tower_connector_lora": "VLLM_ENABLE_TOWER_CONNECTOR_LORA",
        "compat_patch_dir": "VLLM_COMPAT_PATCH_DIR",
        "mm_limit_per_prompt": "VLLM_MM_LIMIT_PER_PROMPT",
        "base_url": "VLLM_BASE_URL",
        "model": "VLLM_MODEL",
        "timeout": "VLLM_TIMEOUT",
    }
    for yaml_key, env_key in env_mapping.items():
        value = vllm_config.get(yaml_key)
        if value is not None:
            os.environ[env_key] = str(value)
            logger.debug(f"Set {env_key}={value}")

    os.environ["PROVIDER"] = "vllm"
    settings = reload_settings()
    logger.info(
        f"vLLM settings injected: gpu_id={settings.vllm_gpu_id}, "
        f"model={settings.vllm_model}, "
        f"util={settings.vllm_gpu_memory_utilization}, "
        f"tower_lora={settings.vllm_enable_tower_connector_lora}"
    )


def _build_lora_config(
    lora_section: Dict[str, Any],
    seed: int,
    name: str,
    output_base: str,
    epo_entropy_coef: float = 0.0,
    epo_apply_to: str = "red",
    epo_min_entropy_threshold: float = 0.0,
) -> LoRAConfig:
    """Build a LoRAConfig from a YAML section (with vision model + EPO support)."""
    return LoRAConfig(
        backend=lora_section.get("backend", "vllm"),
        base_model=lora_section.get(
            "base_model", "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit"
        ),
        lora_r=lora_section.get("lora_r", 8),
        lora_alpha=lora_section.get("lora_alpha", 16),
        lora_dropout=lora_section.get("lora_dropout", 0.0),
        learning_rate=lora_section.get("learning_rate", 1e-4),
        num_train_epochs=lora_section.get("num_train_epochs", 2),
        per_device_train_batch_size=lora_section.get("per_device_train_batch_size", 2),
        gradient_accumulation_steps=lora_section.get("gradient_accumulation_steps", 8),
        warmup_steps=lora_section.get("warmup_steps", 10),
        max_seq_length=lora_section.get("max_seq_length", 2048),
        bf16=lora_section.get("bf16", True),
        vllm_adapter_name=lora_section.get("vllm_adapter_name", name),
        finetune_every_n_epochs=lora_section.get("finetune_every_n_epochs", 10),
        min_episodes_for_finetune=lora_section.get("min_episodes_for_finetune", 100),
        training_device=lora_section.get("training_device", "1"),
        output_dir=Path(f"{output_base}/{name}_lora_checkpoints_seed{seed}"),
        gguf_output_dir=Path(f"{output_base}/{name}_gguf_models_seed{seed}"),
        # Vision model fields
        use_vision_model=lora_section.get("use_vision_model", False),
        finetune_vision_layers=lora_section.get("finetune_vision_layers", True),
        finetune_language_layers=lora_section.get("finetune_language_layers", True),
        finetune_attention_modules=lora_section.get("finetune_attention_modules", True),
        finetune_mlp_modules=lora_section.get("finetune_mlp_modules", True),
        # EPO fields (only wired for Red LoRA per design; Blue LoRA gets 0.0)
        epo_entropy_coef=epo_entropy_coef,
        epo_apply_to=epo_apply_to,
        epo_min_entropy_threshold=epo_min_entropy_threshold,
    )


def create_trainer_config(
    config: Dict[str, Any], seed: int, dry_run: bool = False
) -> TrainerConfig:
    """Create TrainerConfig for exp7 (v6e base + EPO support)."""
    training = config.get("training", {})
    curriculum = config.get("curriculum", {})
    reward = config.get("reward", {})
    blue_lora = config.get("blue_lora", {})
    red_lora = config.get("red_lora", {})
    ep_collector = config.get("episode_collector", {})
    red_ep_collector = config.get("red_episode_collector", {})
    output = config.get("output", {})
    logging_config = config.get("logging", {})
    experiment_name = config.get("experiment", {}).get(
        "name", "exp7_epo_vl7b_adversarial"
    )

    # ---- EPO config from top-level `epo:` block ----
    epo_section = config.get("epo", {})
    epo_entropy_coef: float = float(epo_section.get("entropy_coef", 0.0))
    epo_apply_to: str = str(epo_section.get("apply_to", "red"))
    epo_min_entropy_threshold: float = float(
        epo_section.get("min_entropy_threshold", 0.0)
    )

    # ---- v15 Phase 1: training_mode resolution ----
    # Master spec §11.2 places ``training_mode`` at top level for v15 yamls.
    # v14b yamls put it under ``reward:``. Support both with explicit
    # precedence (top-level wins) — backward compat with all v14b yamls.
    training_mode_top = config.get("training_mode")
    training_mode_reward = reward.get("training_mode")
    if training_mode_top is not None:
        training_mode_val = str(training_mode_top)
    elif training_mode_reward is not None:
        training_mode_val = str(training_mode_reward)
    else:
        training_mode_val = "sft"

    # ---- v15 Phase 1: adapter_swap block (optional) ----
    adapter_swap_section = config.get("adapter_swap", {}) or {}

    output_base = output.get("base_dir", f"outputs/{experiment_name}")

    curriculum_config = CurriculumConfig(
        num_levels=curriculum.get("num_levels", 5),
        epochs_per_level=curriculum.get("epochs_per_level", 20),
        level_thresholds=curriculum.get(
            "level_thresholds", {1: 0.90, 2: 0.80, 3: 0.70, 4: 0.60, 5: 0.50}
        ),
        regression_thresholds=curriculum.get(
            "regression_thresholds", {1: 0.0, 2: 0.50, 3: 0.45, 4: 0.40, 5: 0.35}
        ),
        advance_patience=curriculum.get("advance_patience", 3),
        regress_patience=curriculum.get("regress_patience", 2),
        min_epochs_per_level=curriculum.get("min_epochs_per_level", 5),
        use_dynamic_advancement=curriculum.get("use_dynamic_advancement", True),
        dynamic_advance_window=curriculum.get("dynamic_advance_window", 10),
        dynamic_advance_min_red_wr=curriculum.get("dynamic_advance_min_red_wr", 0.15),
        dynamic_advance_require_trend=curriculum.get(
            "dynamic_advance_require_trend", True
        ),
        lower_level_ratio=curriculum.get("lower_level_ratio", 0.30),
    )

    reward_config = RewardConfig(
        weights=reward.get(
            "weights",
            {
                "no_misleading": 0.30,
                "chart_type_fit": 0.20,
                "visual_clarity": 0.15,
                "data_ink_ratio": 0.10,
                "aesthetic": 0.10,
                "accessibility": 0.15,
            },
        ),
    )

    # Blue LoRA: EPO NOT applied (per design decision 2026-05-03).
    # Blue entropy is not the problem; only Red LoRA gets EPO.
    blue_lora_config = _build_lora_config(
        blue_lora, seed, "blue-agent-evolved", output_base,
        epo_entropy_coef=0.0,  # Blue LoRA: always no EPO
        epo_apply_to="red",
        epo_min_entropy_threshold=0.0,
    )

    # Red LoRA: EPO applied if epo_apply_to in ("red", "both")
    red_epo_coef = (
        epo_entropy_coef
        if epo_apply_to in ("red", "both")
        else 0.0
    )
    red_lora_config = _build_lora_config(
        red_lora, seed, "red-agent-evolved", output_base,
        epo_entropy_coef=red_epo_coef,
        epo_apply_to=epo_apply_to,
        epo_min_entropy_threshold=epo_min_entropy_threshold,
    )

    collector_config = EpisodeCollectorConfig(
        max_episodes=ep_collector.get("max_episodes", 1000),
        min_episodes_for_finetune=ep_collector.get("min_episodes_for_finetune", 100),
        balance_categories=ep_collector.get("balance_categories", True),
        max_per_category=ep_collector.get("max_per_category", 300),
        output_dir=Path(f"{output_base}/blue_sft_data_seed{seed}"),
    )

    red_collector_config = RedEpisodeCollectorConfig(
        max_episodes=red_ep_collector.get("max_episodes", 1000),
        min_episodes_for_finetune=red_ep_collector.get("min_episodes_for_finetune", 50),
        max_per_category=red_ep_collector.get("max_per_category", 500),
        output_dir=Path(f"{output_base}/red_sft_data_seed{seed}"),
    )

    # Dry run overrides
    phase1_epochs = training.get("phase1_epochs", 100)
    episodes_per_epoch = training.get("phase1_episodes_per_epoch", 100)
    if dry_run:
        phase1_epochs = 25
        episodes_per_epoch = 15
        blue_lora_config.num_train_epochs = 1
        red_lora_config.num_train_epochs = 1
        collector_config.min_episodes_for_finetune = 20
        red_collector_config.min_episodes_for_finetune = 10

    trainer_config = TrainerConfig(
        phase1_epochs=phase1_epochs,
        phase1_episodes_per_epoch=episodes_per_epoch,
        batch_size=training.get("batch_size", 32),
        checkpoint_frequency=training.get("checkpoint_frequency", 10),
        eval_frequency=training.get("eval_frequency", 5),
        patience=training.get("patience", 30),
        min_delta=training.get("min_delta", 0.001),
        use_curriculum=curriculum.get("use_curriculum", True),
        use_adaptive_curriculum=curriculum.get("use_adaptive_curriculum", True),
        curriculum_config=curriculum_config,
        reward_config=reward_config,
        use_wandb=False if dry_run else logging_config.get("use_wandb", True),
        wandb_project=logging_config.get("wandb_project", "adversarial-viz-evolution"),
        wandb_run_name=(
            f"{logging_config.get('wandb_run_name', experiment_name)}_seed{seed}"
        ),
        output_dir=Path(f"{output_base}_seed{seed}"),
        checkpoint_dir=Path(
            output.get("checkpoint_dir", f"checkpoints/{experiment_name}")
            + f"_seed{seed}"
        ),
        log_dir=Path(
            output.get("log_dir", f"logs/{experiment_name}") + f"_seed{seed}"
        ),
        save_sample_charts=logging_config.get("save_sample_charts", True),
        sample_charts_per_epoch=logging_config.get("sample_charts_per_epoch", 5),
        red_subtlety_bonus=reward.get("red_subtlety_bonus", 0.15),
        blue_confidence_bonus=reward.get("blue_confidence_bonus", 0.1),
        blue_false_positive_penalty=reward.get("blue_false_positive_penalty", 0.3),
        negative_sample_ratio=training.get("negative_sample_ratio", 0.2),
        seed=seed,
        enable_lora_finetune=training.get("enable_lora_finetune", True),
        lora_config=blue_lora_config,
        episode_collector_config=collector_config,
        enable_red_lora_finetune=training.get("enable_red_lora_finetune", True),
        red_lora_config=red_lora_config,
        red_episode_collector_config=red_collector_config,
        red_lora_finetune_offset=config.get("red_lora_finetune_offset", 5),
        red_coldstart_sft_path=training.get("red_coldstart_sft_path"),
        # v24g (2026-05-27): yaml-driven Blue SFT adapter for GRPO start
        blue_coldstart_adapter_path=training.get("blue_coldstart_adapter_path"),
        # exp5d/5e: combo penalty (default 0.0 = disabled)
        red_combo_penalty_weight=reward.get("red_combo_penalty_weight", 0.0),
        red_combo_penalty_window=reward.get("red_combo_penalty_window", 50),
        red_combo_penalty_power=reward.get("red_combo_penalty_power", 1.0),
        # exp6sysopt: monotonic learnability
        red_learnability_v2=reward.get("red_learnability_v2", False),
        red_learnability_detection_threshold=reward.get(
            "red_learnability_detection_threshold", 0.5
        ),
        # exp6sysopt v6e: empirical-success-aware reward
        red_empirical_success_weight=reward.get("red_empirical_success_weight", 0.0),
        red_empirical_success_window=reward.get("red_empirical_success_window", 100),
        red_empirical_success_cold_start=reward.get(
            "red_empirical_success_cold_start", 5
        ),
        # exp7: EPO entropy regularization (arXiv:2509.22576)
        epo_entropy_coef=epo_entropy_coef,
        epo_apply_to=epo_apply_to,
        epo_min_entropy_threshold=epo_min_entropy_threshold,
        # exp8 Pilot A: GAPO frequency penalty (arXiv:2511.12596)
        gapo_frequency_penalty_weight=reward.get("gapo_frequency_penalty_weight", 0.0),
        gapo_frequency_window=int(reward.get("gapo_frequency_window", 100)),
        gapo_frequency_threshold=float(reward.get("gapo_frequency_threshold", 0.4)),
        # exp8 Pilot B: Count-based curiosity intrinsic reward (arXiv:2510.16614)
        curiosity_bonus_coef=float(reward.get("curiosity_bonus_coef", 0.0)),
        # exp8 Pilot C: SNR-Aware Filtering (arXiv:2604.06268)
        snr_aware_filtering_enabled=bool(
            training.get("snr_aware_filtering_enabled", False)
        ),
        snr_aware_n_rollouts=int(training.get("snr_aware_n_rollouts", 4)),
        snr_aware_keep_quantile=float(training.get("snr_aware_keep_quantile", 0.5)),
        # exp9a: Input-Aware Reward (per-input rolling baseline advantage)
        red_input_aware_weight_warmup=float(
            reward.get("red_input_aware_weight_warmup", 0.0)
        ),
        red_input_aware_weight_attack=float(
            reward.get("red_input_aware_weight_attack", 0.0)
        ),
        red_input_aware_weight_explore=float(
            reward.get("red_input_aware_weight_explore", 0.0)
        ),
        red_input_aware_history_window=int(
            reward.get("red_input_aware_history_window", 50)
        ),
        red_input_aware_cold_start=int(reward.get("red_input_aware_cold_start", 5)),
        red_input_aware_advantage_clamp=float(
            reward.get("red_input_aware_advantage_clamp", 0.3)
        ),
        # exp9b: fixed per-input baselines (opt-in alternative to rolling)
        red_input_aware_use_fixed_baseline=bool(
            reward.get("red_input_aware_use_fixed_baseline", False)
        ),
        red_input_aware_fixed_baselines=dict(
            reward.get("red_input_aware_fixed_baselines", {}) or {}
        ),
        # v12 pilot: attractor soft-ban diagnostic
        v12_attractor_softban_enabled=bool(
            reward.get("v12_attractor_softban_enabled", False)
        ),
        v12_attractor_softban_types=list(
            reward.get("v12_attractor_softban_types", []) or []
        ),
        v12_attractor_softban_multiplier=float(
            reward.get("v12_attractor_softban_multiplier", 0.05)
        ),
        # v14 GRPO mode + v15 dual-GRPO mode. ``training_mode`` resolved
        # above (top-level wins, falls back to reward.training_mode, then "sft").
        training_mode=training_mode_val,
        grpo_group_size=int(reward.get("grpo_group_size", 8)),
        grpo_use_vllm=bool(reward.get("grpo_use_vllm", False)),
        grpo_max_completion_length=int(reward.get("grpo_max_completion_length", 256)),
        grpo_temperature=float(reward.get("grpo_temperature", 1.0)),
        grpo_beta=float(reward.get("grpo_beta", 0.04)),
        grpo_simplified_reward=bool(reward.get("grpo_simplified_reward", False)),
        grpo_prompts_per_step=int(reward.get("grpo_prompts_per_step", 5)),
        # v14 upgrade: real Blue HTTP callback fields
        grpo_use_real_blue=bool(reward.get("grpo_use_real_blue", True)),
        grpo_blue_server_timeout=float(reward.get("grpo_blue_server_timeout", 30.0)),
        # ---- v15 dual-GRPO (Phase 1 scaffolding) ----
        # Red GRPO mirrors of v14 fields. Default to the matching v14 grpo_*
        # value when not explicitly set, so v14b yamls produce identical
        # red_grpo_* fields and no drift.
        red_grpo_group_size=int(
            reward.get("red_grpo_group_size", reward.get("grpo_group_size", 8))
        ),
        red_grpo_temperature=float(
            reward.get("red_grpo_temperature", reward.get("grpo_temperature", 1.0))
        ),
        red_grpo_beta=float(
            reward.get("red_grpo_beta", reward.get("grpo_beta", 0.04))
        ),
        red_grpo_use_real_blue=bool(
            reward.get("red_grpo_use_real_blue", reward.get("grpo_use_real_blue", True))
        ),
        # Blue GRPO (v15 new)
        blue_grpo_group_size=int(reward.get("blue_grpo_group_size", 8)),
        blue_grpo_temperature=float(reward.get("blue_grpo_temperature", 0.7)),
        blue_grpo_beta=float(reward.get("blue_grpo_beta", 0.10)),
        blue_grpo_max_completion_length=int(
            reward.get("blue_grpo_max_completion_length", 512)
        ),
        blue_grpo_reward_alpha=float(reward.get("blue_grpo_reward_alpha", 0.6)),
        blue_grpo_reward_beta=float(reward.get("blue_grpo_reward_beta", 0.4)),
        # ---- v16 reward redesign (master spec §2.2 / §2.4) ----
        # Blue 4-component asymmetric + auxiliary reward weights. Defaults
        # LOCKED per master spec — yaml without these keys gets the v16
        # defaults (i.e. v15 yamls subtly switch to v16 behaviour, by design).
        blue_reward_w_cal=float(reward.get("blue_reward_w_cal", 0.30)),
        blue_reward_w_bin=float(reward.get("blue_reward_w_bin", 0.30)),
        blue_reward_w_asym=float(reward.get("blue_reward_w_asym", 0.25)),
        blue_reward_w_aux=float(reward.get("blue_reward_w_aux", 0.15)),
        blue_reward_class_weight_misleading=float(
            reward.get("blue_reward_class_weight_misleading", 2.0)
        ),
        blue_reward_class_weight_valid=float(
            reward.get("blue_reward_class_weight_valid", 1.0)
        ),
        # ---- v22 Wave 2a: log-loss calibration option ----
        # Default "brier" preserves all v17-v21 behaviour byte-identical.
        # Set "log_loss" to swap (1-Brier) for normalised log-loss (eps=0.02).
        blue_reward_calibration_type=str(
            reward.get("blue_reward_calibration_type", "brier")
        ),
        # ---- v22c Phase C co-evolution recovery ----
        # Default "step" + False preserve v9-v22b numerics byte-identical.
        red_learnability_shape=str(
            reward.get("red_learnability_shape", "step")
        ),
        red_learnability_trap_fool_max=float(
            reward.get("red_learnability_trap_fool_max", 2.0)
        ),
        red_learnability_trap_catch_min=float(
            reward.get("red_learnability_trap_catch_min", -2.0)
        ),
        # v25-oracle: input-relative severity gate on r_learnability.
        red_vuln_oracle_enabled=bool(
            reward.get("red_vuln_oracle_enabled", False)
        ),
        red_vuln_gate_floor=float(
            reward.get("red_vuln_gate_floor", 0.0)
        ),
        blue_reward_aux_trap_weighting=bool(
            reward.get("blue_reward_aux_trap_weighting", False)
        ),
        # ---- v21 Blue training data mixer ----
        # Defaults DISABLED (0.0) so v17/v18/v19/v20 yamls stay bit-identical.
        # The v21 yaml sets blue_mix_chartqa_ratio=0.30 and blue_mix_htp_ratio=0.10.
        blue_mix_chartqa_ratio=float(reward.get("blue_mix_chartqa_ratio", 0.0)),
        blue_mix_htp_ratio=float(reward.get("blue_mix_htp_ratio", 0.0)),
        chartqa_data_dir=str(reward.get("chartqa_data_dir", "data/external/MisleadingChartQA/figures")),
        htp_data_dir=str(reward.get("htp_data_dir", "data/external/HTP/image")),
        # Red anti-empty modification-count weight (6th reward dim).
        red_mod_count_weight=float(reward.get("red_mod_count_weight", 0.15)),
        # ---- v17 DIVER diversity bonus (master spec v17) ----
        # Defaults DISABLED (0.0) so v15/v16 yamls keep their numerics
        # intact; the v17 yaml explicitly sets red_diver_weight=0.5.
        red_diver_weight=float(reward.get("red_diver_weight", 0.0)),
        red_diver_clip=float(reward.get("red_diver_clip", 1.0)),
        red_diver_gate_threshold=float(
            reward.get("red_diver_gate_threshold", 0.5)
        ),
        # ---- v20 degenerate-image filter (Red side) ----
        # Defaults DISABLED (penalty=0.0 → inspection-only). The v20 yaml
        # explicitly sets penalty > 0 to activate punitive filtering.
        red_degenerate_penalty=float(
            reward.get("red_degenerate_penalty", 0.0)
        ),
        red_degenerate_skip_blue=bool(
            reward.get("red_degenerate_skip_blue", True)
        ),
        # W2 (2026-05-23) — strict render gate using new render_validator.py
        # (no_data + sparse_data; degenerate_axis disabled due to choropleth FP).
        # Default False keeps v17-v22c yamls bit-exact on v20's looser filter.
        red_render_gate_strict=bool(
            reward.get("red_render_gate_strict", False)
        ),
        # ---- Step D (2026-06-02): red-combo two-layer action space ----
        # Defaults ("freeform"/"toy") keep every prior yaml byte-identical.
        # exp26 sets red_action_space="combo" + red_data_source="misviz_pool".
        red_action_space=str(reward.get("red_action_space", "freeform")),
        red_data_source=str(reward.get("red_data_source", "toy")),
        # ---- v18.1 NGRPO + SPIRAL RAE flags ----
        # Defaults DISABLED so v17/v16/v15 yamls preserve their vanilla
        # GRPO behaviour bit-exactly.  The v18 pilot yaml sets both True.
        # See project_exp17_diver_deep_dive.md for the binary-policy
        # collapse this targets.
        use_ngrpo=bool(reward.get("use_ngrpo", False)),
        ngrpo_r_max=float(reward.get("ngrpo_r_max", 1.0)),
        use_spiral_rae=bool(reward.get("use_spiral_rae", False)),
        rae_alpha=float(reward.get("rae_alpha", 0.9)),
        rae_baseline_path=str(reward.get("rae_baseline_path", "")),
        # v22 Wave 2b: GOPO rank-based advantage opt-in. Default False
        # preserves all v17-v22a behaviour byte-identical.
        use_gopo=bool(reward.get("use_gopo", False)),
        # v19a DAPO Clip-Higher (arXiv:2503.14476). Pass-through Optional[float]:
        # None → vanilla TRL symmetric clip (eps=0.2); explicit values (e.g.
        # 0.20 / 0.28 per DAPO paper) enable asymmetric upper-clip relaxation.
        dapo_epsilon=reward.get("dapo_epsilon"),
        dapo_epsilon_high=reward.get("dapo_epsilon_high"),
        # v19d Active Attacks — supervised Blue refresh every K epochs.
        # All flags default OFF so v17/v18/v19a/v19b/v19c yamls stay bit-identical.
        active_attacks_enabled=bool(reward.get("active_attacks_enabled", False)),
        active_attacks_every_k_epochs=int(reward.get("active_attacks_every_k_epochs", 2)),
        active_attacks_replay_buffer_size=int(reward.get("active_attacks_replay_buffer_size", 200)),
        active_attacks_replay_mix_ratio=float(reward.get("active_attacks_replay_mix_ratio", 0.5)),
        active_attacks_lr=float(reward.get("active_attacks_lr", 5e-5)),
        # Fixed curriculum mix (v15 replaces dynamic threshold)
        curriculum_use_fixed_mix=bool(curriculum.get("use_fixed_mix", False)),
        fixed_mix_l1=float(curriculum.get("fixed_mix_l1", 0.30)),
        fixed_mix_l2=float(curriculum.get("fixed_mix_l2", 0.50)),
        fixed_mix_l3=float(curriculum.get("fixed_mix_l3", 0.20)),
        # AdapterSwapManager (Phase 0 already in repo)
        adapter_swap_max_retries=int(adapter_swap_section.get("max_retries", 2)),
        adapter_swap_shutdown_timeout=float(
            adapter_swap_section.get("shutdown_timeout_sec", 60.0)
        ),
        adapter_swap_startup_timeout=float(
            adapter_swap_section.get("startup_timeout_sec", 120.0)
        ),
        adapter_swap_gpu_release_timeout=float(
            adapter_swap_section.get("gpu_release_timeout_sec", 30.0)
        ),
        # Option A (v25grpo, 2026-05-29): Blue critique backend selector +
        # head checkpoint + Step-1 training-skip flag. Defaults preserve all
        # v17-v24m yamls bit-identical.
        blue_critique_backend=str(
            training.get("blue_critique_backend", "generative")
        ),
        blue_head_checkpoint_path=training.get("blue_head_checkpoint_path"),
        blue_head_encoder_adapter_path=training.get("blue_head_encoder_adapter_path"),
        blue_skip_training=bool(training.get("blue_skip_training", False)),
        # Option A Step 2 — online head BCE training (defaults preserve
        # Step 1 behaviour bit-exactly).
        blue_head_train_online=bool(training.get("blue_head_train_online", False)),
        blue_head_lr=float(training.get("blue_head_lr", 1e-4)),
        blue_head_weight_decay=float(training.get("blue_head_weight_decay", 1e-4)),
        blue_head_misviz_mix_ratio=float(
            training.get("blue_head_misviz_mix_ratio", 1.0)
        ),
        blue_head_train_features_cache=training.get(
            "blue_head_train_features_cache"
        ),
        blue_head_eval_features_cache=training.get(
            "blue_head_eval_features_cache"
        ),
        blue_head_save_dir=training.get("blue_head_save_dir"),
        # B-online Step 1
        blue_head_train_vision_lora_online=bool(
            training.get("blue_head_train_vision_lora_online", False)
        ),
        blue_head_vision_lora_lr=float(
            training.get("blue_head_vision_lora_lr", 1e-5)
        ),
        blue_head_misviz_image_split=str(
            training.get("blue_head_misviz_image_split", "train_small")
        ),
        blue_head_eval_image_split=str(
            training.get("blue_head_eval_image_split", "test")
        ),
        blue_head_eval_image_n=int(training.get("blue_head_eval_image_n", 256)),
        blue_head_mid_frac_abort=float(
            training.get("blue_head_mid_frac_abort", 0.15)
        ),
        blue_head_auc_baseline=float(
            training.get("blue_head_auc_baseline", 0.8007)
        ),
        blue_head_auc_regress_patience=int(
            training.get("blue_head_auc_regress_patience", 3)
        ),
        blue_head_auc_baseline_dynamic=bool(
            training.get("blue_head_auc_baseline_dynamic", True)
        ),
        blue_head_earlystop_patience=int(
            training.get("blue_head_earlystop_patience", 4)
        ),
        blue_head_online_anchor_n=int(
            training.get("blue_head_online_anchor_n", 0)
        ),
        blue_head_online_minibatch=int(
            training.get("blue_head_online_minibatch", 0)
        ),
        red_freeze=bool(training.get("red_freeze", False)),
    )

    # Log EPO status
    if epo_entropy_coef > 0.0:
        logger.info(
            f"EPO enabled: coef={epo_entropy_coef}, apply_to={epo_apply_to}, "
            f"min_threshold={epo_min_entropy_threshold}"
        )
        logger.info(
            f"  Red LoRA epo_entropy_coef = {red_epo_coef} "
            f"(Blue LoRA = 0.0, cold-start = 0.0)"
        )
    else:
        logger.info("EPO disabled (coef=0.0) — using stock SFTTrainer")

    if trainer_config.red_empirical_success_weight > 0.0:
        logger.info(
            "Empirical-success reward enabled: "
            f"weight={trainer_config.red_empirical_success_weight}, "
            f"window={trainer_config.red_empirical_success_window}, "
            f"cold_start={trainer_config.red_empirical_success_cold_start}"
        )

    return trainer_config


def create_agents(config: Dict[str, Any]) -> Dict[str, Any]:
    """Create Red and Blue agents with VL-7B LLM."""
    agents_config = config.get("agents", {})
    red_cfg = agents_config.get("red_agent", {})
    blue_cfg = agents_config.get("blue_agent", {})
    vllm_config = config.get("vllm", {})

    red_agent_config = RedAgentConfig()
    red_agent_config.strategy_mode = red_cfg.get("strategy_mode", "freeform")

    red_llm_client = None
    if red_agent_config.strategy_mode == "freeform":
        try:
            red_text_model = red_cfg.get(
                "text_model", "Qwen/Qwen2.5-VL-7B-Instruct"
            )
            red_llm_client = VLLMClient(
                base_url=vllm_config.get("base_url", "http://localhost:8001"),
                model=red_text_model,
                timeout=vllm_config.get("timeout", 120),
            )
            logger.info(f"Red Agent LLM (vLLM): text={red_text_model}")
        except Exception as e:
            logger.warning(f"Failed to init Red LLM client: {e}")
            red_agent_config.strategy_mode = "rule_based"
            logger.info("Falling back to rule_based mode")

    red_agent = RedAgent(config=red_agent_config, llm_client=red_llm_client)

    from src.agents.blue_agent.agent import BlueAgentConfig
    blue_agent_config = BlueAgentConfig()
    detection_threshold = blue_cfg.get("detection_threshold")
    if detection_threshold is not None:
        blue_agent_config.confidence_threshold = float(detection_threshold)
        logger.info(
            f"Blue Agent confidence_threshold = "
            f"{blue_agent_config.confidence_threshold} (from yaml)"
        )
    blue_agent = BlueAgent(config=blue_agent_config)
    text_model = blue_cfg.get("text_model", "Qwen/Qwen2.5-VL-7B-Instruct")

    try:
        llm_client = VLLMClient(
            base_url=vllm_config.get("base_url", "http://localhost:8001"),
            model=text_model,
            timeout=vllm_config.get("timeout", 120),
        )
        blue_agent.set_llm_client(llm_client)
        logger.info(f"Blue Agent LLM (vLLM): model={text_model} (multimodal)")
    except Exception as e:
        logger.warning(f"Failed to init Blue LLM client: {e}")

    return {"red_agent": red_agent, "blue_agent": blue_agent}


def create_sample_data(n_samples: int = 1000, data_seed: int = 42) -> pd.DataFrame:
    """Create sample training data (consistent across experiments)."""
    np.random.seed(data_seed)
    return pd.DataFrame(
        {
            "category": np.random.choice(["A", "B", "C", "D", "E"], size=n_samples),
            "value": np.random.randn(n_samples) * 100 + 500,
            "count": np.random.randint(1, 100, size=n_samples),
            "date": pd.date_range("2024-01-01", periods=n_samples, freq="h"),
            "group": np.random.choice(["G1", "G2", "G3"], size=n_samples),
        }
    )


def run_single_seed(
    config: Dict[str, Any], seed: int, dry_run: bool = False
) -> Dict[str, Any]:
    """Run a single experiment with one seed."""
    experiment_name = config.get("experiment", {}).get(
        "name", "exp7_epo_vl7b_adversarial"
    )
    epo_coef = config.get("epo", {}).get("entropy_coef", 0.0)

    logger.info("=" * 60)
    logger.info(
        f"Exp7: VL-7B EPO Adversarial | seed={seed} | "
        f"epo_coef={epo_coef} | dry_run={dry_run}"
    )
    logger.info("=" * 60)

    trainer_config = create_trainer_config(config, seed, dry_run=dry_run)
    logger.info(f"  phase1_epochs: {trainer_config.phase1_epochs}")
    logger.info(f"  episodes_per_epoch: {trainer_config.phase1_episodes_per_epoch}")
    logger.info(f"  epo_entropy_coef: {trainer_config.epo_entropy_coef}")
    logger.info(f"  epo_apply_to: {trainer_config.epo_apply_to}")
    logger.info(f"  enable_blue_lora: {trainer_config.enable_lora_finetune}")
    logger.info(f"  enable_red_lora: {trainer_config.enable_red_lora_finetune}")

    train_data = create_sample_data(1000)
    val_data = create_sample_data(200)
    agents = create_agents(config)

    trainer = AdversarialTrainer(
        config=trainer_config,
        red_agent=agents["red_agent"],
        blue_agent=agents["blue_agent"],
    )

    start_time = time.time()
    results = trainer.train_phase1_only(train_data, val_data)
    duration = time.time() - start_time

    blue_lora_info = {}
    if trainer.lora_finetuner is not None:
        blue_lora_info = trainer.lora_finetuner.get_summary()

    red_lora_info = {}
    if trainer.red_lora_finetuner is not None:
        red_lora_info = trainer.red_lora_finetuner.get_summary()

    red_episode_stats = {}
    if trainer.red_episode_collector is not None:
        red_episode_stats = trainer.red_episode_collector.get_stats()

    summary = {
        "experiment": experiment_name,
        "seed": seed,
        "dry_run": dry_run,
        "start_time": datetime.now().isoformat(),
        "duration_seconds": duration,
        "duration_hours": duration / 3600,
        "config": {
            "phase1_epochs": trainer_config.phase1_epochs,
            "episodes_per_epoch": trainer_config.phase1_episodes_per_epoch,
            "epo_entropy_coef": trainer_config.epo_entropy_coef,
            "epo_apply_to": trainer_config.epo_apply_to,
            "negative_sample_ratio": trainer_config.negative_sample_ratio,
            "patience": trainer_config.patience,
            "enable_blue_lora": True,
            "enable_red_lora": True,
            "blue_vision_model": True,
            "blue_finetune_every_n_epochs": (
                trainer_config.lora_config.finetune_every_n_epochs
            ),
            "red_finetune_every_n_epochs": (
                trainer_config.red_lora_config.finetune_every_n_epochs
            ),
            "red_lora_finetune_offset": trainer_config.red_lora_finetune_offset,
            "red_strategy_mode": "freeform",
            "seed": seed,
        },
        "results": results,
        "blue_lora_info": blue_lora_info,
        "red_lora_info": red_lora_info,
        "red_episode_stats": red_episode_stats,
    }

    if results.get("blue_accuracy"):
        final_acc = results["blue_accuracy"][-1]
        max_acc = max(results["blue_accuracy"])
        logger.info(f"  Final Accuracy: {final_acc:.3f}")
        logger.info(f"  Max Accuracy: {max_acc:.3f}")
        logger.info(f"  Epochs completed: {len(results['epochs'])}")
        logger.info(f"  Duration: {duration/3600:.2f} hours")
        logger.info(
            f"  Blue LoRA runs: {blue_lora_info.get('total_finetune_runs', 0)}"
        )
        logger.info(
            f"  Red LoRA runs: {red_lora_info.get('total_finetune_runs', 0)}"
        )

    return summary


def save_results(
    summary: Dict[str, Any], results_dir: Path, seed: int
) -> Path:
    """Save experiment results to JSON."""
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = summary.get("experiment", "exp7_epo_vl7b_adversarial")
    filename = f"{experiment_name}_seed{seed}_{timestamp}.json"
    results_file = results_dir / filename

    with open(results_file, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info(f"Results saved to {results_file}")
    return results_file


def main():
    parser = argparse.ArgumentParser(
        description="Experiment 7: VL-7B EPO Adversarial Training"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Single seed (default: run all 3)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Dry run with minimal settings"
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help=(
            "Override training.phase1_epochs in the loaded yaml. Useful "
            "for sanity-run / pre-flight checks (e.g. --max-epochs 1 for "
            "1-epoch dry-run). When omitted, yaml value is used as-is."
        ),
    )
    parser.add_argument(
        "--no-wandb", action="store_true", help="Disable wandb logging"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Override config YAML path "
            "(default: configs/exp7_epo_vl7b_adversarial.yaml)"
        ),
    )
    args = parser.parse_args()

    # Configure logging
    logger.remove()
    logger.add(
        sys.stderr,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
        level="INFO",
    )

    config = load_config(args.config)
    if args.no_wandb:
        config.setdefault("logging", {})["use_wandb"] = False

    # v15 Phase 7 pre-flight: allow CLI to override yaml phase1_epochs for
    # sanity-run / 1-epoch dry-run without editing the config file.
    if args.max_epochs is not None:
        if args.max_epochs < 1:
            raise ValueError(
                f"--max-epochs must be >= 1, got {args.max_epochs}"
            )
        training_cfg = config.setdefault("training", {})
        original_epochs = training_cfg.get("phase1_epochs", 100)
        training_cfg["phase1_epochs"] = args.max_epochs
        logger.info(
            f"[--max-epochs] Overriding phase1_epochs: "
            f"{original_epochs} -> {args.max_epochs}"
        )

    _inject_vllm_env_settings(config)

    severity_values = config.get("severity_values")
    seeds = [args.seed] if args.seed is not None else SEEDS
    results_dir = Path(__file__).parent / "results"
    epo_coef = config.get("epo", {}).get("entropy_coef", 0.0)
    experiment_name = config.get("experiment", {}).get(
        "name", "exp7_epo_vl7b_adversarial"
    )

    logger.info(f"Experiment 7: VL-7B EPO Adversarial | {experiment_name}")
    logger.info(f"  seeds={seeds}, epo_coef={epo_coef}, dry_run={args.dry_run}")

    all_results = []
    for i, seed in enumerate(seeds):
        logger.info(f"\n{'='*60}")
        logger.info(f"Run {i+1}/{len(seeds)}, seed={seed}")
        logger.info(f"{'='*60}\n")

        from src.training.severity_config import (
            reset_severity_mapping,
            set_severity_mapping,
            get_severity_mapping,
        )
        reset_severity_mapping()
        if severity_values:
            set_severity_mapping(severity_values)
            logger.info(
                f"Severity mapping override applied (seed={seed}): "
                f"{get_severity_mapping()}"
            )
        else:
            logger.info(
                f"Severity mapping default (seed={seed}): "
                f"{get_severity_mapping()}"
            )

        summary = run_single_seed(config, seed, dry_run=args.dry_run)
        save_results(summary, results_dir, seed)
        all_results.append(summary)

    if len(all_results) > 1:
        logger.info("\n" + "=" * 60)
        logger.info("AGGREGATE RESULTS")
        logger.info("=" * 60)
        for r in all_results:
            results = r.get("results", {})
            if results.get("blue_accuracy"):
                s = r["seed"]
                final_acc = results["blue_accuracy"][-1]
                max_red_wr = max(results.get("red_win_rate", [0]))
                logger.info(
                    f"  Seed {s}: Blue Acc={final_acc:.3f}, "
                    f"Max Red WR={max_red_wr:.3f}"
                )


if __name__ == "__main__":
    main()
