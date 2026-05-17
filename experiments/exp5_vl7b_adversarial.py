#!/usr/bin/env python
"""
Experiment 5: VL-7B Multimodal Adversarial Training

Extends exp4 (Dual Agent LoRA co-evolution) with:
- Qwen2.5-VL-7B-Instruct as base model (multimodal, not text-only 14B)
- Vision encoder LoRA via --enable-tower-connector-lora (vLLM PR #26674)
- Blue Agent vision analysis actually works (was broken in exp4 with 14B)
- Episode collector saves chart images for vision LoRA training
- sitecustomize patch for vLLM 0.15.1 + transformers 5.x compat

Usage:
    python exp5_vl7b_adversarial.py                    # Run all 3 seeds
    python exp5_vl7b_adversarial.py --seed 42          # Run single seed
    python exp5_vl7b_adversarial.py --dry-run           # Dry run
    python exp5_vl7b_adversarial.py --dry-run --seed 42 # Minimal dry run

ADR: docs/decisions/2026-04-10-issue49-vllm-vl-compat.md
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

SEEDS = [42, 123, 456]


def load_config(config_path: Path | None = None) -> Dict[str, Any]:
    """Load experiment config from YAML."""
    if config_path is None:
        config_path = (
            Path(__file__).parent / "configs" / "exp5_vl7b_adversarial.yaml"
        )
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _inject_vllm_env_settings(config: Dict[str, Any]) -> None:
    """Inject vLLM settings from YAML into environment variables.

    VLLMClient reads settings via pydantic-settings (from env vars).
    The YAML vllm section needs to be bridged to env vars so that
    VLLMClient._restart_vllm_with_adapters() picks them up.

    This must be called BEFORE creating any VLLMClient instances.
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

    # Also set the provider to vllm
    os.environ["PROVIDER"] = "vllm"

    # Reload pydantic settings so VLLMClient picks up the new env vars
    settings = reload_settings()
    logger.info(
        f"vLLM settings injected: gpu_id={settings.vllm_gpu_id}, "
        f"model={settings.vllm_model}, "
        f"util={settings.vllm_gpu_memory_utilization}, "
        f"tower_lora={settings.vllm_enable_tower_connector_lora}"
    )


def _build_lora_config(
    lora_section: Dict[str, Any], seed: int, name: str, output_base: str
) -> LoRAConfig:
    """Build a LoRAConfig from a YAML section (with vision model support)."""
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
    )


def create_trainer_config(
    config: Dict[str, Any], seed: int, dry_run: bool = False
) -> TrainerConfig:
    """Create TrainerConfig with VL-7B dual LoRA settings."""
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
        "name", "exp5_vl7b_adversarial"
    )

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
        # exp6sysopt 修8: wire lower_level_ratio from yaml.
        # Default 0.30 preserves exp5/5b/5c/5d/5d2/5e behaviour when key absent.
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

    blue_lora_config = _build_lora_config(
        blue_lora, seed, "blue-agent-evolved", output_base
    )
    red_lora_config = _build_lora_config(
        red_lora, seed, "red-agent-evolved", output_base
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
        enable_lora_finetune=True,
        lora_config=blue_lora_config,
        episode_collector_config=collector_config,
        enable_red_lora_finetune=True,
        red_lora_config=red_lora_config,
        red_episode_collector_config=red_collector_config,
        red_lora_finetune_offset=config.get("red_lora_finetune_offset", 5),
        red_coldstart_sft_path=training.get("red_coldstart_sft_path"),
        # exp5d: optional combo-repetition penalty on Red freeform reward.
        # Default 0.0 preserves exp5 / 5b / 5c behaviour.
        red_combo_penalty_weight=reward.get("red_combo_penalty_weight", 0.0),
        red_combo_penalty_window=reward.get("red_combo_penalty_window", 50),
        # exp5e: penalty curve power. Default 1.0 = linear exp5d formula.
        red_combo_penalty_power=reward.get("red_combo_penalty_power", 1.0),
        # exp6sysopt: monotonic learnability reward (default off, backward compat).
        red_learnability_v2=reward.get("red_learnability_v2", False),
        red_learnability_detection_threshold=reward.get(
            "red_learnability_detection_threshold", 0.5
        ),
        # exp6sysopt-followup B (v6e): empirical-success-aware reward.
        # Default 0.0 preserves prior runs (v5 and earlier).
        red_empirical_success_weight=reward.get(
            "red_empirical_success_weight", 0.0
        ),
        red_empirical_success_window=reward.get(
            "red_empirical_success_window", 100
        ),
        red_empirical_success_cold_start=reward.get(
            "red_empirical_success_cold_start", 5
        ),
    )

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

    # Red Agent in freeform mode with VL-7B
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

    # Blue Agent with VL-7B (vision actually works now)
    # exp6sysopt: wire detection_threshold from yaml so configs can override
    # the default 0.5 (e.g. exp6sysopt sets 0.4 to break the threshold/learnability deadlock)
    from src.agents.blue_agent.agent import BlueAgentConfig
    blue_agent_config = BlueAgentConfig()
    detection_threshold = blue_cfg.get("detection_threshold")
    if detection_threshold is not None:
        blue_agent_config.confidence_threshold = float(detection_threshold)
        logger.info(
            f"Blue Agent confidence_threshold = {blue_agent_config.confidence_threshold} (from yaml)"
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
    logger.info("=" * 60)
    logger.info(f"Exp5: VL-7B Adversarial | seed={seed} | dry_run={dry_run}")
    logger.info("=" * 60)

    trainer_config = create_trainer_config(config, seed, dry_run=dry_run)
    logger.info(f"  phase1_epochs: {trainer_config.phase1_epochs}")
    logger.info(f"  episodes_per_epoch: {trainer_config.phase1_episodes_per_epoch}")
    logger.info(f"  enable_blue_lora: {trainer_config.enable_lora_finetune}")
    logger.info(f"  enable_red_lora: {trainer_config.enable_red_lora_finetune}")
    logger.info(f"  blue_vision_model: True (VL-7B)")
    logger.info(
        f"  blue_finetune_every: "
        f"{trainer_config.lora_config.finetune_every_n_epochs} epochs"
    )
    logger.info(
        f"  red_finetune_every: "
        f"{trainer_config.red_lora_config.finetune_every_n_epochs} epochs "
        f"(offset={trainer_config.red_lora_finetune_offset})"
    )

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

    experiment_name = config.get("experiment", {}).get(
        "name", "exp5_vl7b_adversarial"
    )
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
    experiment_name = summary.get("experiment", "exp5_vl7b_adversarial")
    filename = f"{experiment_name}_seed{seed}_{timestamp}.json"
    results_file = results_dir / filename

    with open(results_file, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info(f"Results saved to {results_file}")
    return results_file


def main():
    parser = argparse.ArgumentParser(
        description="Experiment 5: VL-7B Multimodal Adversarial Training"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Single seed (default: run all 3)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Dry run with minimal settings"
    )
    parser.add_argument(
        "--no-wandb", action="store_true", help="Disable wandb logging"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Override config YAML path (default: configs/exp5_vl7b_adversarial.yaml)",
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

    # Load config
    config = load_config(args.config)
    if args.no_wandb:
        config.setdefault("logging", {})["use_wandb"] = False

    # Inject vLLM settings from YAML to env vars BEFORE creating any clients
    _inject_vllm_env_settings(config)

    # Severity mapping override is yaml-driven (exp5c+).
    # Default mapping (SUBTLE=0.3, MODERATE=0.6, OBVIOUS=0.9) is preserved
    # when the key is absent, keeping exp5 / exp5b behaviour unchanged.
    # exp6sysopt: re-apply per seed so multi-seed runs do not inherit a stale
    # mapping from a previous seed (process-level global state).
    severity_values = config.get("severity_values")

    # Determine seeds
    seeds = [args.seed] if args.seed is not None else SEEDS
    results_dir = Path(__file__).parent / "results"

    logger.info(f"Experiment 5: VL-7B Adversarial | seeds={seeds}")
    logger.info(f"Dry run: {args.dry_run}")

    all_results = []
    for i, seed in enumerate(seeds):
        logger.info(f"\n{'='*60}")
        logger.info(f"Run {i+1}/{len(seeds)}, seed={seed}")
        logger.info(f"{'='*60}\n")

        # exp6sysopt fix: reset severity mapping per seed before applying.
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
                seed = r["seed"]
                final_acc = results["blue_accuracy"][-1]
                max_acc = max(results["blue_accuracy"])
                epochs = len(results["epochs"])
                hours = r.get("duration_hours", 0)
                blue_runs = r.get("blue_lora_info", {}).get(
                    "total_finetune_runs", 0
                )
                red_runs = r.get("red_lora_info", {}).get(
                    "total_finetune_runs", 0
                )
                logger.info(
                    f"  seed={seed}: acc={final_acc:.3f} "
                    f"(max={max_acc:.3f}), "
                    f"epochs={epochs}, "
                    f"time={hours:.2f}h, "
                    f"blue_lora={blue_runs}, "
                    f"red_lora={red_runs}"
                )

        accs = [
            r["results"]["blue_accuracy"][-1]
            for r in all_results
            if r.get("results", {}).get("blue_accuracy")
        ]
        if accs:
            logger.info(f"\n  Avg Accuracy: {np.mean(accs):.3f} +/- {np.std(accs):.3f}")

    logger.info("Experiment 5 completed!")
    return all_results


if __name__ == "__main__":
    main()
