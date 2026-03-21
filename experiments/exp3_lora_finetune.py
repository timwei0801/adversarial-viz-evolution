#!/usr/bin/env python
"""
Experiment 3: LoRA Fine-tuning for Blue Agent

Validates whether LoRA fine-tuning can improve Blue Agent accuracy
beyond the ~56% baseline observed in Issue #41 experiments.

Usage:
    python exp3_lora_finetune.py                    # Run all 3 seeds
    python exp3_lora_finetune.py --seed 42          # Run single seed
    python exp3_lora_finetune.py --dry-run           # Dry run to verify setup
    python exp3_lora_finetune.py --dry-run --seed 42 # Minimal dry run

Issue #46: Blue Agent LoRA 微調學習機制
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from loguru import logger

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.agents.blue_agent.agent import BlueAgent  # noqa: E402
from src.agents.red_agent.agent import RedAgent, RedAgentConfig  # noqa: E402
from src.llm.ollama_client import OllamaClient  # noqa: E402
from src.training.curriculum import CurriculumConfig  # noqa: E402
from src.training.episode_collector import EpisodeCollectorConfig  # noqa: E402
from src.training.lora_finetuner import LoRAConfig  # noqa: E402
from src.training.reward import RewardConfig  # noqa: E402
from src.training.trainer import AdversarialTrainer, TrainerConfig  # noqa: E402

SEEDS = [42, 123, 456]


def load_config() -> Dict[str, Any]:
    """Load experiment config from YAML."""
    config_path = Path(__file__).parent / "configs" / "exp3_lora_finetune.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_trainer_config(
    config: Dict[str, Any], seed: int, dry_run: bool = False
) -> TrainerConfig:
    """Create TrainerConfig with LoRA settings from experiment config."""
    training = config.get("training", {})
    curriculum = config.get("curriculum", {})
    reward = config.get("reward", {})
    lora = config.get("lora", {})
    ep_collector = config.get("episode_collector", {})
    output = config.get("output", {})
    logging_config = config.get("logging", {})

    # Build CurriculumConfig
    curriculum_config = CurriculumConfig(
        num_levels=curriculum.get("num_levels", 5),
        epochs_per_level=curriculum.get("epochs_per_level", 20),
        level_thresholds=curriculum.get(
            "level_thresholds", {1: 0.90, 2: 0.80, 3: 0.70, 4: 0.60, 5: 0.50}
        ),
        regression_thresholds=curriculum.get(
            "regression_thresholds", {1: 0.0, 2: 0.50, 3: 0.45, 4: 0.40, 5: 0.35}
        ),
        advance_patience=curriculum.get("advance_patience", 5),
        regress_patience=curriculum.get("regress_patience", 2),
        min_epochs_per_level=curriculum.get("min_epochs_per_level", 5),
    )

    # Build RewardConfig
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

    # Build LoRAConfig
    lora_config = LoRAConfig(
        base_model=lora.get("base_model", "unsloth/Qwen2.5-14B-Instruct-bnb-4bit"),
        lora_r=lora.get("lora_r", 16),
        lora_alpha=lora.get("lora_alpha", 16),
        lora_dropout=lora.get("lora_dropout", 0.0),
        learning_rate=lora.get("learning_rate", 2e-4),
        num_train_epochs=lora.get("num_train_epochs", 3),
        per_device_train_batch_size=lora.get("per_device_train_batch_size", 4),
        gradient_accumulation_steps=lora.get("gradient_accumulation_steps", 4),
        warmup_steps=lora.get("warmup_steps", 10),
        max_seq_length=lora.get("max_seq_length", 2048),
        bf16=lora.get("bf16", True),
        gguf_quantization=lora.get("gguf_quantization", "q4_k_m"),
        ollama_model_name=lora.get("ollama_model_name", "blue-agent-evolved"),
        finetune_every_n_epochs=lora.get("finetune_every_n_epochs", 10),
        min_episodes_for_finetune=lora.get("min_episodes_for_finetune", 100),
        output_dir=Path(f"outputs/exp3_lora_finetune/lora_checkpoints_seed{seed}"),
        gguf_output_dir=Path(f"outputs/exp3_lora_finetune/gguf_models_seed{seed}"),
    )

    # Build EpisodeCollectorConfig
    collector_config = EpisodeCollectorConfig(
        max_episodes=ep_collector.get("max_episodes", 1000),
        min_episodes_for_finetune=ep_collector.get("min_episodes_for_finetune", 100),
        balance_categories=ep_collector.get("balance_categories", True),
        max_per_category=ep_collector.get("max_per_category", 300),
        output_dir=Path(f"outputs/exp3_lora_finetune/sft_data_seed{seed}"),
    )

    # Dry run overrides
    phase1_epochs = training.get("phase1_epochs", 100)
    episodes_per_epoch = training.get("phase1_episodes_per_epoch", 100)
    if dry_run:
        phase1_epochs = 12  # Enough for 1 LoRA trigger at epoch 10
        episodes_per_epoch = 15
        lora_config.num_train_epochs = 1
        collector_config.min_episodes_for_finetune = 20

    # Build TrainerConfig
    trainer_config = TrainerConfig(
        phase1_epochs=phase1_epochs,
        phase1_episodes_per_epoch=episodes_per_epoch,
        batch_size=training.get("batch_size", 32),
        checkpoint_frequency=training.get("checkpoint_frequency", 10),
        eval_frequency=training.get("eval_frequency", 5),
        patience=training.get("patience", 25),
        min_delta=training.get("min_delta", 0.001),
        use_curriculum=curriculum.get("use_curriculum", True),
        use_adaptive_curriculum=curriculum.get("use_adaptive_curriculum", True),
        curriculum_config=curriculum_config,
        reward_config=reward_config,
        use_wandb=False if dry_run else logging_config.get("use_wandb", True),
        wandb_project=logging_config.get("wandb_project", "adversarial-viz-evolution"),
        wandb_run_name=f"exp3_lora_seed{seed}",
        output_dir=Path(
            output.get("base_dir", "outputs/exp3_lora_finetune") + f"_seed{seed}"
        ),
        checkpoint_dir=Path(
            output.get("checkpoint_dir", "checkpoints/exp3_lora_finetune")
            + f"_seed{seed}"
        ),
        log_dir=Path(
            output.get("log_dir", "logs/exp3_lora_finetune") + f"_seed{seed}"
        ),
        save_sample_charts=logging_config.get("save_sample_charts", True),
        sample_charts_per_epoch=logging_config.get("sample_charts_per_epoch", 5),
        red_subtlety_bonus=reward.get("red_subtlety_bonus", 0.15),
        blue_confidence_bonus=reward.get("blue_confidence_bonus", 0.1),
        blue_false_positive_penalty=reward.get("blue_false_positive_penalty", 0.3),
        negative_sample_ratio=training.get("negative_sample_ratio", 0.2),
        seed=seed,
        # LoRA fine-tuning settings
        enable_lora_finetune=True,
        lora_config=lora_config,
        episode_collector_config=collector_config,
    )

    return trainer_config


def create_agents(config: Dict[str, Any]) -> Dict[str, Any]:
    """Create Red and Blue agents with LLM integration."""
    agents_config = config.get("agents", {})
    ollama_config = config.get("ollama", {})
    blue_cfg = agents_config.get("blue_agent", {})

    # Red Agent (rule-based for Phase 1)
    red_agent_config = RedAgentConfig()
    red_agent_config.strategy_mode = "rule_based"
    red_agent = RedAgent(config=red_agent_config)

    # Blue Agent with LLM
    blue_agent = BlueAgent()
    text_model = blue_cfg.get("text_model", "qwen2.5:14b")
    vision_model = blue_cfg.get("vision_model", "llava:13b")
    base_url = ollama_config.get("base_url", "http://localhost:11434")
    timeout = ollama_config.get("timeout", 120)

    try:
        llm_client = OllamaClient(
            base_url=base_url,
            text_model=text_model,
            vision_model=vision_model,
            timeout=timeout,
        )
        blue_agent.set_llm_client(llm_client)
        logger.info(f"Blue Agent LLM: text={text_model}, vision={vision_model}")
    except Exception as e:
        logger.warning(f"Failed to init Ollama client: {e}. Using rule-based fallback.")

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
    logger.info(f"Exp3: LoRA Fine-tuning | seed={seed} | dry_run={dry_run}")
    logger.info("=" * 60)

    # Create configs
    trainer_config = create_trainer_config(config, seed, dry_run=dry_run)
    logger.info(f"  phase1_epochs: {trainer_config.phase1_epochs}")
    logger.info(f"  episodes_per_epoch: {trainer_config.phase1_episodes_per_epoch}")
    logger.info(f"  enable_lora_finetune: {trainer_config.enable_lora_finetune}")
    logger.info(
        f"  finetune_every_n_epochs: "
        f"{trainer_config.lora_config.finetune_every_n_epochs}"
    )
    logger.info(
        f"  min_episodes_for_finetune: "
        f"{trainer_config.lora_config.min_episodes_for_finetune}"
    )

    # Create data
    train_data = create_sample_data(1000)
    val_data = create_sample_data(200)

    # Create agents
    agents = create_agents(config)

    # Initialize trainer
    trainer = AdversarialTrainer(
        config=trainer_config,
        red_agent=agents["red_agent"],
        blue_agent=agents["blue_agent"],
    )

    # Run training
    start_time = time.time()
    results = trainer.train_phase1_only(train_data, val_data)
    duration = time.time() - start_time

    # Collect LoRA fine-tuning info
    lora_info = {}
    if trainer.lora_finetuner is not None:
        lora_info = trainer.lora_finetuner.get_summary()

    # Build result summary
    summary = {
        "experiment": "exp3_lora_finetune",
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
            "enable_lora_finetune": True,
            "finetune_every_n_epochs": (
                trainer_config.lora_config.finetune_every_n_epochs
            ),
            "min_episodes_for_finetune": (
                trainer_config.lora_config.min_episodes_for_finetune
            ),
            "lora_r": trainer_config.lora_config.lora_r,
            "lora_alpha": trainer_config.lora_config.lora_alpha,
            "learning_rate": trainer_config.lora_config.learning_rate,
            "seed": seed,
        },
        "results": results,
        "lora_finetune_info": lora_info,
    }

    # Print key metrics
    if results.get("blue_accuracy"):
        final_acc = results["blue_accuracy"][-1]
        max_acc = max(results["blue_accuracy"])
        logger.info(f"  Final Accuracy: {final_acc:.3f}")
        logger.info(f"  Max Accuracy: {max_acc:.3f}")
        logger.info(f"  Epochs completed: {len(results['epochs'])}")
        logger.info(f"  Duration: {duration/3600:.2f} hours")
        logger.info(f"  LoRA fine-tune runs: {lora_info.get('total_finetune_runs', 0)}")

    return summary


def save_results(
    summary: Dict[str, Any], results_dir: Path, seed: int
) -> Path:
    """Save experiment results to JSON."""
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"exp3_lora_finetune_seed{seed}_{timestamp}.json"
    results_file = results_dir / filename

    with open(results_file, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info(f"Results saved to {results_file}")
    return results_file


def main():
    parser = argparse.ArgumentParser(
        description="Experiment 3: LoRA Fine-tuning for Blue Agent (Issue #46)"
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
    config = load_config()
    if args.no_wandb:
        config.setdefault("logging", {})["use_wandb"] = False

    # Determine seeds
    seeds = [args.seed] if args.seed is not None else SEEDS
    results_dir = Path(__file__).parent / "results"

    logger.info(f"Experiment 3: LoRA Fine-tuning | seeds={seeds}")
    logger.info(f"Dry run: {args.dry_run}")

    all_results = []
    for i, seed in enumerate(seeds):
        logger.info(f"\n{'='*60}")
        logger.info(f"Run {i+1}/{len(seeds)}, seed={seed}")
        logger.info(f"{'='*60}\n")

        summary = run_single_seed(config, seed, dry_run=args.dry_run)
        save_results(summary, results_dir, seed)
        all_results.append(summary)

    # Print aggregate summary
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
                lora_runs = r.get("lora_finetune_info", {}).get(
                    "total_finetune_runs", 0
                )
                logger.info(
                    f"  seed={seed}: acc={final_acc:.3f} "
                    f"(max={max_acc:.3f}), "
                    f"epochs={epochs}, "
                    f"time={hours:.2f}h, "
                    f"lora_runs={lora_runs}"
                )

        # Compute averages
        accs = [
            r["results"]["blue_accuracy"][-1]
            for r in all_results
            if r.get("results", {}).get("blue_accuracy")
        ]
        if accs:
            logger.info(f"\n  Avg Accuracy: {np.mean(accs):.3f} ± {np.std(accs):.3f}")

    logger.info("Experiment 3 completed!")
    return all_results


if __name__ == "__main__":
    main()
