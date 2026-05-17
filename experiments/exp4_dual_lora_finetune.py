#!/usr/bin/env python
"""
Experiment 4: Dual Agent LoRA Fine-tuning (Red + Blue co-evolution)

Validates whether dual-agent LoRA co-evolution improves upon single-agent
LoRA (exp3). Red Agent operates in freeform mode with LoRA fine-tuning,
enabling it to discover novel deception techniques.

Usage:
    python exp4_dual_lora_finetune.py                    # Run all 3 seeds
    python exp4_dual_lora_finetune.py --seed 42          # Run single seed
    python exp4_dual_lora_finetune.py --dry-run           # Dry run to verify setup
    python exp4_dual_lora_finetune.py --dry-run --seed 42 # Minimal dry run

Issue #49: Red Agent LoRA 微調學習機制
"""

import argparse
import json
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
from src.llm.ollama_client import OllamaClient  # noqa: E402
from src.llm.vllm_client import VLLMClient  # noqa: E402
from src.training.curriculum import CurriculumConfig  # noqa: E402
from src.training.episode_collector import EpisodeCollectorConfig  # noqa: E402
from src.training.lora_finetuner import LoRAConfig  # noqa: E402
from src.training.red_episode_collector import RedEpisodeCollectorConfig  # noqa: E402
from src.training.reward import RewardConfig  # noqa: E402
from src.training.trainer import AdversarialTrainer, TrainerConfig  # noqa: E402

SEEDS = [42, 123, 456]


def load_config() -> Dict[str, Any]:
    """Load experiment config from YAML."""
    config_path = Path(__file__).parent / "configs" / "exp4_dual_lora_finetune.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _build_lora_config(
    lora_section: Dict[str, Any], seed: int, name: str, output_base: str
) -> LoRAConfig:
    """Build a LoRAConfig from a YAML section."""
    return LoRAConfig(
        backend=lora_section.get("backend", "vllm"),
        base_model=lora_section.get(
            "base_model", "unsloth/Qwen2.5-14B-Instruct-bnb-4bit"
        ),
        lora_r=lora_section.get("lora_r", 16),
        lora_alpha=lora_section.get("lora_alpha", 16),
        lora_dropout=lora_section.get("lora_dropout", 0.0),
        learning_rate=lora_section.get("learning_rate", 2e-4),
        num_train_epochs=lora_section.get("num_train_epochs", 3),
        per_device_train_batch_size=lora_section.get("per_device_train_batch_size", 4),
        gradient_accumulation_steps=lora_section.get("gradient_accumulation_steps", 4),
        warmup_steps=lora_section.get("warmup_steps", 10),
        max_seq_length=lora_section.get("max_seq_length", 2048),
        bf16=lora_section.get("bf16", True),
        gguf_quantization=lora_section.get("gguf_quantization", "q4_k_m"),
        ollama_model_name=lora_section.get("ollama_model_name", name),
        vllm_adapter_name=lora_section.get("vllm_adapter_name", name),
        finetune_every_n_epochs=lora_section.get("finetune_every_n_epochs", 10),
        min_episodes_for_finetune=lora_section.get("min_episodes_for_finetune", 100),
        training_device=lora_section.get("training_device", "1"),
        output_dir=Path(f"{output_base}/{name}_lora_checkpoints_seed{seed}"),
        gguf_output_dir=Path(f"{output_base}/{name}_gguf_models_seed{seed}"),
    )


def create_trainer_config(
    config: Dict[str, Any], seed: int, dry_run: bool = False
) -> TrainerConfig:
    """Create TrainerConfig with dual LoRA settings from experiment config."""
    training = config.get("training", {})
    curriculum = config.get("curriculum", {})
    reward = config.get("reward", {})
    blue_lora = config.get("blue_lora", {})
    red_lora = config.get("red_lora", {})
    ep_collector = config.get("episode_collector", {})
    red_ep_collector = config.get("red_episode_collector", {})
    output = config.get("output", {})
    logging_config = config.get("logging", {})

    output_base = output.get("base_dir", "outputs/exp4_dual_lora_finetune")

    # Build CurriculumConfig (Issue #49 Phase 1: dynamic advancement)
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
        use_dynamic_advancement=curriculum.get("use_dynamic_advancement", True),
        dynamic_advance_window=curriculum.get("dynamic_advance_window", 10),
        dynamic_advance_min_red_wr=curriculum.get("dynamic_advance_min_red_wr", 0.15),
        dynamic_advance_require_trend=curriculum.get("dynamic_advance_require_trend", True),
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

    # Build Blue LoRAConfig
    blue_lora_config = _build_lora_config(
        blue_lora, seed, "blue-agent-evolved", output_base
    )

    # Build Red LoRAConfig
    red_lora_config = _build_lora_config(
        red_lora, seed, "red-agent-evolved", output_base
    )

    # Build Blue EpisodeCollectorConfig
    collector_config = EpisodeCollectorConfig(
        max_episodes=ep_collector.get("max_episodes", 1000),
        min_episodes_for_finetune=ep_collector.get("min_episodes_for_finetune", 100),
        balance_categories=ep_collector.get("balance_categories", True),
        max_per_category=ep_collector.get("max_per_category", 300),
        output_dir=Path(f"{output_base}/blue_sft_data_seed{seed}"),
    )

    # Build Red EpisodeCollectorConfig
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
        phase1_epochs = 25  # Blue LoRA at epoch 9, Red LoRA at epoch 14
        episodes_per_epoch = 15
        blue_lora_config.num_train_epochs = 1
        red_lora_config.num_train_epochs = 1
        collector_config.min_episodes_for_finetune = 20
        red_collector_config.min_episodes_for_finetune = 10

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
        wandb_run_name=f"exp4_dual_lora_seed{seed}",
        output_dir=Path(f"{output_base}_seed{seed}"),
        checkpoint_dir=Path(
            output.get("checkpoint_dir", "checkpoints/exp4_dual_lora_finetune")
            + f"_seed{seed}"
        ),
        log_dir=Path(
            output.get("log_dir", "logs/exp4_dual_lora_finetune") + f"_seed{seed}"
        ),
        save_sample_charts=logging_config.get("save_sample_charts", True),
        sample_charts_per_epoch=logging_config.get("sample_charts_per_epoch", 5),
        red_subtlety_bonus=reward.get("red_subtlety_bonus", 0.15),
        blue_confidence_bonus=reward.get("blue_confidence_bonus", 0.1),
        blue_false_positive_penalty=reward.get("blue_false_positive_penalty", 0.3),
        negative_sample_ratio=training.get("negative_sample_ratio", 0.2),
        seed=seed,
        # Blue LoRA fine-tuning
        enable_lora_finetune=True,
        lora_config=blue_lora_config,
        episode_collector_config=collector_config,
        # Red LoRA fine-tuning (Issue #49)
        enable_red_lora_finetune=True,
        red_lora_config=red_lora_config,
        red_episode_collector_config=red_collector_config,
        red_lora_finetune_offset=config.get("red_lora_finetune_offset", 5),
        # Issue #49 Phase 1: Red Agent cold-start SFT
        red_coldstart_sft_path=training.get("red_coldstart_sft_path"),
    )

    return trainer_config


def _create_llm_client(
    backend: str, config: Dict[str, Any], text_model: str, vision_model: str = ""
):
    """Create LLM client based on backend type."""
    if backend == "vllm":
        vllm_config = config.get("vllm", {})
        base_url = vllm_config.get("base_url", "http://localhost:8001")
        model = text_model or vllm_config.get("model", "Qwen/Qwen2.5-14B-Instruct")
        timeout = vllm_config.get("timeout", 120)
        return VLLMClient(base_url=base_url, model=model, timeout=timeout)
    else:
        ollama_config = config.get("ollama", {})
        base_url = ollama_config.get("base_url", "http://localhost:11434")
        timeout = ollama_config.get("timeout", 120)
        return OllamaClient(
            base_url=base_url,
            text_model=text_model,
            vision_model=vision_model,
            timeout=timeout,
        )


def create_agents(config: Dict[str, Any]) -> Dict[str, Any]:
    """Create Red and Blue agents with LLM integration."""
    agents_config = config.get("agents", {})
    llm_backend = config.get("llm_backend", "ollama")
    red_cfg = agents_config.get("red_agent", {})
    blue_cfg = agents_config.get("blue_agent", {})

    # Red Agent in freeform mode with LLM (Issue #49)
    red_agent_config = RedAgentConfig()
    red_agent_config.strategy_mode = red_cfg.get("strategy_mode", "freeform")

    red_llm_client = None
    if red_agent_config.strategy_mode == "freeform":
        try:
            red_text_model = red_cfg.get("text_model", "qwen2.5:14b")
            red_llm_client = _create_llm_client(
                red_cfg.get("llm_backend", llm_backend),
                config,
                text_model=red_text_model,
            )
            logger.info(
                f"Red Agent LLM (freeform, {llm_backend}): text={red_text_model}"
            )
        except Exception as e:
            logger.warning(f"Failed to init Red LLM client: {e}")
            red_agent_config.strategy_mode = "rule_based"
            logger.info("Falling back to rule_based mode")

    red_agent = RedAgent(config=red_agent_config, llm_client=red_llm_client)

    # Blue Agent with LLM
    blue_agent = BlueAgent()
    text_model = blue_cfg.get("text_model", "qwen2.5:14b")
    vision_model = blue_cfg.get("vision_model", "llava:13b")

    try:
        llm_client = _create_llm_client(
            blue_cfg.get("llm_backend", llm_backend),
            config,
            text_model=text_model,
            vision_model=vision_model,
        )
        blue_agent.set_llm_client(llm_client)
        logger.info(f"Blue Agent LLM ({llm_backend}): text={text_model}")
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
    logger.info(f"Exp4: Dual LoRA Co-evolution | seed={seed} | dry_run={dry_run}")
    logger.info("=" * 60)

    # Create configs
    trainer_config = create_trainer_config(config, seed, dry_run=dry_run)
    logger.info(f"  phase1_epochs: {trainer_config.phase1_epochs}")
    logger.info(f"  episodes_per_epoch: {trainer_config.phase1_episodes_per_epoch}")
    logger.info(f"  enable_blue_lora: {trainer_config.enable_lora_finetune}")
    logger.info(f"  enable_red_lora: {trainer_config.enable_red_lora_finetune}")
    logger.info(
        f"  blue_finetune_every: "
        f"{trainer_config.lora_config.finetune_every_n_epochs} epochs"
    )
    logger.info(
        f"  red_finetune_every: "
        f"{trainer_config.red_lora_config.finetune_every_n_epochs} epochs "
        f"(offset={trainer_config.red_lora_finetune_offset})"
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
    blue_lora_info = {}
    if trainer.lora_finetuner is not None:
        blue_lora_info = trainer.lora_finetuner.get_summary()

    red_lora_info = {}
    if trainer.red_lora_finetuner is not None:
        red_lora_info = trainer.red_lora_finetuner.get_summary()

    red_episode_stats = {}
    if trainer.red_episode_collector is not None:
        red_episode_stats = trainer.red_episode_collector.get_stats()

    # Build result summary
    summary = {
        "experiment": "exp4_dual_lora_finetune",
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

    # Print key metrics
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
        logger.info(
            f"  Red episodes: {red_episode_stats.get('total_episodes', 0)} "
            f"(success rate: {red_episode_stats.get('success_rate', 0):.2f})"
        )

    return summary


def save_results(
    summary: Dict[str, Any], results_dir: Path, seed: int
) -> Path:
    """Save experiment results to JSON."""
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"exp4_dual_lora_finetune_seed{seed}_{timestamp}.json"
    results_file = results_dir / filename

    with open(results_file, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info(f"Results saved to {results_file}")
    return results_file


def main():
    parser = argparse.ArgumentParser(
        description="Experiment 4: Dual Agent LoRA Co-evolution (Issue #49)"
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

    logger.info(f"Experiment 4: Dual LoRA Co-evolution | seeds={seeds}")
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

        # Compute averages
        accs = [
            r["results"]["blue_accuracy"][-1]
            for r in all_results
            if r.get("results", {}).get("blue_accuracy")
        ]
        if accs:
            logger.info(f"\n  Avg Accuracy: {np.mean(accs):.3f} ± {np.std(accs):.3f}")

    logger.info("Experiment 4 completed!")
    return all_results


if __name__ == "__main__":
    main()
