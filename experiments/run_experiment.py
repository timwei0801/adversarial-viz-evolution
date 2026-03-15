#!/usr/bin/env python
"""
Experiment Runner for Phase 1 Adversarial Training

This script runs experiments defined in the configs/ directory.

Usage:
    python run_experiment.py --exp 1                    # Run experiment 1 (baseline)
    python run_experiment.py --exp 2 --variant with_curriculum
    python run_experiment.py --exp 3 --variant gpt4_both
    python run_experiment.py --exp 4 --n-trials 10      # Hyperparameter search
    python run_experiment.py --exp 1 --dry-run          # Dry run (no actual training)

Issue #14: Phase 1 實驗與調優
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from loguru import logger

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.agents.blue_agent.agent import BlueAgent  # noqa: E402
from src.agents.red_agent.agent import RedAgent, RedAgentConfig  # noqa: E402
from src.llm.ollama_client import OllamaClient  # noqa: E402
from src.training.curriculum import CurriculumConfig  # noqa: E402
from src.training.reward import RewardConfig  # noqa: E402
from src.training.trainer import (  # noqa: E402
    SEED_LIST,
    AdversarialTrainer,
    TrainerConfig,
)


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment run."""

    name: str
    description: str
    variant: Optional[str] = None
    trainer_config: TrainerConfig = field(default_factory=TrainerConfig)
    curriculum_config: CurriculumConfig = field(default_factory=CurriculumConfig)
    reward_config: RewardConfig = field(default_factory=RewardConfig)
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    dry_run: bool = False


class ExperimentRunner:
    """
    Experiment Runner for Phase 1 Training.

    Handles:
    - Loading experiment configurations
    - Setting up training environment
    - Running experiments
    - Saving results
    """

    def __init__(self, config_dir: Optional[Path] = None):
        """
        Initialize the experiment runner.

        Args:
            config_dir: Directory containing experiment configs
        """
        self.config_dir = config_dir or Path(__file__).parent / "configs"
        self.results_dir = Path(__file__).parent / "results"
        self.results_dir.mkdir(exist_ok=True)

        # Map experiment numbers to config files
        self.exp_configs = {
            1: "exp1_baseline.yaml",
            2: "exp2_curriculum.yaml",
            3: "exp3_llm_comparison.yaml",
            4: "exp4_hyperparam.yaml",
            5: "exp5_ablation_mode.yaml",
            # Issue #32: New multi-seed experiments
            6: "exp6_baseline_no_learning.yaml",
            7: "exp7_learning_mechanism.yaml",
            8: "exp8_detection_mode_ablation.yaml",
            9: "exp9_curriculum_ablation.yaml",
            10: "exp10_combo_strategy.yaml",
            11: "exp11_llm_model.yaml",
        }

    def load_config(self, exp_num: int) -> Dict[str, Any]:
        """Load experiment configuration from YAML file."""
        config_file = self.config_dir / self.exp_configs.get(exp_num, "")

        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_file}")

        with open(config_file, "r") as f:
            config = yaml.safe_load(f)

        logger.info(f"Loaded config from {config_file}")
        return config

    def create_trainer_config(
        self,
        config: Dict[str, Any],
        variant: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> TrainerConfig:
        """Create TrainerConfig from experiment config dict."""
        training = config.get("training", {})
        curriculum = config.get("curriculum", {})
        reward = config.get("reward", {})
        output = config.get("output", {})
        logging_config = config.get("logging", {})

        # Handle variants
        if variant and "variants" in config:
            for v in config["variants"]:
                if v["name"] == variant:
                    # Merge variant-specific settings
                    if "training" in v:
                        training.update(v["training"])
                    if "curriculum" in v:
                        curriculum.update(v["curriculum"])
                    if "agents" in v:
                        config["agents"] = v["agents"]
                    break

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
            advance_patience=curriculum.get("advance_patience", 3),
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

        # Build variant suffix for output paths
        variant_suffix = f"_{variant}" if variant else ""

        # Build TrainerConfig
        trainer_config = TrainerConfig(
            phase1_epochs=training.get("phase1_epochs", 100),
            phase1_episodes_per_epoch=training.get("phase1_episodes_per_epoch", 50),
            batch_size=training.get("batch_size", 32),
            checkpoint_frequency=training.get("checkpoint_frequency", 10),
            eval_frequency=training.get("eval_frequency", 5),
            patience=training.get("patience", 15),
            min_delta=training.get("min_delta", 0.001),
            use_curriculum=curriculum.get("use_curriculum", True),
            use_adaptive_curriculum=curriculum.get("use_adaptive_curriculum", True),
            curriculum_config=curriculum_config,
            reward_config=reward_config,
            use_wandb=logging_config.get("use_wandb", True),
            wandb_project=logging_config.get(
                "wandb_project", "adversarial-viz-evolution"
            ),
            wandb_run_name=logging_config.get("wandb_run_name", "experiment")
            + variant_suffix,
            output_dir=Path(output.get("base_dir", "outputs") + variant_suffix),
            checkpoint_dir=Path(
                output.get("checkpoint_dir", "checkpoints") + variant_suffix
            ),
            log_dir=Path(output.get("log_dir", "logs") + variant_suffix),
            save_sample_charts=logging_config.get("save_sample_charts", True),
            sample_charts_per_epoch=logging_config.get("sample_charts_per_epoch", 5),
            red_subtlety_bonus=reward.get("red_subtlety_bonus", 0.15),
            blue_confidence_bonus=reward.get("blue_confidence_bonus", 0.1),
            blue_false_positive_penalty=reward.get("blue_false_positive_penalty", 0.3),
            blue_detection_mode=training.get("blue_detection_mode", "comprehensive"),
            negative_sample_ratio=training.get("negative_sample_ratio", 0.2),
            seed=seed,
        )

        return trainer_config

    def create_sample_data(
        self, n_samples: int = 1000, data_seed: int = 42
    ) -> pd.DataFrame:
        """Create sample training data.

        Args:
            n_samples: Number of data samples.
            data_seed: Seed for data generation (fixed for consistent data).
        """
        import numpy as np

        np.random.seed(data_seed)

        # Generate diverse sample data
        data = pd.DataFrame(
            {
                "category": np.random.choice(["A", "B", "C", "D", "E"], size=n_samples),
                "value": np.random.randn(n_samples) * 100 + 500,
                "count": np.random.randint(1, 100, size=n_samples),
                "date": pd.date_range("2024-01-01", periods=n_samples, freq="h"),
                "group": np.random.choice(["G1", "G2", "G3"], size=n_samples),
            }
        )

        return data

    def create_agents(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create agents with LLM integration based on YAML config.

        Reads the 'agents' and 'ollama' sections from the experiment config
        and creates properly initialized Red/Blue agents with LLM clients.

        Args:
            config: Full experiment config dict (from YAML)

        Returns:
            Dict with 'red_agent' and 'blue_agent' keys
        """
        agents_config = config.get("agents", {})
        ollama_config = config.get("ollama", {})

        red_cfg = agents_config.get("red_agent", {})
        blue_cfg = agents_config.get("blue_agent", {})

        agents: Dict[str, Any] = {}

        # --- Red Agent ---
        red_agent_config = RedAgentConfig()
        if red_cfg.get("llm_backend") == "ollama":
            red_agent_config.strategy_mode = "rule_based"  # Phase 1 uses rule-based
        agents["red_agent"] = RedAgent(config=red_agent_config)

        # --- Blue Agent with LLM ---
        blue_agent = BlueAgent()

        if blue_cfg.get("llm_backend") == "ollama":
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
                logger.info(
                    f"Blue Agent LLM enabled: text={text_model}, "
                    f"vision={vision_model}"
                )
            except Exception as e:
                logger.warning(
                    f"Failed to initialize Ollama client: {e}. "
                    f"Blue Agent will use rule-based fallback."
                )

        agents["blue_agent"] = blue_agent

        return agents

    def run_experiment(
        self,
        exp_num: int,
        variant: Optional[str] = None,
        dry_run: bool = False,
        seed: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Run a single experiment.

        Args:
            exp_num: Experiment number (1-5)
            variant: Variant name for experiments with multiple configurations
            dry_run: If True, only validate setup without training
            seed: Random seed for reproducibility
            **kwargs: Additional arguments to override config

        Returns:
            Experiment results dictionary
        """
        logger.info("=" * 60)
        logger.info(f"Running Experiment {exp_num}")
        if variant:
            logger.info(f"Variant: {variant}")
        if seed is not None:
            logger.info(f"Seed: {seed}")
        logger.info("=" * 60)

        # Load config
        config = self.load_config(exp_num)
        exp_name = config.get("experiment", {}).get("name", f"exp{exp_num}")

        # Create trainer config with seed
        trainer_config = self.create_trainer_config(config, variant, seed=seed)

        # Override with kwargs (flat TrainerConfig attributes)
        for key, value in kwargs.items():
            if hasattr(trainer_config, key):
                setattr(trainer_config, key, value)

        # Handle nested CurriculumConfig overrides (for Exp 4 grid search)
        curriculum_params = [
            "advance_patience",
            "regress_patience",
            "min_epochs_per_level",
        ]
        for param in curriculum_params:
            if param in kwargs and hasattr(trainer_config.curriculum_config, param):
                setattr(trainer_config.curriculum_config, param, kwargs[param])
                logger.info(f"  Override curriculum: {param}={kwargs[param]}")

        # Handle threshold_preset → CurriculumConfig.level_thresholds
        if "threshold_preset" in kwargs:
            preset_name = kwargs["threshold_preset"]
            search_params = config.get("search", {}).get("parameters", {})
            for preset in search_params.get("threshold_preset", {}).get("values", []):
                if isinstance(preset, dict) and preset.get("name") == preset_name:
                    if "level_thresholds" in preset:
                        trainer_config.curriculum_config.level_thresholds = preset[
                            "level_thresholds"
                        ]
                        logger.info(f"  Override thresholds: preset={preset_name}")
                    break

        # Handle reward_preset → RewardConfig.weights
        if "reward_preset" in kwargs:
            preset_name = kwargs["reward_preset"]
            search_params = config.get("search", {}).get("parameters", {})
            for preset in search_params.get("reward_preset", {}).get("values", []):
                if isinstance(preset, dict) and preset.get("name") == preset_name:
                    if "weights" in preset:
                        trainer_config.reward_config.weights = preset["weights"]
                        logger.info(f"  Override reward weights: preset={preset_name}")
                    break

        # Log configuration
        logger.info(f"Experiment: {exp_name}")
        logger.info(f"Epochs: {trainer_config.phase1_epochs}")
        logger.info(f"Episodes per epoch: {trainer_config.phase1_episodes_per_epoch}")
        logger.info(f"Use curriculum: {trainer_config.use_curriculum}")
        logger.info(f"Output dir: {trainer_config.output_dir}")

        if dry_run:
            logger.info("DRY RUN MODE - Validating setup only")
            return self._dry_run(trainer_config, config)

        # Create sample data
        logger.info("Creating sample training data...")
        train_data = self.create_sample_data(1000)
        val_data = self.create_sample_data(200)

        # Create agents with LLM integration
        logger.info("Creating agents...")
        agents = self.create_agents(config)

        # Initialize trainer with agents
        logger.info("Initializing trainer...")
        trainer = AdversarialTrainer(
            config=trainer_config,
            red_agent=agents["red_agent"],
            blue_agent=agents["blue_agent"],
        )

        # Run training
        logger.info("Starting training...")
        start_time = datetime.now()

        results = trainer.train_phase1_only(train_data, val_data)

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        # Save results
        results_summary = {
            "experiment": exp_name,
            "variant": variant,
            "seed": seed,
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_seconds": duration,
            "config": {
                "epochs": trainer_config.phase1_epochs,
                "episodes_per_epoch": trainer_config.phase1_episodes_per_epoch,
                "use_curriculum": trainer_config.use_curriculum,
                "seed": seed,
            },
            "results": results,
        }

        self._save_results(exp_name, variant, results_summary)

        logger.info(f"Experiment completed in {duration:.2f} seconds")
        return results_summary

    def _dry_run(
        self, trainer_config: TrainerConfig, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Perform a dry run to validate setup."""
        logger.info("Validating experiment setup...")

        # Create minimal sample data
        train_data = self.create_sample_data(100)
        val_data = self.create_sample_data(20)

        # Override config for minimal run
        trainer_config.phase1_epochs = 2
        trainer_config.phase1_episodes_per_epoch = 3
        trainer_config.use_wandb = False
        trainer_config.checkpoint_frequency = 1
        trainer_config.eval_frequency = 1

        # Create agents with LLM integration
        agents = self.create_agents(config)

        # Initialize trainer with agents
        logger.info("Initializing trainer with minimal config...")
        trainer = AdversarialTrainer(
            config=trainer_config,
            red_agent=agents["red_agent"],
            blue_agent=agents["blue_agent"],
        )

        # Run minimal training
        logger.info("Running minimal training (2 epochs, 3 episodes each)...")
        results = trainer.train_phase1_only(train_data, val_data)

        logger.info("Dry run completed successfully!")
        logger.info(f"Final Blue Accuracy: {results['blue_accuracy'][-1]:.3f}")
        logger.info(f"Final Red Win Rate: {results['red_win_rate'][-1]:.3f}")

        return {
            "status": "dry_run_success",
            "epochs_completed": len(results["epochs"]),
            "final_blue_accuracy": results["blue_accuracy"][-1],
            "final_red_win_rate": results["red_win_rate"][-1],
        }

    def run_multi_seed(
        self,
        exp_num: int,
        variant: Optional[str] = None,
        seeds: Optional[List[int]] = None,
        dry_run: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Run experiment with multiple seeds for statistical rigor.

        Args:
            exp_num: Experiment number
            variant: Variant name
            seeds: List of random seeds (defaults to SEED_LIST)
            dry_run: If True, only validate setup
            **kwargs: Additional arguments to override config

        Returns:
            Dict with individual run results and aggregated summary.
        """
        seeds = seeds or SEED_LIST
        logger.info(f"Multi-seed experiment: {len(seeds)} seeds = {seeds}")

        runs = []
        for i, seed in enumerate(seeds):
            logger.info(f"=== Run {i + 1}/{len(seeds)}, seed={seed} ===")
            result = self.run_experiment(
                exp_num, variant=variant, dry_run=dry_run, seed=seed, **kwargs
            )
            result["run_id"] = i
            runs.append(result)

        # Build multi-seed summary
        multi_seed_result = {
            "experiment": runs[0].get("experiment") if runs else f"exp{exp_num}",
            "variant": variant,
            "seeds": seeds,
            "n_runs": len(runs),
            "runs": runs,
        }

        # Save aggregated results
        exp_name = multi_seed_result["experiment"]
        self._save_results(exp_name, variant, multi_seed_result, multi_seed=True)

        return multi_seed_result

    def _save_results(
        self,
        exp_name: str,
        variant: Optional[str],
        results: Dict[str, Any],
        multi_seed: bool = False,
    ) -> Path:
        """Save experiment results to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        variant_suffix = f"_{variant}" if variant else ""
        seed_suffix = "_multiseed" if multi_seed else ""
        seed_val = results.get("seed")
        if seed_val is not None and not multi_seed:
            seed_suffix = f"_seed{seed_val}"
        filename = f"{exp_name}{variant_suffix}{seed_suffix}_{timestamp}.json"

        results_file = self.results_dir / filename

        with open(results_file, "w") as f:
            json.dump(results, f, indent=2, default=str)

        logger.info(f"Results saved to {results_file}")
        return results_file

    def run_curriculum_comparison(self, dry_run: bool = False) -> Dict[str, Any]:
        """Run experiment 2: curriculum vs no curriculum comparison."""
        results = {}

        # Run with curriculum
        logger.info("Running with curriculum learning...")
        results["with_curriculum"] = self.run_experiment(
            2, variant="with_curriculum", dry_run=dry_run
        )

        # Run without curriculum
        logger.info("Running without curriculum learning...")
        results["without_curriculum"] = self.run_experiment(
            2, variant="without_curriculum", dry_run=dry_run
        )

        return results

    def run_hyperparam_search(
        self, n_trials: int = 10, dry_run: bool = False
    ) -> Dict[str, Any]:
        """
        Run experiment 4: hyperparameter search.

        Args:
            n_trials: Number of trials for random search
            dry_run: If True, only validate setup
        """
        config = self.load_config(4)
        search_config = config.get("search", {})
        parameters = search_config.get("parameters", {})

        logger.info(f"Hyperparameter search with {n_trials} trials")
        logger.info(f"Search strategy: {search_config.get('strategy', 'grid')}")

        results = []

        if search_config.get("strategy") == "grid":
            # Grid search implementation
            param_combinations = self._generate_grid_combinations(parameters)
            logger.info(f"Total grid combinations: {len(param_combinations)}")

            for i, params in enumerate(param_combinations[:n_trials]):
                logger.info(f"Trial {i + 1}/{n_trials}: {params}")

                trial_result = self.run_experiment(
                    4, variant=f"trial_{i}", dry_run=dry_run, **params
                )
                trial_result["params"] = params
                results.append(trial_result)

        else:
            # Random search implementation
            for i in range(n_trials):
                params = self._sample_random_params(parameters)
                logger.info(f"Trial {i + 1}/{n_trials}: {params}")

                trial_result = self.run_experiment(
                    4, variant=f"trial_{i}", dry_run=dry_run, **params
                )
                trial_result["params"] = params
                results.append(trial_result)

        # Find best configuration
        if results and not dry_run:
            best_trial = max(
                results,
                key=lambda x: (
                    x.get("results", {}).get("blue_accuracy", [0])[-1]
                    if isinstance(x.get("results", {}).get("blue_accuracy"), list)
                    else 0
                ),
            )
            logger.info(f"Best configuration: {best_trial.get('params')}")

        return {"trials": results, "n_trials": len(results)}

    def _generate_grid_combinations(
        self, parameters: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Generate all combinations for grid search."""
        import itertools

        # Extract categorical values
        param_lists = {}
        for param_name, param_config in parameters.items():
            if param_config.get("type") == "categorical":
                values = param_config.get("values", [])
                # Handle named presets
                if values and isinstance(values[0], dict) and "name" in values[0]:
                    param_lists[param_name] = [v["name"] for v in values]
                else:
                    param_lists[param_name] = values

        # Generate combinations
        if not param_lists:
            return [{}]

        keys = list(param_lists.keys())
        values = list(param_lists.values())

        combinations = []
        for combo in itertools.product(*values):
            combinations.append(dict(zip(keys, combo)))

        return combinations

    def _sample_random_params(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Sample random parameters for random search."""
        import random

        params = {}

        for param_name, param_config in parameters.items():
            param_type = param_config.get("type")

            if param_type == "categorical":
                values = param_config.get("values", [])
                if values:
                    choice = random.choice(values)
                    if isinstance(choice, dict) and "name" in choice:
                        params[param_name] = choice["name"]
                    else:
                        params[param_name] = choice

            elif param_type == "uniform":
                low = param_config.get("low", 0)
                high = param_config.get("high", 1)
                params[param_name] = random.uniform(low, high)

            elif param_type == "int":
                low = param_config.get("low", 0)
                high = param_config.get("high", 10)
                params[param_name] = random.randint(low, high)

        return params


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run Phase 1 adversarial training experiments"
    )
    parser.add_argument(
        "--exp",
        type=int,
        choices=list(range(1, 12)),
        required=True,
        help="Experiment number (1-11)",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant name for experiments with multiple configurations",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Dry run mode (validate setup without full training)",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=10,
        help="Number of trials for hyperparameter search (exp 4)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of epochs",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Override episodes per epoch",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated seeds for multi-seed runs (e.g., '42,123,456'). "
        "Use 'default' for standard 5-seed list [42,123,456,789,1024].",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Single seed for reproducible run",
    )

    args = parser.parse_args()

    # Configure logging
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level="INFO",
    )

    # Initialize runner
    runner = ExperimentRunner()

    # Build kwargs for overrides
    kwargs = {}
    if args.epochs:
        kwargs["phase1_epochs"] = args.epochs
    if args.episodes:
        kwargs["phase1_episodes_per_epoch"] = args.episodes

    # Parse seeds
    seeds = None
    if args.seeds:
        if args.seeds.lower() == "default":
            seeds = SEED_LIST
        else:
            seeds = [int(s.strip()) for s in args.seeds.split(",")]

    # Run experiment
    if seeds:
        # Multi-seed execution
        results = runner.run_multi_seed(
            args.exp,
            variant=args.variant,
            seeds=seeds,
            dry_run=args.dry_run,
            **kwargs,
        )
    elif args.exp == 2 and args.variant is None:
        # Run both variants for curriculum comparison
        results = runner.run_curriculum_comparison(dry_run=args.dry_run)
    elif args.exp == 4:
        # Run hyperparameter search
        results = runner.run_hyperparam_search(
            n_trials=args.n_trials, dry_run=args.dry_run
        )
    else:
        # Run single experiment
        results = runner.run_experiment(
            args.exp,
            variant=args.variant,
            dry_run=args.dry_run,
            seed=args.seed,
            **kwargs,
        )

    logger.info("Experiment run completed!")
    return results


if __name__ == "__main__":
    main()
