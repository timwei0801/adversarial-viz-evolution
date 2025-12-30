"""
Adversarial Trainer Implementation

Implements the two-phase training framework:
- Phase 1: Red vs Blue adversarial training
- Phase 2: Generator self-evolution with evolved Critic
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Callable
from pathlib import Path
import json
from datetime import datetime

import pandas as pd
from loguru import logger

from ..agents.red_agent import RedAgent, RedAgentConfig
from ..agents.blue_agent import BlueAgent, BlueAgentConfig
from ..agents.generator import GeneratorAgent, GeneratorConfig
from .curriculum import CurriculumScheduler, CurriculumConfig
from .reward import RewardCalculator, RewardConfig


@dataclass
class TrainerConfig:
    """Configuration for adversarial training."""
    # Phase 1 settings
    phase1_epochs: int = 100
    phase1_episodes_per_epoch: int = 50

    # Phase 2 settings
    phase2_epochs: int = 50
    phase2_episodes_per_epoch: int = 100

    # General settings
    batch_size: int = 32
    checkpoint_frequency: int = 10
    eval_frequency: int = 5

    # Paths
    output_dir: Path = Path("outputs")
    checkpoint_dir: Path = Path("checkpoints")

    # Logging
    use_wandb: bool = True
    wandb_project: str = "adversarial-viz-evolution"

    # Curriculum
    use_curriculum: bool = True
    curriculum_config: CurriculumConfig = field(default_factory=CurriculumConfig)

    # Reward
    reward_config: RewardConfig = field(default_factory=RewardConfig)

    # Early stopping
    patience: int = 10
    min_delta: float = 0.001


@dataclass
class TrainingState:
    """State of training process."""
    current_phase: int = 1
    current_epoch: int = 0
    current_step: int = 0
    best_metric: float = 0.0
    best_epoch: int = 0
    patience_counter: int = 0

    # History
    phase1_history: List[Dict[str, Any]] = field(default_factory=list)
    phase2_history: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "current_phase": self.current_phase,
            "current_epoch": self.current_epoch,
            "current_step": self.current_step,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "patience_counter": self.patience_counter,
        }


class AdversarialTrainer:
    """
    Adversarial Trainer for Visualization Evolution.

    Implements:
    - Phase 1: Red Agent vs Blue Agent adversarial training
    - Phase 2: Generator evolution using evolved Blue Agent as Critic
    """

    def __init__(
        self,
        config: Optional[TrainerConfig] = None,
        red_agent: Optional[RedAgent] = None,
        blue_agent: Optional[BlueAgent] = None,
        generator: Optional[GeneratorAgent] = None,
    ):
        """
        Initialize the trainer.

        Args:
            config: Training configuration
            red_agent: Pre-initialized Red Agent (or creates new one)
            blue_agent: Pre-initialized Blue Agent (or creates new one)
            generator: Pre-initialized Generator (or creates new one)
        """
        self.config = config or TrainerConfig()

        # Initialize agents
        self.red_agent = red_agent or RedAgent()
        self.blue_agent = blue_agent or BlueAgent()
        self.generator = generator or GeneratorAgent()

        # Initialize components
        self.curriculum = CurriculumScheduler(self.config.curriculum_config)
        self.reward_calculator = RewardCalculator(self.config.reward_config)

        # Training state
        self.state = TrainingState()

        # Callbacks
        self.callbacks: List[Callable] = []

        # Setup directories
        self._setup_directories()

        logger.info("Adversarial Trainer initialized")

    def _setup_directories(self) -> None:
        """Create necessary directories."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def add_callback(self, callback: Callable) -> None:
        """Add a training callback."""
        self.callbacks.append(callback)

    def train(
        self,
        dataset: pd.DataFrame,
        validation_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Run the complete training pipeline.

        Args:
            dataset: Training dataset
            validation_data: Optional validation dataset

        Returns:
            Training results and metrics
        """
        logger.info("Starting adversarial training pipeline")

        results = {}

        # Phase 1: Red vs Blue
        logger.info("=" * 50)
        logger.info("PHASE 1: Red vs Blue Adversarial Training")
        logger.info("=" * 50)

        phase1_results = self._train_phase1(dataset, validation_data)
        results["phase1"] = phase1_results

        # Transition: Use evolved Blue Agent as Critic
        logger.info("Transitioning to Phase 2: Setting evolved Blue Agent as Critic")
        self.generator.set_critic(self.blue_agent)

        # Phase 2: Generator Evolution
        logger.info("=" * 50)
        logger.info("PHASE 2: Generator Self-Evolution")
        logger.info("=" * 50)

        self.state.current_phase = 2
        self.state.current_epoch = 0

        phase2_results = self._train_phase2(dataset, validation_data)
        results["phase2"] = phase2_results

        # Final evaluation
        logger.info("Running final evaluation")
        final_metrics = self._final_evaluation(validation_data or dataset)
        results["final_metrics"] = final_metrics

        # Save final models
        self._save_final_models()

        logger.info("Training completed!")
        return results

    def _train_phase1(
        self,
        dataset: pd.DataFrame,
        validation_data: Optional[pd.DataFrame]
    ) -> Dict[str, Any]:
        """
        Phase 1: Train Red and Blue Agents adversarially.

        Red Agent learns to generate more sophisticated misleading charts.
        Blue Agent learns to detect increasingly subtle manipulations.
        """
        results = {
            "epochs": [],
            "red_win_rate": [],
            "blue_accuracy": [],
            "curriculum_level": [],
        }

        for epoch in range(self.config.phase1_epochs):
            self.state.current_epoch = epoch

            # Get current curriculum level
            if self.config.use_curriculum:
                curr_level = self.curriculum.get_current_level(epoch)
            else:
                curr_level = None

            epoch_results = self._run_phase1_epoch(dataset, curr_level)

            # Record metrics
            results["epochs"].append(epoch)
            results["red_win_rate"].append(epoch_results["red_win_rate"])
            results["blue_accuracy"].append(epoch_results["blue_accuracy"])
            results["curriculum_level"].append(curr_level)

            self.state.phase1_history.append(epoch_results)

            # Logging
            logger.info(
                f"Phase 1 Epoch {epoch}: "
                f"Red Win Rate={epoch_results['red_win_rate']:.3f}, "
                f"Blue Accuracy={epoch_results['blue_accuracy']:.3f}"
            )

            # Callbacks
            for callback in self.callbacks:
                callback("phase1_epoch", epoch, epoch_results)

            # Evaluation
            if epoch % self.config.eval_frequency == 0 and validation_data is not None:
                val_metrics = self._evaluate_phase1(validation_data)
                logger.info(f"Validation: Blue Accuracy={val_metrics['blue_accuracy']:.3f}")

            # Checkpoint
            if epoch % self.config.checkpoint_frequency == 0:
                self._save_checkpoint(f"phase1_epoch_{epoch}")

            # Early stopping check
            if self._check_early_stopping(epoch_results["blue_accuracy"]):
                logger.info(f"Early stopping at epoch {epoch}")
                break

        return results

    def _run_phase1_epoch(
        self,
        dataset: pd.DataFrame,
        curriculum_level: Optional[int]
    ) -> Dict[str, Any]:
        """Run one epoch of Phase 1 training."""
        red_wins = 0
        blue_correct = 0
        total_episodes = 0

        # Sample data for episodes
        for episode in range(self.config.phase1_episodes_per_epoch):
            self.state.current_step += 1

            # Sample a data subset
            sample_data = dataset.sample(min(100, len(dataset)))

            # Get misleader types for current curriculum level
            if curriculum_level is not None:
                allowed_types = self.curriculum.get_allowed_misleaders(curriculum_level)
            else:
                allowed_types = None

            # Red Agent generates misleading chart
            try:
                misleading_chart = self.red_agent.generate_misleading_chart(
                    data=sample_data,
                    original_chart=self._create_baseline_chart(sample_data),
                    target_severity=self.curriculum.get_target_severity(curriculum_level),
                    allowed_types=allowed_types
                )
            except Exception as e:
                logger.warning(f"Red Agent generation failed: {e}")
                continue

            # Blue Agent tries to detect
            try:
                detection = self.blue_agent.detect(
                    chart_image=misleading_chart.rendered_image,
                    chart_config=misleading_chart.config,
                    data=sample_data
                )
            except Exception as e:
                logger.warning(f"Blue Agent detection failed: {e}")
                continue

            # Determine outcome
            actual_misleading = misleading_chart.severity > 0.1
            detected = detection.is_misleading

            if actual_misleading and not detected:
                red_wins += 1
                red_reward = 1.0
                blue_reward = 0.0
            elif actual_misleading and detected:
                red_wins += 0
                red_reward = 0.0
                blue_reward = 1.0
                blue_correct += 1
            elif not actual_misleading and not detected:
                blue_correct += 1
                red_reward = 0.0
                blue_reward = 1.0
            else:  # False positive
                red_reward = 0.5
                blue_reward = 0.0

            # Update agents
            self.red_agent.update(red_reward, {"detection": detection})
            self.blue_agent.update(blue_reward, {"misleading_chart": misleading_chart})

            total_episodes += 1

        # Calculate metrics
        red_win_rate = red_wins / total_episodes if total_episodes > 0 else 0
        blue_accuracy = blue_correct / total_episodes if total_episodes > 0 else 0

        return {
            "red_win_rate": red_win_rate,
            "blue_accuracy": blue_accuracy,
            "total_episodes": total_episodes,
            "curriculum_level": curriculum_level,
        }

    def _train_phase2(
        self,
        dataset: pd.DataFrame,
        validation_data: Optional[pd.DataFrame]
    ) -> Dict[str, Any]:
        """
        Phase 2: Train Generator with evolved Blue Agent as Critic.

        Generator learns to create high-quality, non-misleading visualizations
        through iterative refinement based on Critic feedback.
        """
        results = {
            "epochs": [],
            "generation_quality": [],
            "critic_approval_rate": [],
            "avg_iterations": [],
        }

        for epoch in range(self.config.phase2_epochs):
            self.state.current_epoch = epoch

            epoch_results = self._run_phase2_epoch(dataset)

            # Record metrics
            results["epochs"].append(epoch)
            results["generation_quality"].append(epoch_results["avg_quality"])
            results["critic_approval_rate"].append(epoch_results["approval_rate"])
            results["avg_iterations"].append(epoch_results["avg_iterations"])

            self.state.phase2_history.append(epoch_results)

            # Logging
            logger.info(
                f"Phase 2 Epoch {epoch}: "
                f"Quality={epoch_results['avg_quality']:.3f}, "
                f"Approval Rate={epoch_results['approval_rate']:.3f}, "
                f"Avg Iterations={epoch_results['avg_iterations']:.2f}"
            )

            # Callbacks
            for callback in self.callbacks:
                callback("phase2_epoch", epoch, epoch_results)

            # Evaluation
            if epoch % self.config.eval_frequency == 0 and validation_data is not None:
                val_metrics = self._evaluate_phase2(validation_data)
                logger.info(f"Validation: Quality={val_metrics['avg_quality']:.3f}")

            # Checkpoint
            if epoch % self.config.checkpoint_frequency == 0:
                self._save_checkpoint(f"phase2_epoch_{epoch}")

        return results

    def _run_phase2_epoch(self, dataset: pd.DataFrame) -> Dict[str, Any]:
        """Run one epoch of Phase 2 training."""
        total_quality = 0.0
        approved_count = 0
        total_iterations = 0
        total_episodes = 0

        # Sample requirements for generation
        requirements = self._generate_requirements()

        for requirement in requirements[:self.config.phase2_episodes_per_epoch]:
            self.state.current_step += 1

            # Sample data
            sample_data = dataset.sample(min(100, len(dataset)))

            # Generate visualization
            try:
                result = self.generator.generate(
                    data=sample_data,
                    requirement=requirement,
                )
            except Exception as e:
                logger.warning(f"Generator failed: {e}")
                continue

            # Calculate multi-dimensional reward
            reward = self.reward_calculator.calculate(
                chart_config=result.config,
                data=sample_data,
                critique=result.final_critique
            )

            # Update generator
            self.generator.update(reward["total"], reward)

            # Track metrics
            total_quality += reward["total"]
            if result.final_critique and result.final_critique.is_good:
                approved_count += 1
            total_iterations += result.iterations
            total_episodes += 1

        # Calculate averages
        avg_quality = total_quality / total_episodes if total_episodes > 0 else 0
        approval_rate = approved_count / total_episodes if total_episodes > 0 else 0
        avg_iterations = total_iterations / total_episodes if total_episodes > 0 else 0

        return {
            "avg_quality": avg_quality,
            "approval_rate": approval_rate,
            "avg_iterations": avg_iterations,
            "total_episodes": total_episodes,
        }

    def _create_baseline_chart(self, data: pd.DataFrame) -> Any:
        """Create a baseline (correct) chart for the data."""
        from ..data.chart_config import ChartConfig

        # Simple bar chart as baseline
        numeric_cols = data.select_dtypes(include=['number']).columns
        cat_cols = data.select_dtypes(include=['object', 'category']).columns

        config = ChartConfig(
            chart_type="bar",
            x_field=cat_cols[0] if len(cat_cols) > 0 else None,
            y_field=numeric_cols[0] if len(numeric_cols) > 0 else None,
        )

        return config

    def _generate_requirements(self) -> List[str]:
        """Generate diverse visualization requirements for training."""
        # Template-based requirement generation
        templates = [
            "Show the distribution of {field}",
            "Compare {field1} across different {field2}",
            "Display the trend of {field} over time",
            "Visualize the correlation between {field1} and {field2}",
            "Show the composition of {field}",
            "Create a {chart_type} chart for {field}",
        ]

        # In practice, this would be more sophisticated
        return [t.format(
            field="value",
            field1="value1",
            field2="category",
            chart_type="bar"
        ) for t in templates] * 20

    def _evaluate_phase1(self, validation_data: pd.DataFrame) -> Dict[str, float]:
        """Evaluate Phase 1 on validation data."""
        # Simplified evaluation
        correct = 0
        total = 0

        for _ in range(20):  # Sample 20 evaluation episodes
            sample = validation_data.sample(min(50, len(validation_data)))

            # Generate misleading chart
            misleading = self.red_agent.generate_misleading_chart(
                sample,
                self._create_baseline_chart(sample),
                target_severity=0.5
            )

            # Detect
            detection = self.blue_agent.detect(
                misleading.rendered_image,
                misleading.config,
                sample
            )

            if (misleading.severity > 0.1) == detection.is_misleading:
                correct += 1
            total += 1

        return {"blue_accuracy": correct / total if total > 0 else 0}

    def _evaluate_phase2(self, validation_data: pd.DataFrame) -> Dict[str, float]:
        """Evaluate Phase 2 on validation data."""
        total_quality = 0.0
        count = 0

        requirements = ["Show distribution of values", "Compare categories"]

        for req in requirements:
            sample = validation_data.sample(min(50, len(validation_data)))

            result = self.generator.generate(sample, req)

            reward = self.reward_calculator.calculate(
                result.config,
                sample,
                result.final_critique
            )

            total_quality += reward["total"]
            count += 1

        return {"avg_quality": total_quality / count if count > 0 else 0}

    def _final_evaluation(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Run final comprehensive evaluation."""
        return {
            "phase1_final": self._evaluate_phase1(data),
            "phase2_final": self._evaluate_phase2(data),
            "timestamp": datetime.now().isoformat(),
        }

    def _check_early_stopping(self, current_metric: float) -> bool:
        """Check if early stopping criteria is met."""
        if current_metric > self.state.best_metric + self.config.min_delta:
            self.state.best_metric = current_metric
            self.state.best_epoch = self.state.current_epoch
            self.state.patience_counter = 0
            return False
        else:
            self.state.patience_counter += 1
            return self.state.patience_counter >= self.config.patience

    def _save_checkpoint(self, name: str) -> None:
        """Save training checkpoint."""
        checkpoint_path = self.config.checkpoint_dir / name

        # Save agent checkpoints
        self.red_agent.save_checkpoint(checkpoint_path / "red_agent")
        self.blue_agent.save_checkpoint(checkpoint_path / "blue_agent")
        self.generator.save_checkpoint(checkpoint_path / "generator")

        # Save training state
        state_path = checkpoint_path / "training_state.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        with open(state_path, 'w') as f:
            json.dump(self.state.to_dict(), f, indent=2)

        logger.info(f"Checkpoint saved: {name}")

    def _save_final_models(self) -> None:
        """Save final trained models."""
        final_path = self.config.output_dir / "final_models"

        self.red_agent.save_checkpoint(final_path / "red_agent")
        self.blue_agent.save_checkpoint(final_path / "blue_agent")
        self.generator.save_checkpoint(final_path / "generator")

        logger.info(f"Final models saved to {final_path}")

    def load_checkpoint(self, checkpoint_name: str) -> None:
        """Load a training checkpoint."""
        checkpoint_path = self.config.checkpoint_dir / checkpoint_name

        # Load agents
        self.red_agent.load_checkpoint(checkpoint_path / "red_agent")
        self.blue_agent.load_checkpoint(checkpoint_path / "blue_agent")
        self.generator.load_checkpoint(checkpoint_path / "generator")

        # Load training state
        state_path = checkpoint_path / "training_state.json"
        if state_path.exists():
            with open(state_path, 'r') as f:
                state_dict = json.load(f)
            self.state.current_phase = state_dict["current_phase"]
            self.state.current_epoch = state_dict["current_epoch"]
            self.state.current_step = state_dict["current_step"]
            self.state.best_metric = state_dict["best_metric"]

        logger.info(f"Checkpoint loaded: {checkpoint_name}")
