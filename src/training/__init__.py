"""
Training Module

Contains training frameworks for adversarial self-evolution.
"""

from .curriculum import (
    AdaptiveCurriculumScheduler,
    CurriculumConfig,
    CurriculumScheduler,
)
from .episode_collector import (
    CollectedEpisode,
    EpisodeCollector,
    EpisodeCollectorConfig,
)
from .lora_finetuner import LoRAConfig, LoRAFineTuner
from .reward import RewardCalculator, RewardConfig
from .trainer import (
    SEED_LIST,
    AdversarialTrainer,
    EpisodeResult,
    TrainerConfig,
    TrainingLogManager,
    TrainingState,
    WandbLogger,
    set_global_seed,
)

__all__ = [
    # Trainer
    "AdversarialTrainer",
    "TrainerConfig",
    "TrainingState",
    "EpisodeResult",
    # Seed control
    "set_global_seed",
    "SEED_LIST",
    # Logging
    "WandbLogger",
    "TrainingLogManager",
    # Curriculum
    "CurriculumScheduler",
    "AdaptiveCurriculumScheduler",
    "CurriculumConfig",
    # Reward
    "RewardCalculator",
    "RewardConfig",
    # Episode Collection (Issue #46)
    "EpisodeCollector",
    "EpisodeCollectorConfig",
    "CollectedEpisode",
    # LoRA Fine-tuning (Issue #46)
    "LoRAFineTuner",
    "LoRAConfig",
]
