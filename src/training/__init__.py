"""
Training Module

Contains training frameworks for adversarial self-evolution.
"""

from .curriculum import (
    AdaptiveCurriculumScheduler,
    CurriculumConfig,
    CurriculumScheduler,
)
from .reward import RewardCalculator, RewardConfig
from .trainer import (
    AdversarialTrainer,
    EpisodeResult,
    TrainerConfig,
    TrainingLogManager,
    TrainingState,
    WandbLogger,
)

__all__ = [
    # Trainer
    "AdversarialTrainer",
    "TrainerConfig",
    "TrainingState",
    "EpisodeResult",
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
]
