"""
Training Module

Contains training frameworks for adversarial self-evolution.
"""

from .curriculum import CurriculumConfig, CurriculumScheduler
from .reward import RewardCalculator, RewardConfig
from .trainer import AdversarialTrainer, TrainerConfig

__all__ = [
    "AdversarialTrainer",
    "TrainerConfig",
    "CurriculumScheduler",
    "CurriculumConfig",
    "RewardCalculator",
    "RewardConfig",
]
