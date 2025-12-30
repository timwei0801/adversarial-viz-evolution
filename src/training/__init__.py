"""
Training Module

Contains training frameworks for adversarial self-evolution.
"""

from .trainer import AdversarialTrainer, TrainerConfig
from .curriculum import CurriculumScheduler, CurriculumConfig
from .reward import RewardCalculator, RewardConfig

__all__ = [
    "AdversarialTrainer",
    "TrainerConfig",
    "CurriculumScheduler",
    "CurriculumConfig",
    "RewardCalculator",
    "RewardConfig",
]
