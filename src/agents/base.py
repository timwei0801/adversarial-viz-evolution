"""Base Agent class for all agents in the system."""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger


@dataclass
class AgentConfig:
    """Configuration for an agent."""

    name: str
    llm_model: str = "gpt-4-turbo"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 4096
    device: str = "cuda"
    checkpoint_dir: Path = Path("outputs/models")

    # Training parameters
    learning_rate: float = 1e-4
    batch_size: int = 8

    # Logging
    log_level: str = "INFO"
    wandb_project: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "name": self.name,
            "llm_model": self.llm_model,
            "llm_temperature": self.llm_temperature,
            "llm_max_tokens": self.llm_max_tokens,
            "device": self.device,
            "checkpoint_dir": str(self.checkpoint_dir),
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentConfig":
        """Create config from dictionary."""
        if "checkpoint_dir" in data:
            data["checkpoint_dir"] = Path(data["checkpoint_dir"])
        return cls(**data)


@dataclass
class AgentState:
    """State of an agent during training."""

    epoch: int = 0
    step: int = 0
    total_reward: float = 0.0
    win_count: int = 0
    loss_count: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        """Calculate win rate."""
        total = self.win_count + self.loss_count
        return self.win_count / total if total > 0 else 0.0

    def record(self, result: Dict[str, Any]) -> None:
        """Record a training result."""
        self.history.append(result)
        self.step += 1

        if result.get("won", False):
            self.win_count += 1
        else:
            self.loss_count += 1

        self.total_reward += result.get("reward", 0.0)


class BaseAgent(ABC):
    """
    Abstract base class for all agents.

    All agents (Red, Blue, Generator) inherit from this class.
    """

    def __init__(self, config: AgentConfig):
        """
        Initialize the agent.

        Args:
            config: Agent configuration
        """
        self.config = config
        self.state = AgentState()
        self._setup_logging()

        logger.info(f"Initialized {self.config.name} agent")

    def _setup_logging(self) -> None:
        """Setup logging for the agent."""
        logger.add(
            f"logs/{self.config.name}.log",
            rotation="10 MB",
            level=self.config.log_level,
        )

    @abstractmethod
    def forward(self, *args, **kwargs) -> Any:
        """
        Main forward pass of the agent.

        This method should be implemented by subclasses.
        """
        pass

    @abstractmethod
    def update(self, reward: float, feedback: Any) -> None:
        """
        Update the agent based on reward and feedback.

        Args:
            reward: Reward signal
            feedback: Additional feedback information
        """
        pass

    def save_checkpoint(self, path: Optional[Path] = None) -> Path:
        """
        Save agent checkpoint.

        Args:
            path: Path to save checkpoint (optional)

        Returns:
            Path where checkpoint was saved
        """
        if path is None:
            path = (
                self.config.checkpoint_dir
                / f"{self.config.name}_epoch{self.state.epoch}.pt"
            )

        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "config": self.config.to_dict(),
            "state": {
                "epoch": self.state.epoch,
                "step": self.state.step,
                "total_reward": self.state.total_reward,
                "win_count": self.state.win_count,
                "loss_count": self.state.loss_count,
            },
            "model_state": self._get_model_state(),
        }

        # Save using torch if available, otherwise use json
        try:
            import torch

            torch.save(checkpoint, path)
        except ImportError:
            with open(path.with_suffix(".json"), "w") as f:
                json.dump(checkpoint, f, indent=2, default=str)

        logger.info(f"Saved checkpoint to {path}")
        return path

    def load_checkpoint(self, path: Path) -> None:
        """
        Load agent checkpoint.

        Args:
            path: Path to checkpoint file
        """
        try:
            import torch

            checkpoint = torch.load(  # nosec B614 - only loading trusted checkpoints
                path, map_location=self.config.device, weights_only=True
            )
        except ImportError:
            json_path = path.with_suffix(".json")
            load_path = json_path if json_path.exists() else path
            with open(load_path) as f:
                checkpoint = json.load(f)

        self.config = type(self.config).from_dict(checkpoint["config"])
        self.state.epoch = checkpoint["state"]["epoch"]
        self.state.step = checkpoint["state"]["step"]
        self.state.total_reward = checkpoint["state"]["total_reward"]
        self.state.win_count = checkpoint["state"]["win_count"]
        self.state.loss_count = checkpoint["state"]["loss_count"]

        self._load_model_state(checkpoint["model_state"])

        logger.info(f"Loaded checkpoint from {path}")

    def _get_model_state(self) -> Dict[str, Any]:
        """Get model state for checkpointing. Override in subclasses."""
        return {}

    def _load_model_state(self, state: Dict[str, Any]) -> None:
        """Load model state from checkpoint. Override in subclasses."""
        _ = state  # Subclasses should override this method

    def reset(self) -> None:
        """Reset agent state."""
        self.state = AgentState()
        logger.info(f"Reset {self.config.name} agent state")

    def get_metrics(self) -> Dict[str, Any]:
        """Get current agent metrics."""
        return {
            "epoch": self.state.epoch,
            "step": self.state.step,
            "total_reward": self.state.total_reward,
            "win_rate": self.state.win_rate,
            "win_count": self.state.win_count,
            "loss_count": self.state.loss_count,
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.config.name}, win_rate={self.state.win_rate:.2%})"
