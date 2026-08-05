"""
Phase 2 Pipeline

Connects GeneratorAgent + BlueAgent (Critic) + RewardCalculator
for end-to-end inference on a single dataset record.

Shared by both α (no-training inference) and γ (LoRA training) tracks.
"""

import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pandas as pd
from loguru import logger

from src.agents.generator.agent import GeneratorAgent, GeneratorConfig
from src.training.reward import RewardCalculator

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Phase2Config:
    """Phase 2 shared config; read by both α and γ tracks."""

    blue_checkpoint_path: str = ""  # Phase 1 Blue LoRA adapter path
    blue_adapter_name: str = "blue-v5"  # vLLM adapter name
    test_dataset_path: Path = field(
        default_factory=lambda: Path("src/data/phase2_test_datasets.jsonl")
    )
    max_refinement_iterations: int = 3  # Generator refinement loop cap
    output_dir: Path = field(default_factory=lambda: Path("outputs/phase2"))
    smoke_test: bool = False  # True: mock all LLM/LoRA calls


@dataclass
class Phase2Result:
    """Inference result for a single dataset record."""

    dataset_id: str
    domain: str
    used_critic: bool
    chart_config: Dict[str, Any]  # ChartConfig.to_dict()
    rationale: str
    refinement_iterations: int
    rewards: Dict[str, float]  # 6 dim + total
    critique: Optional[Dict[str, Any]]  # CritiqueResult.to_dict() or None
    elapsed_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "domain": self.domain,
            "used_critic": self.used_critic,
            "chart_config": self.chart_config,
            "rationale": self.rationale,
            "refinement_iterations": self.refinement_iterations,
            "rewards": self.rewards,
            "critique": self.critique,
            "elapsed_sec": self.elapsed_sec,
        }


# ---------------------------------------------------------------------------
# Mock helpers (used in smoke_test mode and unit tests)
# ---------------------------------------------------------------------------


def _make_mock_critique(is_good: bool = True) -> MagicMock:
    """Build a fake CritiqueResult for smoke / unit test usage."""
    critique = MagicMock()
    critique.is_good = is_good
    critique.has_issues = not is_good
    critique.issues = []
    critique.score = 0.9 if is_good else 0.3
    critique.severity_score = 0.1 if is_good else 0.7
    critique.feedback = "Good chart" if is_good else "Issues detected"
    critique.to_dict.return_value = {
        "is_good": is_good,
        "score": critique.score,
        "severity_score": critique.severity_score,
        "feedback": critique.feedback,
    }
    return critique


def _make_mock_generator_result(chart_type: str = "bar") -> MagicMock:
    """Build a fake GenerationResult for smoke / unit test usage."""
    from src.data.chart_config import ChartConfig

    chart_config = ChartConfig(chart_type=chart_type)
    result = MagicMock()
    result.config = chart_config
    result.rationale = f"{chart_type.capitalize()} chart suits categorical comparison."
    result.iterations = 0
    result.final_critique = None
    return result


class MockBlueAgent:
    """
    Lightweight mock critic for smoke-test / unit-test.

    Alternates is_good to produce varied reward signals.
    """

    def __init__(self) -> None:
        self._call_count = 0

    def evaluate(
        self,
        chart_image: Any,
        chart_config: Any = None,
        data: Any = None,
        use_fusion: bool = True,
    ) -> MagicMock:
        is_good = self._call_count % 2 == 0
        self._call_count += 1
        return _make_mock_critique(is_good=is_good)


class MockGeneratorAgent:
    """Lightweight mock generator for smoke-test / unit-test."""

    def __init__(self) -> None:
        self._call_count = 0
        self.critic: Any = None

    def set_critic(self, critic: Any) -> None:
        self.critic = critic

    def generate(
        self,
        data: pd.DataFrame,
        requirement: str,
        context: Optional[Dict] = None,
        max_iterations: Optional[int] = None,
    ) -> MagicMock:
        chart_type = "bar" if self._call_count % 2 == 0 else "line"
        self._call_count += 1
        return _make_mock_generator_result(chart_type=chart_type)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _parse_dataset_record(record: Dict[str, Any]) -> tuple[pd.DataFrame, str, str, str]:
    """
    Parse a dataset record from phase2_test_datasets.jsonl.

    Returns (data_df, requirement, dataset_id, domain).
    """
    dataset_id: str = record.get("id", "unknown")
    domain: str = record.get("domain", "unknown")
    requirement: str = record.get("requirement", "Visualize this data")
    data_csv: str = record.get("data", "x,y\n1,2")

    data_df = pd.read_csv(io.StringIO(data_csv))
    return data_df, requirement, dataset_id, domain


class Phase2Pipeline:
    """
    Generator + Critic + RewardCalculator end-to-end pipeline.

    α and γ both use this class; the difference is call parameters.
    """

    def __init__(
        self,
        generator: Any,  # GeneratorAgent or MockGeneratorAgent
        reward_calc: RewardCalculator,
        config: Phase2Config,
        critic: Optional[Any] = None,  # BlueAgent or None
    ) -> None:
        self.generator = generator
        self.reward_calc = reward_calc
        self.config = config
        self.critic = critic

    def run(
        self,
        dataset_record: Dict[str, Any],
        use_critic: bool = True,
    ) -> Phase2Result:
        """
        Run a single inference pass.

        Steps:
        1. Parse dataset_record → DataFrame + requirement
        2. Set critic on generator (or clear it)
        3. generator.generate(data, requirement)
        4. critic.evaluate(...) if use_critic, else None
        5. reward_calc.calculate(...)
        6. assert all per-dim rewards in [0, 1]
        7. Return Phase2Result
        """
        t0 = time.perf_counter()

        data_df, requirement, dataset_id, domain = _parse_dataset_record(dataset_record)

        # --- Critic wiring ---
        effective_critic = (
            self.critic if (use_critic and self.critic is not None) else None
        )
        self.generator.set_critic(effective_critic)

        # --- Generate ---
        gen_result = self.generator.generate(
            data_df,
            requirement,
            max_iterations=(
                self.config.max_refinement_iterations if use_critic else None
            ),
        )

        # --- Critique ---
        critique_obj = None
        if use_critic and effective_critic is not None:
            try:
                from PIL import Image

                # Render a blank image (GeneratorAgent._render_chart does the same)
                chart_image = Image.new(
                    "RGB",
                    (
                        getattr(gen_result.config, "width", 800),
                        getattr(gen_result.config, "height", 500),
                    ),
                    color="white",
                )
            except Exception:
                chart_image = None  # type: ignore[assignment]

            critique_obj = effective_critic.evaluate(
                chart_image=chart_image,
                chart_config=gen_result.config,
                data=data_df,
            )

        # --- Reward ---
        rewards = self.reward_calc.calculate(
            chart_config=gen_result.config,
            data=data_df,
            critique=critique_obj,
        )

        # --- Assertion guard (catch reward.py regressions early) ---
        for dim, val in rewards.items():
            if dim == "total":
                continue
            assert 0.0 <= val <= 1.0, f"Reward dimension out of [0,1]: {dim}={val}"

        elapsed = time.perf_counter() - t0

        return Phase2Result(
            dataset_id=dataset_id,
            domain=domain,
            used_critic=use_critic and effective_critic is not None,
            chart_config=gen_result.config.to_dict(),
            rationale=gen_result.rationale,
            refinement_iterations=gen_result.iterations,
            rewards=rewards,
            critique=critique_obj.to_dict() if critique_obj is not None else None,
            elapsed_sec=elapsed,
        )

    @classmethod
    def from_config(cls, config: Phase2Config) -> "Phase2Pipeline":
        """
        Factory: build a Phase2Pipeline from config.

        In smoke_test mode, uses MockGeneratorAgent + MockBlueAgent.
        In normal mode, loads real GeneratorAgent and Blue checkpoint.
        """
        reward_calc = RewardCalculator()

        if config.smoke_test:
            logger.info("smoke_test=True: using MockGeneratorAgent + MockBlueAgent")
            generator = MockGeneratorAgent()
            critic = MockBlueAgent()
            return cls(
                generator=generator,
                reward_calc=reward_calc,
                config=config,
                critic=critic,
            )

        # --- Real path: load GeneratorAgent ---
        gen_config = GeneratorConfig(
            max_iterations=config.max_refinement_iterations,
            use_critic_feedback=True,
        )
        generator = GeneratorAgent(config=gen_config)

        # --- Real path: load Blue checkpoint via vLLM ---
        critic = _load_blue_agent(config)

        return cls(
            generator=generator, reward_calc=reward_calc, config=config, critic=critic
        )


def _load_blue_agent(config: Phase2Config) -> Optional[Any]:
    """
    Load Phase 1 LoRA Blue checkpoint via vLLM register_adapter.

    Returns None if checkpoint path is empty (allows no-critic usage).
    """
    if not config.blue_checkpoint_path:
        logger.warning("blue_checkpoint_path is empty; running without Blue critic.")
        return None

    try:
        from src.agents.blue_agent.agent import BlueAgent, BlueAgentConfig
        from src.llm.vllm_client import VLLMClientSync

        vllm_client = VLLMClientSync(
            base_url="http://localhost:8001",
            model="Qwen/Qwen2.5-VL-7B-Instruct",
        )
        blue_config = BlueAgentConfig()
        blue = BlueAgent(config=blue_config, llm_client=vllm_client)
        blue.set_llm_client(vllm_client)

        vllm_client.register_adapter(
            name=config.blue_adapter_name,
            adapter_path=config.blue_checkpoint_path,
        )
        vllm_client.model = config.blue_adapter_name

        logger.info(
            f"Blue Agent loaded: adapter={config.blue_adapter_name}, "
            f"path={config.blue_checkpoint_path}"
        )
        return blue

    except Exception as exc:
        logger.error(f"Failed to load Blue Agent: {exc}")
        raise
