"""
Phase 2 Episode Collector

Collects Phase 2 episodes for both α and γ tracks.

α mode: collects (with_critic, without_critic) pairs for analysis.
γ mode: collects best-of-N episodes in ChatML format for LoRA SFT.

Implements EpisodeCollectorProtocol so it can be passed directly to
LoRAFineTuner.finetune().
"""

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from loguru import logger

if TYPE_CHECKING:
    from src.training.phase2_pipeline import Phase2Result

# System prompt used when building ChatML messages for γ SFT
_SYSTEM_PROMPT = (
    "You are an expert data visualization assistant. "
    "Given tabular data and a user requirement, produce a high-quality, "
    "non-misleading chart configuration with a clear rationale."
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class AlphaEpisode:
    """Single α episode: paired with/without critic results."""

    dataset_id: str
    with_critic_result: "Phase2Result"
    without_critic_result: "Phase2Result"
    reward_gain: float  # with_critic.total - without_critic.total


@dataclass
class GammaEpisode:
    """Single γ episode: best-of-N selected for SFT."""

    dataset_id: str
    epoch: int
    candidates: List["Phase2Result"]  # N candidates
    best_idx: int
    best_reward: float
    # ChatML format for LoRAFineTuner
    messages: List[Dict[str, str]]  # [{"role": ..., "content": ...}, ...]


# ---------------------------------------------------------------------------
# Collector
# ---------------------------------------------------------------------------


class Phase2EpisodeCollector:
    """
    Collects Phase 2 episodes.

    Implements EpisodeCollectorProtocol for LoRAFineTuner compatibility.
    """

    def __init__(
        self,
        mode: str,  # "alpha" or "gamma"
        output_dir: Path,
        min_episodes: int = 20,
    ) -> None:
        if mode not in ("alpha", "gamma"):
            raise ValueError(f"mode must be 'alpha' or 'gamma', got: {mode!r}")
        self.mode = mode
        self.output_dir = output_dir
        self.min_episodes = min_episodes

        self._alpha_episodes: List[AlphaEpisode] = []
        self._gamma_episodes: List[GammaEpisode] = []

        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"Phase2EpisodeCollector initialized: mode={mode}, "
            f"output_dir={output_dir}"
        )

    # ------------------------------------------------------------------
    # EpisodeCollectorProtocol
    # ------------------------------------------------------------------

    @property
    def total_episodes(self) -> int:
        """Total episodes collected (mode-appropriate)."""
        if self.mode == "alpha":
            return len(self._alpha_episodes)
        return len(self._gamma_episodes)

    def is_ready_for_finetune(self) -> bool:
        """Whether enough episodes have been collected for LoRA SFT."""
        return self.total_episodes >= self.min_episodes

    def get_stats(self) -> Dict[str, Any]:
        """Return summary statistics (EpisodeCollectorProtocol)."""
        if self.mode == "alpha":
            return self.get_alpha_summary()
        return self._get_gamma_stats()

    def save_jsonl(self, output_path: Optional[Path] = None) -> Path:
        """
        Save γ episodes as ChatML JSONL for LoRAFineTuner.

        Raises RuntimeError in α mode (α does not train).
        """
        if self.mode == "alpha":
            raise RuntimeError(
                "save_jsonl() called on an alpha-mode collector. "
                "Alpha track does not produce SFT training data."
            )

        if output_path is None:
            output_path = self.output_dir / "gamma_chatml.jsonl"

        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as fh:
            for ep in self._gamma_episodes:
                record = {"messages": ep.messages}
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        logger.info(
            f"Saved {len(self._gamma_episodes)} γ ChatML episodes -> {output_path}"
        )
        return output_path

    # ------------------------------------------------------------------
    # α track
    # ------------------------------------------------------------------

    def collect_alpha(self, episode: AlphaEpisode) -> None:
        """Add a single α episode."""
        if self.mode != "alpha":
            raise RuntimeError(
                f"collect_alpha() called on a {self.mode!r}-mode collector."
            )
        self._alpha_episodes.append(episode)
        logger.debug(
            f"α episode collected: id={episode.dataset_id}, "
            f"gain={episode.reward_gain:.4f}"
        )

    def get_alpha_summary(self) -> Dict[str, Any]:
        """
        Return α analysis:
        - mean/std of reward_gain
        - per-dimension delta
        - win rate (with_critic total > without_critic total)
        """
        if not self._alpha_episodes:
            return {
                "n_episodes": 0,
                "reward_gain_mean": 0.0,
                "reward_gain_std": 0.0,
                "win_rate": 0.0,
                "per_dimension_delta": {},
            }

        gains = [ep.reward_gain for ep in self._alpha_episodes]
        mean_gain = statistics.mean(gains)
        std_gain = statistics.stdev(gains) if len(gains) > 1 else 0.0

        wins = sum(1 for ep in self._alpha_episodes if ep.reward_gain > 0)
        win_rate = wins / len(self._alpha_episodes)

        # Per-dimension delta
        all_dims = set()
        for ep in self._alpha_episodes:
            all_dims.update(ep.with_critic_result.rewards.keys())
            all_dims.update(ep.without_critic_result.rewards.keys())

        per_dim: Dict[str, float] = {}
        for dim in all_dims:
            deltas = []
            for ep in self._alpha_episodes:
                w = ep.with_critic_result.rewards.get(dim, 0.0)
                wo = ep.without_critic_result.rewards.get(dim, 0.0)
                deltas.append(w - wo)
            per_dim[dim] = statistics.mean(deltas) if deltas else 0.0

        return {
            "n_episodes": len(self._alpha_episodes),
            "reward_gain_mean": mean_gain,
            "reward_gain_std": std_gain,
            "win_rate": win_rate,
            "per_dimension_delta": per_dim,
        }

    # ------------------------------------------------------------------
    # γ track
    # ------------------------------------------------------------------

    def collect_gamma(self, episode: GammaEpisode) -> None:
        """Add a single γ episode (best-of-N)."""
        if self.mode != "gamma":
            raise RuntimeError(
                f"collect_gamma() called on a {self.mode!r}-mode collector."
            )
        self._gamma_episodes.append(episode)
        logger.debug(
            f"γ episode collected: id={episode.dataset_id}, epoch={episode.epoch}, "
            f"best_reward={episode.best_reward:.4f}"
        )

    def _build_chatml_messages(
        self,
        episode: GammaEpisode,
    ) -> List[Dict[str, str]]:
        """
        Convert best chart result into ChatML format for SFT.

        Format:
        [
          {"role": "system",    "content": SYSTEM_PROMPT},
          {"role": "user",      "content": "Data: <csv>\nRequirement: <req>"},
          {"role": "assistant", "content": best_rationale},
        ]
        """
        best = episode.candidates[episode.best_idx]

        # Reconstruct original dataset record fields from the result
        # The dataset_id is stored; we reconstruct the user message from what we know.
        user_content = (
            f"Dataset ID: {best.dataset_id}\n"
            f"Domain: {best.domain}\n"
            f"Requirement: (see dataset record)"
        )

        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": best.rationale},
        ]

    def build_gamma_episode(
        self,
        dataset_id: str,
        epoch: int,
        candidates: List["Phase2Result"],
    ) -> GammaEpisode:
        """
        Select the best candidate and build a GammaEpisode.

        Helper called by Phase2GammaTrainer.
        """
        best_idx = max(
            range(len(candidates)),
            key=lambda i: candidates[i].rewards.get("total", 0.0),
        )
        best_reward = candidates[best_idx].rewards.get("total", 0.0)

        episode = GammaEpisode(
            dataset_id=dataset_id,
            epoch=epoch,
            candidates=candidates,
            best_idx=best_idx,
            best_reward=best_reward,
            messages=[],  # filled below
        )
        episode.messages = self._build_chatml_messages(episode)
        return episode

    def _get_gamma_stats(self) -> Dict[str, Any]:
        """Return γ episode stats."""
        if not self._gamma_episodes:
            return {"n_episodes": 0, "mean_best_reward": 0.0}

        rewards = [ep.best_reward for ep in self._gamma_episodes]
        return {
            "n_episodes": len(self._gamma_episodes),
            "mean_best_reward": statistics.mean(rewards),
            "std_best_reward": statistics.stdev(rewards) if len(rewards) > 1 else 0.0,
        }
