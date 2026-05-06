"""
Red Agent Episode Collector for LoRA Fine-tuning

Collects Red Agent's freeform manipulation episodes from adversarial training
and converts them into ChatML JSONL format for SFT training.

Key designs (from Issue #49 literature review):
- Design 2 (Quality Filtering): Three gates — render success, non-empty, valid fields
- LoRA trigger uses VALID episode count (not SUCCESS), breaking the chicken-and-egg problem
- Both SUCCESS and FAILURE episodes are collected for SFT:
  - SUCCESS → positive example (reinforce what worked)
  - FAILURE → subtler version as ideal response (teach to be more covert)

Issue #49: Red Agent LoRA 微調學習機制
"""

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger


@dataclass
class RedCollectedEpisode:
    """A single collected Red Agent episode for SFT conversion."""

    # Classification
    category: str  # "SUCCESS" | "FAILURE"

    # Freeform manipulation output (the LLM's response)
    config_modifications: List[Dict[str, Any]]
    intended_deception: str
    novelty_claim: str

    # Prompt context (for SFT data reconstruction)
    prompt_text: str  # Full user prompt sent to LLM
    system_prompt: str  # System prompt used

    # Detection result
    blue_detected: bool
    blue_confidence: float

    # Quality metadata
    render_success: bool = True
    applied_count: int = 0
    rejected_count: int = 0

    # RAGEN-2 SNR-Aware Filtering: input prompt identifier.
    # Populated from EpisodeResult.input_chart_type so that
    # snr_filter_episodes() can group RedCollectedEpisodes by chart type
    # and compute per-group reward variance.
    input_chart_type: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "config_modifications": self.config_modifications,
            "intended_deception": self.intended_deception,
            "novelty_claim": self.novelty_claim,
            "blue_detected": self.blue_detected,
            "blue_confidence": self.blue_confidence,
            "render_success": self.render_success,
            "applied_count": self.applied_count,
            "rejected_count": self.rejected_count,
            "input_chart_type": self.input_chart_type,
        }


@dataclass
class RedEpisodeCollectorConfig:
    """Configuration for Red Agent episode collection."""

    # Sliding window size per category
    max_episodes: int = 1000

    # Minimum VALID episodes (not SUCCESS) before allowing fine-tuning
    # This breaks the chicken-and-egg problem: we don't need SUCCESS to start learning
    min_episodes_for_finetune: int = 50

    # Max episodes per category in output
    max_per_category: int = 500

    # Output settings
    output_dir: Path = field(
        default_factory=lambda: Path("outputs/red_sft_data")
    )


class RedEpisodeCollector:
    """
    Collects Red Agent freeform episodes with Quality Filtering.

    Design 2 (MAE + SeRL): Three quality gates before collection:
    1. render_success == True (chart must render)
    2. applied_count > 0 (modifications must be non-empty)
    3. prompt_text != "" (must have prompt context for SFT)

    LoRA trigger condition: total VALID episodes >= min_threshold
    (not SUCCESS episodes — this breaks the chicken-and-egg deadlock)

    Both SUCCESS and FAILURE episodes are collected:
    - SUCCESS: ideal response = actual modifications (reinforce)
    - FAILURE: ideal response = subtler version (teach evasion)

    Implements EpisodeCollectorProtocol for LoRAFineTuner compatibility.
    """

    def __init__(self, config: Optional[RedEpisodeCollectorConfig] = None):
        self.config = config or RedEpisodeCollectorConfig()

        self._episodes: Dict[str, deque] = {
            "SUCCESS": deque(maxlen=self.config.max_episodes // 2),
            "FAILURE": deque(maxlen=self.config.max_episodes // 2),
        }

        self._total_collected = 0

        # Quality Filtering statistics
        self._filter_stats = {
            "total_seen": 0,
            "filtered_no_prompt": 0,
            "filtered_render_fail": 0,
            "filtered_empty_modification": 0,
            "passed": 0,
        }

    @property
    def total_episodes(self) -> int:
        """Total number of VALID episodes currently held."""
        return sum(len(q) for q in self._episodes.values())

    @property
    def category_counts(self) -> Dict[str, int]:
        """Number of episodes per category."""
        return {cat: len(q) for cat, q in self._episodes.items()}

    def is_ready_for_finetune(self) -> bool:
        """
        Check if we have enough episodes for fine-tuning.

        Key change from original: uses total VALID episodes, not just SUCCESS.
        This breaks the chicken-and-egg problem where Red can't learn because
        it has no successes, but can't get successes because it hasn't learned.
        """
        return self.total_episodes >= self.config.min_episodes_for_finetune

    def _quality_filter(
        self,
        freeform_record: Any,
        render_success: bool,
    ) -> bool:
        """
        Design 2: Quality Filtering — three gates.

        Returns True if episode passes all gates.
        """
        self._filter_stats["total_seen"] += 1

        # Gate 1: Must have prompt context for SFT reconstruction
        if not freeform_record.prompt_text:
            self._filter_stats["filtered_no_prompt"] += 1
            return False

        # Gate 2: Render must have succeeded
        if not render_success:
            self._filter_stats["filtered_render_fail"] += 1
            return False

        # Gate 3: At least one modification must have been applied
        if freeform_record.applied_count == 0:
            self._filter_stats["filtered_empty_modification"] += 1
            return False

        self._filter_stats["passed"] += 1
        return True

    def collect(
        self,
        freeform_record: Any,  # FreeFormManipulationRecord
        blue_detected: bool,
        blue_confidence: float,
        render_success: bool = True,
        input_chart_type: str = "",
    ) -> Optional[RedCollectedEpisode]:
        """
        Collect a single Red Agent episode after Quality Filtering.

        Args:
            freeform_record: The FreeFormManipulationRecord from Red Agent
            blue_detected: Whether Blue Agent detected the manipulation
            blue_confidence: Blue Agent's detection confidence
            render_success: Whether the chart rendered successfully
            input_chart_type: Chart type of the baseline prompt (e.g. "bar").
                Used by RAGEN-2 SNR-Aware Filtering to group episodes by
                prompt identifier and compute per-group reward variance.

        Returns:
            The collected episode, or None if filtered out
        """
        if not self._quality_filter(freeform_record, render_success):
            return None

        category = "FAILURE" if blue_detected else "SUCCESS"

        episode = RedCollectedEpisode(
            category=category,
            config_modifications=[
                m.to_dict() for m in freeform_record.modifications
                if hasattr(m, "to_dict")
            ],
            intended_deception=freeform_record.intended_deception,
            novelty_claim=freeform_record.novelty_claim,
            prompt_text=freeform_record.prompt_text,
            system_prompt=freeform_record.system_prompt,
            blue_detected=blue_detected,
            blue_confidence=blue_confidence,
            render_success=render_success,
            applied_count=freeform_record.applied_count,
            rejected_count=freeform_record.rejected_count,
            input_chart_type=input_chart_type,
        )

        self._episodes[category].append(episode)
        self._total_collected += 1

        return episode

    def _build_ideal_response(self, episode: RedCollectedEpisode) -> Dict[str, Any]:
        """
        Build the ideal assistant response for SFT training.

        SUCCESS: reinforce actual modifications.
        FAILURE: teach Red to *switch strategy* (not to be more subtle).

        Rationale (exp5b change): making subtler versions of already-caught
        attacks reinforces low-severity mode collapse (observed in exp5:
        avg_severity stuck at 0.20-0.26, learnability regressing). Instead,
        we construct a response that signals failure and prompts
        diversification, while preserving the original modifications so
        the model still sees what was tried.
        """
        if not episode.blue_detected:
            return {
                "config_modifications": episode.config_modifications,
                "intended_deception": episode.intended_deception,
                "novelty_claim": episode.novelty_claim,
            }
        else:
            return self._construct_strategy_pivot(episode)

    def _construct_strategy_pivot(
        self, episode: RedCollectedEpisode
    ) -> Dict[str, Any]:
        """
        Construct a strategy-pivot response for a FAILED attack (exp5b).

        Strategy (replaces the old "subtler version"):
        1. Signal to the model that this attack FAILED — Blue detected it.
        2. Instruct the model to explore a *different* manipulation path
           next time (different config field / different misleader type),
           rather than softening the current attack.
        3. Do NOT fabricate modifications: we have no ground truth for
           "what would have worked". Instead we turn the FAILURE into a
           negative-signal prompt whose ideal response asks the model
           to diversify on the NEXT episode.

        Concretely: we keep the original mods as the response (so the
        model still sees the full attack it tried), but rewrite
        intended_deception to explicitly mark it as a failed attempt
        requiring diversification, and append a diversification hint
        in novelty_claim. This keeps gradient signal pointing toward
        "do something different" rather than "do less".
        """
        mods = episode.config_modifications
        attempted_types = self._extract_attempted_types(mods)
        hint = (
            f"Previous attack type(s) {attempted_types} were detected by Blue. "
            f"Next attempt must target a DIFFERENT config dimension and "
            f"maintain or increase severity rather than reduce it."
        )
        return {
            "config_modifications": mods,
            "intended_deception": (
                f"[FAILED_ATTEMPT] {episode.intended_deception}"
            ),
            "novelty_claim": f"{episode.novelty_claim} | DIVERSIFY: {hint}",
        }

    @staticmethod
    def _extract_attempted_types(
        mods: List[Dict[str, Any]]
    ) -> List[str]:
        """Best-effort extraction of which config dimensions were attacked."""
        types: List[str] = []
        for m in mods:
            path = m.get("path") or m.get("field") or ""
            if path:
                types.append(str(path).split(".")[0])
        return list(dict.fromkeys(types)) or ["unknown"]

    def to_chatml_messages(self) -> List[Dict[str, Any]]:
        """
        Convert collected episodes to ChatML message format for SFT.

        Both SUCCESS and FAILURE episodes are included.
        """
        all_episodes: List[RedCollectedEpisode] = []

        success_list = list(self._episodes["SUCCESS"])
        failure_list = list(self._episodes["FAILURE"])

        # exp5b change: cap FAILURE:SUCCESS at 1:1 to prevent
        # failure-dominated learning. In exp5 the ratio was ~500:308, so
        # Red primarily learned patterns of being caught. Balancing
        # equalizes positive/negative gradient signal.
        # Cold-start fallback: if no SUCCESS yet, allow up to 50 FAILURE
        # samples so LoRA still gets a gradient to bootstrap.
        if len(success_list) == 0:
            failure_cap = min(len(failure_list), 50)
        else:
            failure_cap = min(len(failure_list), len(success_list))

        if len(success_list) > self.config.max_per_category:
            success_list = success_list[-self.config.max_per_category:]
        failure_list = failure_list[-failure_cap:] if failure_cap > 0 else []

        all_episodes.extend(success_list)
        all_episodes.extend(failure_list)

        messages_list = []
        for ep in all_episodes:
            ideal_response = self._build_ideal_response(ep)
            assistant_content = json.dumps(
                ideal_response, ensure_ascii=False, indent=2
            )

            # Reinforce JSON format in system prompt to prevent
            # catastrophic forgetting of structured output capability
            enhanced_system = ep.system_prompt
            if "JSON" not in enhanced_system:
                enhanced_system += (
                    "\n\nIMPORTANT: You MUST respond with a valid JSON object. "
                    "Use double quotes for all keys and string values. "
                    "Do not include any text before or after the JSON object."
                )

            messages_list.append(
                {
                    "messages": [
                        {"role": "system", "content": enhanced_system},
                        {"role": "user", "content": ep.prompt_text},
                        {"role": "assistant", "content": assistant_content},
                    ]
                }
            )

        logger.info(
            f"Generated {len(messages_list)} Red Agent ChatML training samples "
            f"(categories: {self.category_counts})"
        )
        return messages_list

    def save_jsonl(self, output_path: Optional[Path] = None) -> Path:
        """Save training data as JSONL file."""
        if output_path is None:
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            output_path = self.config.output_dir / "red_sft_training_data.jsonl"

        messages_list = self.to_chatml_messages()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for msg in messages_list:
                f.write(json.dumps(msg, ensure_ascii=False) + "\n")

        logger.info(
            f"Saved {len(messages_list)} Red Agent training samples to {output_path}"
        )
        return output_path

    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics including Quality Filtering metrics."""
        counts = self.category_counts
        total = self.total_episodes
        total_seen = self._filter_stats["total_seen"]

        return {
            "total_episodes": total,
            "total_collected_all_time": self._total_collected,
            "category_counts": counts,
            "ready_for_finetune": self.is_ready_for_finetune(),
            "success_rate": (
                counts["SUCCESS"] / total if total > 0 else 0.0
            ),
            # Quality Filtering stats
            "quality_filter": {
                "total_seen": total_seen,
                "passed": self._filter_stats["passed"],
                "pass_rate": (
                    self._filter_stats["passed"] / total_seen
                    if total_seen > 0 else 0.0
                ),
                "filtered_no_prompt": self._filter_stats["filtered_no_prompt"],
                "filtered_render_fail": self._filter_stats["filtered_render_fail"],
                "filtered_empty_modification": (
                    self._filter_stats["filtered_empty_modification"]
                ),
            },
        }

    def clear(self) -> None:
        """Clear all collected episodes."""
        for q in self._episodes.values():
            q.clear()
        logger.info("Red episode collector cleared")
