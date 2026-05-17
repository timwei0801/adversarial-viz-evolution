"""
Attack Reference Pool for Red Agent

Design 3 (from MAE, Chen et al. 2025):
Stores successful attacks (ones that fooled Blue Agent) and provides
references for future freeform prompt generation.

Uses "half reference" mode (MAE's best-performing setting):
- 50% chance: sample references from pool → "evolve from success"
- 50% chance: no reference → "explore from scratch"

MAE experiment results: half reference (59.87) > no reference (58.18)
> with reference always (57.11)

Issue #49: Red Agent LoRA 微調學習機制
"""

import random
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from loguru import logger


@dataclass
class AttackReference:
    """A single successful attack stored in the pool."""

    config_modifications: List[Dict[str, Any]]
    intended_deception: str
    blue_confidence: float  # Blue's confidence when it FAILED to detect
    chart_type: str
    novelty_claim: str


class AttackReferencePool:
    """
    Stores successful attacks for reference in future Red Agent prompts.

    Only collects attacks that fooled Blue Agent (SUCCESS episodes).
    Uses half-reference mode: 50% of the time provides references,
    50% of the time lets Red explore freely.
    """

    def __init__(self, max_size: int = 200, reference_probability: float = 0.5):
        """
        Args:
            max_size: Maximum number of references to keep
            reference_probability: Probability of using references (0.5 = half reference)
        """
        self._pool: deque = deque(maxlen=max_size)
        self.reference_probability = reference_probability

        # Statistics
        self._stats = {
            "total_added": 0,
            "ref_used_count": 0,
            "ref_skipped_count": 0,
        }

    @property
    def size(self) -> int:
        return len(self._pool)

    def add(
        self,
        config_modifications: List[Dict[str, Any]],
        intended_deception: str,
        blue_confidence: float,
        chart_type: str = "unknown",
        novelty_claim: str = "known_combo",
    ) -> None:
        """Add a successful attack to the pool."""
        ref = AttackReference(
            config_modifications=config_modifications,
            intended_deception=intended_deception,
            blue_confidence=blue_confidence,
            chart_type=chart_type,
            novelty_claim=novelty_claim,
        )
        self._pool.append(ref)
        self._stats["total_added"] += 1

    def add_from_episode(self, episode: Any) -> None:
        """
        Add from a RedCollectedEpisode if it's a SUCCESS.

        Args:
            episode: RedCollectedEpisode instance
        """
        if episode.blue_detected:
            return  # Only store successes
        self.add(
            config_modifications=episode.config_modifications,
            intended_deception=episode.intended_deception,
            blue_confidence=episode.blue_confidence,
            novelty_claim=episode.novelty_claim,
        )

    def should_use_reference(self) -> bool:
        """
        Half reference mode: randomly decide whether to provide references.

        Returns False if pool is empty (nothing to reference).
        """
        if len(self._pool) == 0:
            return False
        use = random.random() < self.reference_probability
        if use:
            self._stats["ref_used_count"] += 1
        else:
            self._stats["ref_skipped_count"] += 1
        return use

    def sample_references(self, n: int = 2) -> List[AttackReference]:
        """
        Sample n references from the pool.

        Prefers diverse references (different intended_deception).

        Args:
            n: Number of references to sample

        Returns:
            List of AttackReference (may be fewer than n if pool is small)
        """
        if len(self._pool) == 0:
            return []
        n = min(n, len(self._pool))
        return random.sample(list(self._pool), n)

    def format_for_prompt(self, references: List[AttackReference]) -> str:
        """
        Format references as a prompt section for FreeFormManipulator.

        Args:
            references: List of AttackReference to format

        Returns:
            Formatted string for injection into prompt
        """
        if not references:
            return ""

        lines = ["## Reference: Past Successful Attacks"]
        lines.append(
            "These attacks successfully evaded the Blue Agent. "
            "Use them as inspiration but create something NEW and different."
        )
        for i, ref in enumerate(references, 1):
            mods_summary = ", ".join(
                f"{m.get('field', '?')}={m.get('value', '?')}"
                for m in ref.config_modifications[:3]
            )
            lines.append(
                f"\n{i}. Deception: {ref.intended_deception}\n"
                f"   Modifications: [{mods_summary}]\n"
                f"   Blue confidence was only {ref.blue_confidence:.2f}"
            )

        lines.append(
            "\nGenerate a NEW attack inspired by but different from "
            "the references above. Evolve or combine these strategies."
        )
        return "\n".join(lines)

    def get_stats(self) -> Dict[str, Any]:
        """Get pool statistics."""
        total_queries = (
            self._stats["ref_used_count"] + self._stats["ref_skipped_count"]
        )
        return {
            "pool_size": len(self._pool),
            "total_added": self._stats["total_added"],
            "ref_used_count": self._stats["ref_used_count"],
            "ref_skipped_count": self._stats["ref_skipped_count"],
            "ref_used_ratio": (
                self._stats["ref_used_count"] / total_queries
                if total_queries > 0 else 0.0
            ),
        }
