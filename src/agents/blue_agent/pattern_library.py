"""
Pattern Library for Blue Agent (Issue #40)

Accumulative knowledge base of misleading patterns that Blue Agent learns
through adversarial training. Supports:
1. Known patterns (initialized from MisleaderType definitions)
2. Learned patterns (discovered during co-evolution with Red Agent)
3. Similarity matching (find similar patterns for detection hints)
4. Save/load for checkpoint integration

This is critical for RQ2: demonstrating that Blue Agent can adapt to
novel attacks through pattern accumulation during co-evolution.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from loguru import logger

from src.data.misleader_types import MISLEADER_TAXONOMY, MisleaderType

from .unknown_pattern_detector import ConfigDiff

# ========== Data Structures ==========


@dataclass
class PatternSignature:
    """Signature of a misleading pattern based on modified fields."""

    fields: Set[str]  # Set of modified field paths
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fields": sorted(self.fields),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PatternSignature":
        return cls(
            fields=set(data.get("fields", [])),
            description=data.get("description", ""),
        )


@dataclass
class LearnedPattern:
    """A pattern learned from adversarial training."""

    pattern_id: str  # Unique identifier
    signature: PatternSignature
    occurrence_count: int = 0
    detection_success_count: int = 0
    detection_failure_count: int = 0
    first_seen_epoch: int = 0
    last_seen_epoch: int = 0
    avg_anomaly_score: float = 0.0
    source_label: str = ""  # From NoveltyClassifier candidate_label

    @property
    def detection_rate(self) -> float:
        """Success rate of detecting this pattern."""
        total = self.detection_success_count + self.detection_failure_count
        if total == 0:
            return 0.0
        return self.detection_success_count / total

    @property
    def is_well_known(self) -> bool:
        """Whether this pattern has been seen enough times to be reliable."""
        return self.occurrence_count >= 3

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pattern_id": self.pattern_id,
            "signature": self.signature.to_dict(),
            "occurrence_count": self.occurrence_count,
            "detection_success_count": self.detection_success_count,
            "detection_failure_count": self.detection_failure_count,
            "first_seen_epoch": self.first_seen_epoch,
            "last_seen_epoch": self.last_seen_epoch,
            "avg_anomaly_score": self.avg_anomaly_score,
            "detection_rate": self.detection_rate,
            "source_label": self.source_label,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LearnedPattern":
        return cls(
            pattern_id=data["pattern_id"],
            signature=PatternSignature.from_dict(data.get("signature", {})),
            occurrence_count=data.get("occurrence_count", 0),
            detection_success_count=data.get("detection_success_count", 0),
            detection_failure_count=data.get("detection_failure_count", 0),
            first_seen_epoch=data.get("first_seen_epoch", 0),
            last_seen_epoch=data.get("last_seen_epoch", 0),
            avg_anomaly_score=data.get("avg_anomaly_score", 0.0),
            source_label=data.get("source_label", ""),
        )


# ========== Pattern Library ==========


class PatternLibrary:
    """Blue Agent's pattern knowledge base with dynamic expansion.

    Maintains two categories:
    1. Known patterns: Initialized from MisleaderType definitions
    2. Learned patterns: Discovered during adversarial training

    Supports similarity matching to help detect variants of known attacks.
    """

    def __init__(self) -> None:
        """Initialize the PatternLibrary with known patterns."""
        # Known patterns from MisleaderType taxonomy
        self.known_patterns: Dict[str, PatternSignature] = {}
        self._init_known_patterns()

        # Learned patterns from adversarial training
        self.learned_patterns: List[LearnedPattern] = []

        # Statistics
        self._total_recordings: int = 0
        self._novel_discoveries: int = 0

    def _init_known_patterns(self) -> None:
        """Initialize known patterns from MisleaderType config_cues."""
        from src.agents.red_agent.novelty_classifier import _FIELD_TYPE_SIGNATURES

        # Build reverse mapping: MisleaderType -> set of fields
        type_to_fields: Dict[str, Set[str]] = {}
        for field_path, types in _FIELD_TYPE_SIGNATURES.items():
            for mt in types:
                key = mt.value
                if key not in type_to_fields:
                    type_to_fields[key] = set()
                type_to_fields[key].add(field_path)

        for type_key, fields in type_to_fields.items():
            meta = MISLEADER_TAXONOMY.get(MisleaderType(type_key))
            description = meta.description if meta else type_key
            self.known_patterns[type_key] = PatternSignature(
                fields=fields,
                description=description,
            )

        logger.debug(
            f"PatternLibrary initialized with {len(self.known_patterns)} known patterns"
        )

    def record_new_pattern(
        self,
        config_diffs: List[ConfigDiff],
        detection_success: bool,
        anomaly_score: float,
        epoch: int = 0,
        source_label: str = "",
    ) -> Optional[LearnedPattern]:
        """Record a new (potentially unknown) pattern from adversarial training.

        If a similar pattern already exists, updates its statistics.
        Otherwise, creates a new LearnedPattern entry.

        Args:
            config_diffs: The config differences that define this pattern
            detection_success: Whether Blue Agent successfully detected it
            anomaly_score: The anomaly score from UnknownPatternDetector
            epoch: Current training epoch
            source_label: Label from NoveltyClassifier

        Returns:
            The LearnedPattern that was created or updated, or None if no diffs
        """
        if not config_diffs:
            return None

        self._total_recordings += 1

        # Create signature from diff fields
        fields = {d.field_path for d in config_diffs}
        signature = PatternSignature(fields=fields)

        # Check for similar existing pattern
        existing = self.find_similar_pattern(config_diffs)

        if existing is not None:
            # Update existing pattern
            existing.occurrence_count += 1
            existing.last_seen_epoch = epoch
            if detection_success:
                existing.detection_success_count += 1
            else:
                existing.detection_failure_count += 1
            # Running average of anomaly score
            n = existing.occurrence_count
            existing.avg_anomaly_score = (
                existing.avg_anomaly_score * (n - 1) + anomaly_score
            ) / n

            logger.debug(
                f"Updated pattern {existing.pattern_id}: "
                f"count={existing.occurrence_count}, "
                f"detection_rate={existing.detection_rate:.2f}"
            )
            return existing

        # Create new learned pattern
        self._novel_discoveries += 1
        pattern_id = f"learned_{self._novel_discoveries:04d}"

        new_pattern = LearnedPattern(
            pattern_id=pattern_id,
            signature=signature,
            occurrence_count=1,
            detection_success_count=1 if detection_success else 0,
            detection_failure_count=0 if detection_success else 1,
            first_seen_epoch=epoch,
            last_seen_epoch=epoch,
            avg_anomaly_score=anomaly_score,
            source_label=source_label,
        )
        self.learned_patterns.append(new_pattern)

        logger.info(
            f"New pattern discovered: {pattern_id} "
            f"(fields: {sorted(fields)}, anomaly={anomaly_score:.3f})"
        )
        return new_pattern

    def find_similar_pattern(
        self,
        config_diffs: List[ConfigDiff],
        similarity_threshold: float = 0.7,
    ) -> Optional[LearnedPattern]:
        """Find a similar learned pattern using Jaccard similarity.

        Args:
            config_diffs: The config differences to match
            similarity_threshold: Minimum Jaccard similarity to consider a match

        Returns:
            The most similar LearnedPattern above threshold, or None
        """
        if not config_diffs:
            return None

        query_fields = {d.field_path for d in config_diffs}
        best_match: Optional[LearnedPattern] = None
        best_similarity = 0.0

        for pattern in self.learned_patterns:
            sim = _jaccard_similarity(query_fields, pattern.signature.fields)
            if sim >= similarity_threshold and sim > best_similarity:
                best_similarity = sim
                best_match = pattern

        return best_match

    def find_similar_known_pattern(
        self,
        config_diffs: List[ConfigDiff],
        similarity_threshold: float = 0.5,
    ) -> Optional[str]:
        """Find a similar known pattern (MisleaderType).

        Args:
            config_diffs: The config differences to match
            similarity_threshold: Minimum similarity threshold

        Returns:
            The MisleaderType key of the most similar known pattern, or None
        """
        if not config_diffs:
            return None

        query_fields = {d.field_path for d in config_diffs}
        best_key: Optional[str] = None
        best_similarity = 0.0

        for type_key, sig in self.known_patterns.items():
            sim = _jaccard_similarity(query_fields, sig.fields)
            if sim >= similarity_threshold and sim > best_similarity:
                best_similarity = sim
                best_key = type_key

        return best_key

    def get_detection_hints(
        self,
        config_diffs: List[ConfigDiff],
    ) -> List[str]:
        """Provide detection hints based on accumulated pattern knowledge.

        Checks both learned and known patterns for similar modifications.

        Args:
            config_diffs: Current config differences to get hints for

        Returns:
            List of detection hint strings
        """
        if not config_diffs:
            return []

        hints = []
        query_fields = {d.field_path for d in config_diffs}

        # Check learned patterns
        for pattern in self.learned_patterns:
            sim = _jaccard_similarity(query_fields, pattern.signature.fields)
            if sim >= 0.5:
                if pattern.detection_rate < 0.5 and pattern.is_well_known:
                    hints.append(
                        f"Warning: Similar to pattern {pattern.pattern_id} "
                        f"(detection rate: {pattern.detection_rate:.0%}, "
                        f"seen {pattern.occurrence_count} times) — "
                        f"increase sensitivity"
                    )
                elif pattern.detection_rate >= 0.5 and pattern.is_well_known:
                    hints.append(
                        f"Known variant: Similar to pattern {pattern.pattern_id} "
                        f"(detection rate: {pattern.detection_rate:.0%})"
                    )

        return hints

    def get_sensitivity_boost(self, config_diffs: List[ConfigDiff]) -> float:
        """Get a sensitivity boost factor based on pattern history.

        If similar patterns have historically been hard to detect,
        return a positive boost to increase detection sensitivity.

        Args:
            config_diffs: Current config differences

        Returns:
            Boost factor (0.0 = no boost, positive = increase sensitivity)
        """
        if not config_diffs:
            return 0.0

        query_fields = {d.field_path for d in config_diffs}
        max_boost = 0.0

        for pattern in self.learned_patterns:
            if not pattern.is_well_known:
                continue
            sim = _jaccard_similarity(query_fields, pattern.signature.fields)
            if sim >= 0.5:
                # Low detection rate → higher boost
                failure_rate = 1.0 - pattern.detection_rate
                boost = failure_rate * sim * 0.1  # Max boost ~0.1
                max_boost = max(max_boost, boost)

        return max_boost

    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics of the pattern library."""
        if not self.learned_patterns:
            return {
                "known_patterns": len(self.known_patterns),
                "learned_patterns": 0,
                "total_recordings": self._total_recordings,
                "novel_discoveries": self._novel_discoveries,
                "avg_detection_rate": 0.0,
            }

        detection_rates = [p.detection_rate for p in self.learned_patterns]
        well_known = [p for p in self.learned_patterns if p.is_well_known]

        return {
            "known_patterns": len(self.known_patterns),
            "learned_patterns": len(self.learned_patterns),
            "well_known_patterns": len(well_known),
            "total_recordings": self._total_recordings,
            "novel_discoveries": self._novel_discoveries,
            "avg_detection_rate": (
                sum(detection_rates) / len(detection_rates) if detection_rates else 0.0
            ),
            "avg_occurrence_count": (
                sum(p.occurrence_count for p in self.learned_patterns)
                / len(self.learned_patterns)
                if self.learned_patterns
                else 0.0
            ),
        }

    # ========== Save / Load ==========

    def get_state(self) -> Dict[str, Any]:
        """Get serializable state for checkpointing."""
        return {
            "learned_patterns": [p.to_dict() for p in self.learned_patterns],
            "total_recordings": self._total_recordings,
            "novel_discoveries": self._novel_discoveries,
        }

    def load_state(self, state: Dict[str, Any]) -> None:
        """Load state from checkpoint."""
        self.learned_patterns = [
            LearnedPattern.from_dict(p) for p in state.get("learned_patterns", [])
        ]
        self._total_recordings = state.get("total_recordings", 0)
        self._novel_discoveries = state.get("novel_discoveries", 0)

        logger.info(
            f"PatternLibrary restored: {len(self.learned_patterns)} learned patterns, "
            f"{self._total_recordings} total recordings"
        )

    def save_to_file(self, path: Path) -> None:
        """Save pattern library to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.get_state(), f, indent=2, ensure_ascii=False)
        logger.info(f"PatternLibrary saved to {path}")

    def load_from_file(self, path: Path) -> None:
        """Load pattern library from a JSON file."""
        if not path.exists():
            logger.warning(f"PatternLibrary file not found: {path}")
            return
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        self.load_state(state)


# ========== Utility ==========


def _jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Compute Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union
