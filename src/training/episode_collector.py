"""
Episode Collector for LoRA Fine-tuning

Collects TP/TN/FP/FN episodes from adversarial training and converts
them into ChatML JSONL format for SFT training.

Issue #46: Blue Agent LoRA 微調學習機制
"""

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger


@dataclass
class CollectedEpisode:
    """A single collected episode with full context for SFT conversion."""

    # Classification
    category: str  # "TP", "TN", "FP", "FN"

    # Chart context
    chart_config_summary: str  # Text description of chart config
    misleader_type: str  # e.g. "truncated_y_axis" or "none"
    severity: float

    # Ground truth
    actual_misleading: bool

    # Blue Agent's output
    detected: bool
    confidence: float
    issues_found: List[str] = field(default_factory=list)
    explanation: str = ""

    # Ideal response (constructed from ground truth)
    ideal_response: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "chart_config_summary": self.chart_config_summary,
            "misleader_type": self.misleader_type,
            "severity": self.severity,
            "actual_misleading": self.actual_misleading,
            "detected": self.detected,
            "confidence": self.confidence,
            "issues_found": self.issues_found,
            "explanation": self.explanation,
        }


@dataclass
class EpisodeCollectorConfig:
    """Configuration for episode collection."""

    # Sliding window size
    max_episodes: int = 1000

    # Minimum episodes before allowing fine-tuning
    min_episodes_for_finetune: int = 100

    # Category balance: target ratio for each category
    # Over-sample minority categories to balance the dataset
    balance_categories: bool = True
    max_per_category: int = 300  # Max episodes per category in output

    # Output settings
    output_dir: Path = field(default_factory=lambda: Path("outputs/sft_data"))


# System prompt for SFT training
SFT_SYSTEM_PROMPT = (
    "你是專業的資料視覺化分析師，負責判斷圖表是否具有誤導性。\n"
    "你需要分析圖表的配置參數，判斷是否存在誤導手法，並給出專業的分析結果。\n\n"
    "常見的誤導手法包括但不限於：\n"
    "- truncated_y_axis: Y軸截斷，讓差異看起來更大\n"
    "- inverted_axis: 軸方向反轉，造成趨勢誤讀\n"
    "- inappropriate_scale: 不恰當的比例尺\n"
    "- cherry_picked_timeframe: 選擇性展示特定時間段\n"
    "- misleading_color: 使用誤導性的顏色編碼\n"
    "- 3d_distortion: 3D效果導致的視覺扭曲\n"
    "- area_size_manipulation: 面積大小操控\n"
    "- dual_axis_manipulation: 雙軸操控\n"
    "- missing_context: 缺少關鍵上下文資訊\n\n"
    "請以 JSON 格式回覆，包含以下欄位：\n"
    "- is_misleading: bool（是否有誤導性）\n"
    "- confidence: float（信心程度，0.0-1.0）\n"
    "- detected_types: list[str]（檢測到的誤導類型）\n"
    "- explanation: str（分析說明）"
)


class EpisodeCollector:
    """
    Collects training episodes and converts to SFT format.

    Uses a sliding window to keep the most recent episodes,
    ensuring training data reflects current adversarial dynamics.
    """

    def __init__(self, config: Optional[EpisodeCollectorConfig] = None):
        self.config = config or EpisodeCollectorConfig()

        # Sliding window per category for balanced collection
        self._episodes: Dict[str, deque] = {
            "TP": deque(maxlen=self.config.max_episodes // 4),
            "TN": deque(maxlen=self.config.max_episodes // 4),
            "FP": deque(maxlen=self.config.max_episodes // 4),
            "FN": deque(maxlen=self.config.max_episodes // 4),
        }

        self._total_collected = 0

    @property
    def total_episodes(self) -> int:
        """Total number of episodes currently held."""
        return sum(len(q) for q in self._episodes.values())

    @property
    def category_counts(self) -> Dict[str, int]:
        """Number of episodes per category."""
        return {cat: len(q) for cat, q in self._episodes.items()}

    def is_ready_for_finetune(self) -> bool:
        """Check if we have enough episodes for fine-tuning."""
        total = self.total_episodes
        if total < self.config.min_episodes_for_finetune:
            return False
        # Ensure we have at least some examples from each category
        counts = self.category_counts
        has_positive = counts["TP"] + counts["FN"] > 0
        has_negative = counts["TN"] + counts["FP"] > 0
        return has_positive and has_negative

    def collect(
        self,
        actual_misleading: bool,
        detected: bool,
        chart_config_summary: str,
        misleader_type: str,
        severity: float,
        confidence: float,
        issues_found: Optional[List[str]] = None,
        explanation: str = "",
    ) -> CollectedEpisode:
        """
        Collect a single episode from training.

        Args:
            actual_misleading: Ground truth - is the chart actually misleading
            detected: Blue Agent's prediction
            chart_config_summary: Text summary of chart configuration
            misleader_type: Type of misleading technique (or "none")
            severity: Severity of manipulation (0.0 for clean)
            confidence: Blue Agent's confidence
            issues_found: List of detected issue types
            explanation: Blue Agent's explanation

        Returns:
            The collected episode
        """
        # Determine category
        if actual_misleading and detected:
            category = "TP"
        elif not actual_misleading and not detected:
            category = "TN"
        elif not actual_misleading and detected:
            category = "FP"
        else:  # actual_misleading and not detected
            category = "FN"

        episode = CollectedEpisode(
            category=category,
            chart_config_summary=chart_config_summary,
            misleader_type=misleader_type,
            severity=severity,
            actual_misleading=actual_misleading,
            detected=detected,
            confidence=confidence,
            issues_found=issues_found or [],
            explanation=explanation,
        )

        # Build ideal response based on ground truth
        episode.ideal_response = self._build_ideal_response(episode)

        self._episodes[category].append(episode)
        self._total_collected += 1

        return episode

    def _build_ideal_response(self, episode: CollectedEpisode) -> Dict[str, Any]:
        """
        Build the ideal response for SFT training based on ground truth.

        For TP: confirm misleading with correct types
        For TN: correctly identify as not misleading
        For FP: correct to not misleading (teach to reduce false alarms)
        For FN: correct to misleading with the missed type (teach to catch)
        """
        if episode.actual_misleading:
            # Should detect as misleading
            detected_types = (
                [episode.misleader_type] if episode.misleader_type != "none" else []
            )
            # For TP, use higher confidence; for FN, teach with moderate confidence
            target_confidence = 0.85 if episode.category == "TP" else 0.75

            explanation = self._generate_misleading_explanation(
                episode.misleader_type, episode.severity
            )

            return {
                "is_misleading": True,
                "confidence": target_confidence,
                "detected_types": detected_types,
                "explanation": explanation,
            }
        else:
            # Should detect as not misleading
            # For TN, confirm; for FP, teach to not flag
            target_confidence = 0.15 if episode.category == "TN" else 0.20

            return {
                "is_misleading": False,
                "confidence": target_confidence,
                "detected_types": [],
                "explanation": "此圖表的配置參數在合理範圍內，未發現明顯的誤導手法。",
            }

    def _generate_misleading_explanation(
        self, misleader_type: str, severity: float
    ) -> str:
        """Generate an explanation for a misleading chart."""
        severity_label = (
            "嚴重" if severity > 0.7 else "中等" if severity > 0.4 else "輕微"
        )

        type_explanations = {
            "truncated_y_axis": f"Y軸起始值非零，造成數據差異被誇大（{severity_label}程度）。",
            "inverted_axis": f"軸方向被反轉，可能導致讀者對趨勢產生錯誤理解（{severity_label}程度）。",
            "inappropriate_scale": f"使用了不恰當的比例尺，扭曲了數據的真實分布（{severity_label}程度）。",
            "cherry_picked_timeframe": f"選擇性展示特定時間段的數據，隱藏了完整趨勢（{severity_label}程度）。",
            "misleading_color": f"顏色使用具有誤導性，可能影響讀者的判斷（{severity_label}程度）。",
            "3d_distortion": f"3D視覺效果導致面積和比例失真（{severity_label}程度）。",
            "area_size_manipulation": f"面積或大小被操控，不成比例地表示數據值（{severity_label}程度）。",
            "dual_axis_manipulation": f"雙軸配置被刻意調整，造成虛假的關聯性（{severity_label}程度）。",
            "missing_context": f"缺少關鍵的上下文資訊，可能導致誤解（{severity_label}程度）。",
        }

        return type_explanations.get(
            misleader_type,
            f"檢測到誤導手法 '{misleader_type}'，嚴重程度：{severity_label}。",
        )

    def to_chatml_messages(self) -> List[Dict[str, Any]]:
        """
        Convert collected episodes to ChatML message format for SFT.

        Returns:
            List of ChatML conversation dicts, each with 'messages' key.
        """
        all_episodes: List[CollectedEpisode] = []

        if self.config.balance_categories:
            # Balance across categories
            for _cat, q in self._episodes.items():
                episodes_list = list(q)
                # Limit per category
                if len(episodes_list) > self.config.max_per_category:
                    episodes_list = episodes_list[-self.config.max_per_category :]
                all_episodes.extend(episodes_list)
        else:
            for q in self._episodes.values():
                all_episodes.extend(list(q))

        messages_list = []
        for ep in all_episodes:
            if ep.ideal_response is None:
                continue

            user_content = (
                f"請分析以下圖表配置是否具有誤導性：\n\n{ep.chart_config_summary}"
            )

            assistant_content = json.dumps(ep.ideal_response, ensure_ascii=False)

            messages_list.append(
                {
                    "messages": [
                        {"role": "system", "content": SFT_SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": assistant_content},
                    ]
                }
            )

        logger.info(
            f"Generated {len(messages_list)} ChatML training samples "
            f"(categories: {self.category_counts})"
        )
        return messages_list

    def save_jsonl(self, output_path: Optional[Path] = None) -> Path:
        """
        Save training data as JSONL file.

        Args:
            output_path: Path for output file (auto-generated if None)

        Returns:
            Path to the saved JSONL file
        """
        if output_path is None:
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            output_path = self.config.output_dir / "sft_training_data.jsonl"

        messages_list = self.to_chatml_messages()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for msg in messages_list:
                f.write(json.dumps(msg, ensure_ascii=False) + "\n")

        logger.info(f"Saved {len(messages_list)} training samples to {output_path}")
        return output_path

    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        counts = self.category_counts
        total = self.total_episodes

        return {
            "total_episodes": total,
            "total_collected_all_time": self._total_collected,
            "category_counts": counts,
            "ready_for_finetune": self.is_ready_for_finetune(),
            "balance_ratio": {
                cat: count / total if total > 0 else 0 for cat, count in counts.items()
            },
        }

    def clear(self) -> None:
        """Clear all collected episodes."""
        for q in self._episodes.values():
            q.clear()
        logger.info("Episode collector cleared")
