"""
Episode Collector for LoRA Fine-tuning

Collects TP/TN/FP/FN episodes from adversarial training and converts
them into ChatML JSONL format for SFT training.

Issue #46: Blue Agent LoRA 微調學習機制
"""

import json
import random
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

    # Chart image path (for vision LoRA training)
    chart_image_path: Optional[str] = None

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


# System prompt for SFT training — must match the runtime reasoner's
# REASONING_SYSTEM_PROMPT exactly so the fine-tuned model behaves
# correctly when the Blue Agent reasoner calls it at inference time.
SFT_SYSTEM_PROMPT = (
    "You are an expert in data visualization analysis and misleading chart detection.\n\n"
    "Your task is to analyze findings from multiple detection sources and make a "
    "final judgment about whether a chart is misleading.\n\n"
    "You have expertise in:\n"
    "- Visual deception techniques (truncated axes, 3D effects, aspect ratio manipulation)\n"
    "- Configuration-based issues (axis settings, color choices, chart type mismatches)\n"
    "- Data consistency problems (cherry-picking, aggregation deception, outlier hiding)\n\n"
    "Be thorough but fair. Consider:\n"
    "1. The severity and confidence of each finding\n"
    "2. How multiple issues might compound the misleading effect\n"
    "3. Whether findings from different sources corroborate each other\n"
    "4. Context and intent (some issues may be minor or acceptable)\n\n"
    "Provide clear, actionable explanations that a non-expert can understand."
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
        chart_image_bytes: Optional[bytes] = None,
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
            chart_image_bytes: PNG bytes of the chart (for vision LoRA training)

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

        # Save chart image if provided (for vision LoRA training)
        image_path = None
        if chart_image_bytes is not None:
            img_dir = self.config.output_dir / "chart_images"
            img_dir.mkdir(parents=True, exist_ok=True)
            image_path = str(
                img_dir / f"ep_{self._total_collected:06d}_{category}.png"
            )
            with open(image_path, "wb") as f:
                f.write(chart_image_bytes)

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
            chart_image_path=image_path,
        )

        # Build ideal response based on ground truth
        episode.ideal_response = self._build_ideal_response(episode)

        self._episodes[category].append(episode)
        self._total_collected += 1

        return episode

    def _build_ideal_response(self, episode: CollectedEpisode) -> Dict[str, Any]:
        """
        Build the ideal response for SFT training based on ground truth.

        Response schema matches the runtime reasoner exactly:
        {is_misleading, confidence, main_issues, explanation, reasoning,
         recommended_action}.

        For TP: confirm misleading with correct types
        For TN: correctly identify as not misleading
        For FP: correct to not misleading (teach to reduce false alarms)
        For FN: correct to misleading with the missed type (teach to catch)
        """
        if episode.actual_misleading:
            main_issues = (
                [episode.misleader_type] if episode.misleader_type != "none" else []
            )

            # Dynamic confidence based on severity
            base = 0.65 + episode.severity * 0.25  # 0.65-0.90
            if episode.category == "TP":
                target_confidence = round(min(base + 0.05, 0.95), 2)
            else:  # FN
                target_confidence = round(min(base, 0.90), 2)

            reasoning, explanation, recommended = (
                self._generate_misleading_explanation(
                    episode.misleader_type,
                    episode.severity,
                    episode.chart_config_summary,
                )
            )

            return {
                "is_misleading": True,
                "confidence": target_confidence,
                "main_issues": main_issues,
                "explanation": explanation,
                "reasoning": reasoning,
                "recommended_action": recommended,
            }
        else:
            target_confidence = round(
                0.10 + random.random() * 0.10, 2,
            )
            if episode.category == "FP":
                target_confidence = round(
                    0.15 + random.random() * 0.10, 2,
                )

            reasoning, explanation, recommended = (
                self._generate_clean_explanation(
                    episode.chart_config_summary,
                )
            )

            return {
                "is_misleading": False,
                "confidence": target_confidence,
                "main_issues": [],
                "explanation": explanation,
                "reasoning": reasoning,
                "recommended_action": recommended,
            }

    def _generate_misleading_explanation(
        self, misleader_type: str, severity: float, chart_summary: str
    ) -> tuple:
        """
        Generate (reasoning, explanation, recommended_action) in English,
        matching the runtime reasoner's output language and style.
        """
        sev = "high" if severity > 0.7 else "moderate" if severity > 0.4 else "low"

        type_reasoning = {
            "truncated_y_axis": (
                f"1. Checked Y-axis settings: the Y-axis does not start from zero, "
                f"which exaggerates differences between data points. "
                f"2. Severity assessment: {sev}-severity truncation visually amplifies "
                f"small differences. "
                f"3. Conclusion: Y-axis truncation is a common misleading technique."
            ),
            "inverted_axis": (
                f"1. Checked axis direction: the axis is set to reversed, which causes "
                f"readers to misinterpret the trend direction. "
                f"2. Severity assessment: {sev}-severity inversion may lead readers to "
                f"draw opposite conclusions. "
                f"3. Conclusion: axis inversion constitutes misleading design."
            ),
            "inappropriate_scale": (
                f"1. Checked scale settings: the scale type or interval is inappropriate "
                f"for this data. "
                f"2. Severity assessment: {sev}-severity scale distortion skews the "
                f"true data distribution. "
                f"3. Conclusion: the scale setting is misleading."
            ),
            "cherry_picked_timeframe": (
                f"1. Checked data range: only a selective subset of the time period "
                f"is displayed. "
                f"2. Severity assessment: {sev}-severity cherry-picking hides the "
                f"complete trend. "
                f"3. Conclusion: the time range selection is misleading."
            ),
            "misleading_color": (
                f"1. Checked color settings: the color mapping is inconsistent with "
                f"data semantics. "
                f"2. Severity assessment: {sev}-severity color misuse may cause "
                f"incorrect associations. "
                f"3. Conclusion: the color usage is misleading."
            ),
            "3d_distortion": (
                f"1. Checked 3D settings: 3D effects are enabled. "
                f"2. Severity assessment: {sev}-severity 3D perspective causes "
                f"non-linear distortion of areas and proportions. "
                f"3. Conclusion: 3D effects cause visual distortion."
            ),
            "area_size_manipulation": (
                f"1. Checked area representation: element sizes are not proportional "
                f"to data values. "
                f"2. Severity assessment: {sev}-severity size manipulation misleads "
                f"readers about relative magnitudes. "
                f"3. Conclusion: area/size representation is misleading."
            ),
            "dual_axis_manipulation": (
                f"1. Checked dual-axis settings: the chart uses dual Y-axes with "
                f"potentially manipulated ranges. "
                f"2. Severity assessment: {sev}-severity dual-axis manipulation may "
                f"create a false visual correlation. "
                f"3. Conclusion: the dual-axis configuration is misleading."
            ),
            "missing_context": (
                f"1. Checked contextual information: the chart lacks critical "
                f"background information or annotations. "
                f"2. Severity assessment: {sev}-severity context omission prevents "
                f"correct interpretation. "
                f"3. Conclusion: essential context is missing."
            ),
        }

        reasoning = type_reasoning.get(
            misleader_type,
            (
                f"1. Analyzed chart configuration and found potential misleading "
                f"technique '{misleader_type}'. "
                f"2. Severity assessment: {sev}. "
                f"3. Conclusion: this chart contains misleading elements."
            ),
        )

        type_explanations = {
            "truncated_y_axis": (
                f"The Y-axis does not start from zero, exaggerating differences "
                f"between data points ({sev} severity)."
            ),
            "inverted_axis": (
                f"The axis direction is reversed, which may cause readers to "
                f"misinterpret the trend ({sev} severity)."
            ),
            "inappropriate_scale": (
                f"An inappropriate scale is used, distorting the true data "
                f"distribution ({sev} severity)."
            ),
            "cherry_picked_timeframe": (
                f"Only a selective time period is shown, hiding the complete "
                f"trend ({sev} severity)."
            ),
            "misleading_color": (
                f"The color usage is misleading and may affect reader "
                f"judgment ({sev} severity)."
            ),
            "3d_distortion": (
                f"3D visual effects cause area and proportion "
                f"distortion ({sev} severity)."
            ),
            "area_size_manipulation": (
                f"Element sizes are manipulated to misrepresent data "
                f"values ({sev} severity)."
            ),
            "dual_axis_manipulation": (
                f"The dual-axis configuration is manipulated to create a false "
                f"visual correlation ({sev} severity)."
            ),
            "missing_context": (
                f"Critical context information is missing, which may cause "
                f"misinterpretation ({sev} severity)."
            ),
        }

        explanation = type_explanations.get(
            misleader_type,
            f"Misleading technique '{misleader_type}' detected ({sev} severity).",
        )

        recommended = (
            "Viewers should be cautious when interpreting this chart. "
            "Creators should fix the identified issues to present data accurately."
        )

        return reasoning, explanation, recommended

    def _generate_clean_explanation(self, chart_summary: str) -> tuple:
        """
        Generate (reasoning, explanation, recommended_action) in English
        for a clean (non-misleading) chart.
        """
        checks = []
        checks.append("1. Checked Y-axis settings:")
        if "最小值=0" in chart_summary or "最小值=自動" in chart_summary:
            checks.append("Y-axis starts from zero or auto, no truncation.")
        elif "Y軸設定" in chart_summary:
            checks.append("Y-axis range covers the full data distribution.")
        else:
            checks.append("Y-axis uses default settings, range is reasonable.")

        checks.append("2. Checked axis direction:")
        if "反轉=False" in chart_summary:
            checks.append("axis direction is normal, not reversed.")
        else:
            checks.append("axis direction is default (forward).")

        checks.append("3. Checked 3D effects:")
        if "3D效果: 停用" in chart_summary:
            checks.append("no 3D effects enabled, no perspective distortion.")
        else:
            checks.append("no 3D-related settings found.")

        checks.append("4. Checked proportions and colors:")
        checks.append("aspect ratio is within reasonable bounds.")
        checks.append("color scheme shows no obvious issues.")
        checks.append("5. Conclusion: no misleading techniques detected.")

        reasoning = " ".join(checks)

        explanation_templates = [
            "All chart parameters are within reasonable ranges. No misleading "
            "techniques such as axis truncation, inversion, or 3D distortion found.",
            "After analyzing all configuration parameters, no common misleading "
            "techniques were detected. The chart presents data faithfully.",
            "The chart configuration is clean: axis ranges are reasonable, no "
            "inversion, no 3D effects, and appropriate color usage.",
            "All visualization parameters are within standard bounds. The chart "
            "accurately represents the underlying data.",
            "Checked Y-axis range, axis direction, scale, 3D settings, and color "
            "scheme. No misleading issues found.",
        ]

        explanation = random.choice(explanation_templates)
        recommended = "No action needed. The chart appears to present data accurately."

        return reasoning, explanation, recommended

    def _format_as_findings(self, episode: CollectedEpisode) -> str:
        """
        Format an episode's chart config summary as a three-section findings
        report, matching the runtime REASONING_PROMPT template exactly.

        This ensures the fine-tuned model sees the same input structure at
        training time as it will at inference time.
        """
        config_summary = episode.chart_config_summary

        # --- Visual Analysis Findings ---
        # At training time we don't have actual visual analysis, so we
        # simulate plausible visual findings based on the episode metadata.
        if episode.actual_misleading and episode.misleader_type != "none":
            visual_section = (
                f"Chart type detected: {self._extract_chart_type(config_summary)}\n"
                f"Number of issues: 1\n\n"
                f"Issues found:\n"
                f"  1. {episode.misleader_type}"
                f" (severity: {episode.severity:.2f},"
                f" confidence: {episode.confidence:.2f})\n"
                f"     Description: Potential {episode.misleader_type.replace('_', ' ')}"
                f" detected in chart"
            )
        else:
            visual_section = (
                f"Chart type detected: {self._extract_chart_type(config_summary)}\n"
                f"No visual issues found.\n"
                f"Overall assessment: Clean"
            )

        # --- Configuration Analysis Findings ---
        config_section = f"Chart configuration summary:\n{config_summary}"
        if episode.actual_misleading and episode.misleader_type != "none":
            config_section += (
                f"\n\nNumber of configuration issues: 1\n\n"
                f"  1. {episode.misleader_type}"
                f" (severity: {episode.severity:.2f},"
                f" confidence: {episode.confidence:.2f})\n"
                f"     Description: Configuration indicates"
                f" {episode.misleader_type.replace('_', ' ')}"
            )
        else:
            config_section += "\n\nNo configuration issues found."

        # --- Data Consistency Findings ---
        data_section = "No data consistency issues found."

        # Assemble using the exact REASONING_PROMPT template structure
        user_content = (
            "Analyze the following detection findings and make a final judgment.\n\n"
            "## Visual Analysis Findings\n"
            f"{visual_section}\n\n"
            "## Configuration Analysis Findings\n"
            f"{config_section}\n\n"
            "## Data Consistency Findings\n"
            f"{data_section}\n\n"
            "## Task\n"
            "Based on all findings above, determine:\n"
            "1. Is this chart misleading overall?\n"
            "2. What is your confidence level (0.0-1.0)?\n"
            "3. What are the main issues detected?\n"
            "4. Provide a clear explanation for non-experts\n"
            "5. What action do you recommend?\n\n"
            "## Response Format\n"
            "Respond with a JSON object:\n"
            "{\n"
            '    "is_misleading": true/false,\n'
            '    "confidence": 0.0-1.0,\n'
            '    "main_issues": ["issue1", "issue2"],\n'
            '    "explanation": "Clear explanation for non-experts about '
            'why this chart is/isn\'t misleading",\n'
            '    "reasoning": "Your step-by-step reasoning process",\n'
            '    "recommended_action": "What should viewers/creators do '
            'about this chart"\n'
            "}\n\n"
            "Be conservative - only flag as misleading if there is clear evidence.\n"
            "If no significant issues are found, set is_misleading to false."
        )
        return user_content

    @staticmethod
    def _extract_chart_type(config_summary: str) -> str:
        """Extract chart type from a config summary string."""
        for line in config_summary.split("\n"):
            if "圖表類型:" in line:
                return line.split(":", 1)[1].strip()
        return "unknown"

    def to_chatml_messages(self) -> List[Dict[str, Any]]:
        """
        Convert collected episodes to ChatML message format for SFT.

        The user message uses the three-section findings format matching
        the runtime REASONING_PROMPT so the fine-tuned model sees identical
        input structure during training and inference.

        Returns:
            List of ChatML conversation dicts, each with 'messages' key.
        """
        all_episodes: List[CollectedEpisode] = []

        if self.config.balance_categories:
            for _cat, q in self._episodes.items():
                episodes_list = list(q)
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

            user_content = self._format_as_findings(ep)
            assistant_content = json.dumps(ep.ideal_response, ensure_ascii=False)

            entry = {
                "messages": [
                    {"role": "system", "content": SFT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ],
            }
            # Include image path for vision LoRA training (worker reads this)
            if ep.chart_image_path:
                entry["chart_image_path"] = ep.chart_image_path
            messages_list.append(entry)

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
