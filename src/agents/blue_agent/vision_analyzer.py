"""
Blue Agent 視覺分析模組

使用視覺 LLM (Claude Vision) 從圖表圖片中偵測誤導性設計。
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from loguru import logger
from PIL import Image

from src.data.misleader_types import MisleaderType
from src.llm.base import LLMInterface

# ========== Data Structures ==========


@dataclass
class VisualIssue:
    """視覺分析發現的問題"""

    issue_type: MisleaderType
    severity: float  # 0.0 to 1.0
    confidence: float  # 0.0 to 1.0
    location: Optional[str] = None
    description: str = ""
    visual_evidence: str = ""  # 視覺證據描述


@dataclass
class VisualAnalysisResult:
    """視覺分析結果"""

    issues: List[VisualIssue] = field(default_factory=list)
    chart_type_detected: str = "unknown"
    has_axis: bool = True
    has_legend: bool = False
    has_title: bool = False
    color_scheme: str = "unknown"
    overall_assessment: str = ""
    raw_response: Optional[Dict[str, Any]] = None

    @property
    def is_misleading(self) -> bool:
        """是否偵測到誤導"""
        return len(self.issues) > 0

    @property
    def max_severity(self) -> float:
        """最高嚴重度"""
        if not self.issues:
            return 0.0
        return max(issue.severity for issue in self.issues)

    @property
    def max_confidence(self) -> float:
        """最高信心度"""
        if not self.issues:
            return 0.0
        return max(issue.confidence for issue in self.issues)

    def to_dict(self) -> Dict[str, Any]:
        """轉換為字典"""
        return {
            "is_misleading": self.is_misleading,
            "issues": [
                {
                    "type": issue.issue_type.value,
                    "severity": issue.severity,
                    "confidence": issue.confidence,
                    "location": issue.location,
                    "description": issue.description,
                    "visual_evidence": issue.visual_evidence,
                }
                for issue in self.issues
            ],
            "chart_type_detected": self.chart_type_detected,
            "has_axis": self.has_axis,
            "has_legend": self.has_legend,
            "has_title": self.has_title,
            "color_scheme": self.color_scheme,
            "overall_assessment": self.overall_assessment,
        }


# ========== Prompt Templates ==========


BLUE_AGENT_VISION_SYSTEM_PROMPT = """You are an expert in data visualization analysis and misleading chart detection.

Your task is to carefully examine chart images and identify any misleading visual design elements.

You have deep expertise in:
- Axis manipulation detection (truncated axes, inverted scales, non-zero baselines)
- Visual distortion identification (3D effects, aspect ratio manipulation, size encoding issues)
- Color usage analysis (misleading color choices, poor contrast, inappropriate scales)
- Label and annotation issues (missing labels, misleading annotations, incomplete legends)
- Statistical misrepresentation through visual means

Be thorough but precise. Only flag issues you can clearly identify from the visual evidence.
Provide specific locations and evidence for each issue found.
"""


VISUAL_ANALYSIS_PROMPT = """Analyze this chart image for misleading visual design elements.

## Analysis Checklist
Please examine the following aspects:

### 1. Axis Analysis
- Does the Y-axis start from zero? (Critical for bar charts)
- Are axis scales linear and appropriate?
- Is the axis inverted or reversed?
- Are axis labels present and readable?

### 2. Proportion & Scale
- Is the aspect ratio reasonable (not stretched to exaggerate trends)?
- Are visual elements (bars, areas) proportional to data values?
- Is there any size manipulation?

### 3. 3D Effects
- Does the chart use 3D effects that distort perception?
- Are there perspective distortions?
- Do 3D elements make accurate comparison difficult?

### 4. Color Usage
- Are colors used appropriately for the data type?
- Is there misleading use of red/green for non-valence data?
- Are color gradients properly scaled?
- Is there sufficient contrast for readability?

### 5. Labels & Annotations
- Is the title present and accurate?
- Are all axes labeled?
- Is the legend complete and accurate?
- Are there misleading annotations?

## Response Format
Respond with a JSON object containing your analysis:

{{
    "chart_type_detected": "bar|line|pie|scatter|area|other",
    "chart_elements": {{
        "has_title": true/false,
        "has_x_axis_label": true/false,
        "has_y_axis_label": true/false,
        "has_legend": true/false,
        "has_grid": true/false
    }},
    "issues_found": [
        {{
            "type": "<one of: TRUNCATED_AXIS, INVERTED_AXIS, DUAL_AXIS_MANIPULATION, NON_LINEAR_SCALE, INCONSISTENT_INTERVALS, MISSING_AXIS_LABELS, ASPECT_RATIO_DISTORTION, THREE_D_DISTORTION, AREA_SIZE_MANIPULATION, PERSPECTIVE_DISTORTION, BUBBLE_SIZE_SCALING, CHERRY_PICKING, BINNING_MANIPULATION, AGGREGATION_DECEPTION, OUTLIER_HIDING, BASELINE_MANIPULATION, COLOR_MANIPULATION, MISLEADING_ANNOTATION, CHART_TYPE_MISMATCH, LEGEND_MANIPULATION, CORRELATION_CAUSATION, CONTEXT_OMISSION, FRAMING_BIAS, COMPARISON_DISTORTION, MISREPRESENTATION, CONCEALED_UNCERTAINTY, MISSING_NORMALIZATION, CUMULATIVE_MISUSE>",
            "severity": 0.0-1.0,
            "confidence": 0.0-1.0,
            "location": "y-axis|x-axis|chart-area|legend|title|annotation",
            "description": "detailed description of the issue",
            "visual_evidence": "what visual elements indicate this issue"
        }}
    ],

Pick the MOST SPECIFIC type label that matches the issue:
- Y-axis not starting at zero -> TRUNCATED_AXIS
- Y-axis goes large-to-small -> INVERTED_AXIS
- Two y-axes compared visually -> DUAL_AXIS_MANIPULATION
- Log/power scale without indication -> NON_LINEAR_SCALE
- Tick spacing irregular / order broken -> INCONSISTENT_INTERVALS
- Uneven histogram bin edges -> BINNING_MANIPULATION
- Visual axis warped piecewise -> MISREPRESENTATION
- Aggregation hides underlying detail -> AGGREGATION_DECEPTION
- Inappropriate chart shape -> CHART_TYPE_MISMATCH
- 3D effects distort comparison -> THREE_D_DISTORTION
- Selective data filtering -> CHERRY_PICKING
- Misleading color palette/gradient -> COLOR_MANIPULATION
- Distorted aspect ratio -> ASPECT_RATIO_DISTORTION
- Baseline shifted up to exaggerate differences -> BASELINE_MANIPULATION
- Outliers removed to hide variation -> OUTLIER_HIDING

    "color_scheme": "sequential|diverging|categorical|unknown",
    "overall_assessment": "summary of findings"
}}

If no issues are found, return an empty "issues_found" array.
Be conservative - only report issues you can clearly identify from the visual evidence.
"""


TARGETED_AXIS_ANALYSIS_PROMPT = """Analyze this chart's axis configuration for potential misleading elements.

Focus specifically on:
1. Y-axis baseline: Does it start from zero? If not, what is the starting value?
2. Axis scale: Is it linear? Logarithmic? Broken?
3. Axis direction: Is the axis inverted (high values at bottom)?
4. Axis range: Does it show the full data range or is it truncated?

For bar charts and area charts, a non-zero baseline is typically misleading.
For line charts, it depends on the context.

Respond with JSON:
{{
    "y_axis": {{
        "starts_at_zero": true/false,
        "baseline_value": number or null,
        "scale_type": "linear|logarithmic|unknown",
        "is_inverted": true/false,
        "is_truncated": true/false,
        "truncation_severity": 0.0-1.0
    }},
    "x_axis": {{
        "is_inverted": true/false,
        "has_consistent_intervals": true/false
    }},
    "issues": [
        {{
            "type": "TRUNCATED_AXIS|INVERTED_AXIS|NON_LINEAR_SCALE",
            "severity": 0.0-1.0,
            "confidence": 0.0-1.0,
            "description": "description"
        }}
    ]
}}
"""


TARGETED_3D_ANALYSIS_PROMPT = """Analyze this chart for 3D effects and perspective distortions.

Focus specifically on:
1. Is this a 3D chart (3D bars, 3D pie, etc.)?
2. Does the 3D effect distort the perception of values?
3. Are there perspective effects that make comparison difficult?
4. Can viewers accurately compare values despite any 3D effects?

3D effects in charts often mislead because:
- Perspective makes farther elements appear smaller
- Angles distort proportional relationships
- Occlusion hides important data

Respond with JSON:
{{
    "has_3d_effects": true/false,
    "effect_type": "3d_bars|3d_pie|3d_area|perspective|none",
    "distortion_severity": 0.0-1.0,
    "affects_perception": true/false,
    "issues": [
        {{
            "type": "THREE_D_DISTORTION|PERSPECTIVE_DISTORTION",
            "severity": 0.0-1.0,
            "confidence": 0.0-1.0,
            "description": "how the 3D effect misleads"
        }}
    ]
}}
"""


TARGETED_COLOR_ANALYSIS_PROMPT = """Analyze this chart's color usage for potential misleading elements.

Focus specifically on:
1. Color scheme appropriateness for the data type
2. Use of red/green that implies good/bad when data is neutral
3. Color gradient accuracy (linear perception)
4. Contrast and accessibility issues
5. Missing or misleading color legend

Respond with JSON:
{{
    "color_scheme_type": "sequential|diverging|categorical|unknown",
    "colors_detected": ["list of main colors"],
    "appropriateness": {{
        "for_data_type": true/false,
        "reason": "explanation"
    }},
    "potential_issues": {{
        "misleading_valence": true/false,
        "poor_contrast": true/false,
        "inconsistent_gradient": true/false,
        "missing_legend": true/false
    }},
    "issues": [
        {{
            "type": "INAPPROPRIATE_COLOR|COLOR_MANIPULATION|MISSING_LEGEND",
            "severity": 0.0-1.0,
            "confidence": 0.0-1.0,
            "description": "description"
        }}
    ]
}}
"""


# ========== Vision Analyzer ==========


class LLMVisionAnalyzer:
    """
    LLM 驅動的視覺分析器

    使用視覺 LLM（如 Claude Vision）分析圖表圖片，
    偵測各種視覺誤導設計。
    """

    def __init__(
        self,
        llm_client: LLMInterface,
        temperature: float = 0.3,  # 低溫度以獲得更一致的分析
        max_tokens: int = 2000,
    ):
        """
        初始化視覺分析器

        Args:
            llm_client: LLM 客戶端（需支援視覺功能）
            temperature: 生成溫度
            max_tokens: 最大回應 tokens
        """
        if not llm_client.supports_vision:
            raise ValueError(
                f"LLM client {llm_client.provider_name} does not support vision"
            )

        self.llm = llm_client
        self.temperature = temperature
        self.max_tokens = max_tokens

        logger.info(f"LLMVisionAnalyzer initialized with {llm_client.provider_name}")

    async def analyze(
        self,
        image: Union[str, Path, Image.Image, bytes],
    ) -> VisualAnalysisResult:
        """
        全面分析圖表圖片

        Args:
            image: 圖表圖片（路徑、PIL Image 或 bytes）

        Returns:
            VisualAnalysisResult 包含所有發現
        """
        logger.debug("Starting comprehensive visual analysis")

        try:
            response = await self.llm.generate_with_vision(
                prompt=VISUAL_ANALYSIS_PROMPT,
                images=[image],
                system_prompt=BLUE_AGENT_VISION_SYSTEM_PROMPT,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            # 解析回應
            result = self._parse_analysis_response(response.content)
            logger.debug(
                f"Visual analysis completed: {len(result.issues)} issues found"
            )
            return result

        except Exception as e:
            logger.warning(f"Visual analysis failed: {e}")
            return VisualAnalysisResult(overall_assessment=f"Analysis failed: {str(e)}")

    async def extract_yes_no_prob(
        self,
        image: Union[str, Path, Image.Image, bytes],
        model_override: Optional[str] = None,
    ) -> Optional[float]:
        """Q3 (2026-05-24) — short two-pass vision call for calibrated P(misleading).

        Runs an independent 1-token Yes/No vision query (CALIBRATION_PROMPT)
        with logprobs enabled. Marginalises Yes/No synonyms over the top-K
        logprobs and returns softmax P(misleading). Returns None if the
        backend does not return logprobs or neither Yes/No synonym appears.

        Cost: ~1 s per call (single token generation). Adds ~25% overhead
        on top of the existing 4-s-per-sample analyze pipeline.

        2026-05-28 — added ``model_override`` (audit Rank-2 path). When set,
        the calibration query is routed through that vLLM model name instead
        of the LoRA adapter the analyzer is wired to. Use ``model_override``
        = ``"Qwen/Qwen2.5-VL-7B-Instruct"`` (base model name) to recover
        wider Yes/No probability range — LoRA-tuned Blue's P(Yes) is crammed
        in [1e-4, 1.5e-2] because it was trained on JSON, not Yes/No.
        See ``docs/analysis/2026-05-28-synthesis-target-exceeded.md`` §7.
        """
        # Lazy import to avoid circular ref + keep module standalone
        from .reasoner import CALIBRATION_PROMPT
        from .calibration import extract_calibrated_prob

        try:
            response = await self.llm.generate_with_vision(
                prompt=CALIBRATION_PROMPT,
                images=[image],
                temperature=0.0,
                max_tokens=1,
                logprobs=True,
                top_logprobs=20,
                model=model_override,  # None → use self.llm.model (default)
            )
        except Exception as e:
            logger.debug(f"calibration vision call failed: {e}")
            return None

        prob = extract_calibrated_prob(
            response.first_token_logprobs,
            temperature=getattr(self, "calibration_temperature", 1.0),
        )
        return prob

    async def analyze_axis(
        self,
        image: Union[str, Path, Image.Image, bytes],
    ) -> VisualAnalysisResult:
        """
        針對軸相關問題的專門分析

        Args:
            image: 圖表圖片

        Returns:
            VisualAnalysisResult 包含軸相關發現
        """
        logger.debug("Starting targeted axis analysis")

        try:
            response = await self.llm.generate_with_vision(
                prompt=TARGETED_AXIS_ANALYSIS_PROMPT,
                images=[image],
                system_prompt=BLUE_AGENT_VISION_SYSTEM_PROMPT,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            result = self._parse_axis_response(response.content)
            return result

        except Exception as e:
            logger.warning(f"Axis analysis failed: {e}")
            return VisualAnalysisResult()

    async def analyze_3d_effects(
        self,
        image: Union[str, Path, Image.Image, bytes],
    ) -> VisualAnalysisResult:
        """
        針對 3D 效果的專門分析

        Args:
            image: 圖表圖片

        Returns:
            VisualAnalysisResult 包含 3D 相關發現
        """
        logger.debug("Starting targeted 3D analysis")

        try:
            response = await self.llm.generate_with_vision(
                prompt=TARGETED_3D_ANALYSIS_PROMPT,
                images=[image],
                system_prompt=BLUE_AGENT_VISION_SYSTEM_PROMPT,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            result = self._parse_3d_response(response.content)
            return result

        except Exception as e:
            logger.warning(f"3D analysis failed: {e}")
            return VisualAnalysisResult()

    async def analyze_colors(
        self,
        image: Union[str, Path, Image.Image, bytes],
    ) -> VisualAnalysisResult:
        """
        針對顏色使用的專門分析

        Args:
            image: 圖表圖片

        Returns:
            VisualAnalysisResult 包含顏色相關發現
        """
        logger.debug("Starting targeted color analysis")

        try:
            response = await self.llm.generate_with_vision(
                prompt=TARGETED_COLOR_ANALYSIS_PROMPT,
                images=[image],
                system_prompt=BLUE_AGENT_VISION_SYSTEM_PROMPT,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            result = self._parse_color_response(response.content)
            return result

        except Exception as e:
            logger.warning(f"Color analysis failed: {e}")
            return VisualAnalysisResult()

    async def comprehensive_analysis(
        self,
        image: Union[str, Path, Image.Image, bytes],
    ) -> VisualAnalysisResult:
        """
        執行多層次的綜合分析

        結合整體分析與各專項分析的結果。

        Args:
            image: 圖表圖片

        Returns:
            VisualAnalysisResult 綜合所有分析結果
        """
        logger.debug("Starting comprehensive multi-pass analysis")

        # 先執行整體分析
        main_result = await self.analyze(image)

        # 根據初步發現，執行針對性分析
        all_issues = list(main_result.issues)

        # 如果偵測到軸相關可能，進行深入分析
        axis_types = {
            MisleaderType.TRUNCATED_AXIS,
            MisleaderType.INVERTED_AXIS,
        }
        if any(issue.issue_type in axis_types for issue in main_result.issues):
            axis_result = await self.analyze_axis(image)
            all_issues.extend(axis_result.issues)

        # 如果偵測到 3D 效果可能，進行深入分析
        if any(
            issue.issue_type == MisleaderType.THREE_D_DISTORTION
            for issue in main_result.issues
        ):
            result_3d = await self.analyze_3d_effects(image)
            all_issues.extend(result_3d.issues)

        # 去重並保留最高信心度的結果
        unique_issues = self._deduplicate_issues(all_issues)

        return VisualAnalysisResult(
            issues=unique_issues,
            chart_type_detected=main_result.chart_type_detected,
            has_axis=main_result.has_axis,
            has_legend=main_result.has_legend,
            has_title=main_result.has_title,
            color_scheme=main_result.color_scheme,
            overall_assessment=main_result.overall_assessment,
        )

    # ========== Parsing Methods ==========

    def _parse_analysis_response(self, content: str) -> VisualAnalysisResult:
        """解析整體分析回應"""
        try:
            data = self._extract_json(content)

            issues = []
            for issue_data in data.get("issues_found", []):
                issue = self._parse_issue(issue_data)
                if issue:
                    issues.append(issue)

            chart_elements = data.get("chart_elements", {})

            return VisualAnalysisResult(
                issues=issues,
                chart_type_detected=data.get("chart_type_detected", "unknown"),
                has_axis=chart_elements.get("has_x_axis_label", True)
                or chart_elements.get("has_y_axis_label", True),
                has_legend=chart_elements.get("has_legend", False),
                has_title=chart_elements.get("has_title", False),
                color_scheme=data.get("color_scheme", "unknown"),
                overall_assessment=data.get("overall_assessment", ""),
                raw_response=data,
            )

        except Exception as e:
            logger.warning(f"Failed to parse analysis response: {e}")
            return VisualAnalysisResult(overall_assessment=f"Parse error: {str(e)}")

    def _parse_axis_response(self, content: str) -> VisualAnalysisResult:
        """解析軸分析回應"""
        try:
            data = self._extract_json(content)

            issues = []
            for issue_data in data.get("issues", []):
                issue = self._parse_issue(issue_data)
                if issue:
                    issue.location = "axis"
                    issues.append(issue)

            # 從 y_axis 資訊補充問題
            y_axis = data.get("y_axis", {})
            if y_axis.get("is_truncated") and not y_axis.get("starts_at_zero"):
                severity = y_axis.get("truncation_severity", 0.5)
                baseline = y_axis.get("baseline_value")

                # 檢查是否已經有此類問題
                has_truncation = any(
                    i.issue_type == MisleaderType.TRUNCATED_AXIS for i in issues
                )
                if not has_truncation:
                    issues.append(
                        VisualIssue(
                            issue_type=MisleaderType.TRUNCATED_AXIS,
                            severity=severity,
                            confidence=0.8,
                            location="y-axis",
                            description=(
                                f"Y-axis starts at {baseline} instead of 0"
                                if baseline
                                else "Y-axis does not start at zero"
                            ),
                            visual_evidence="Axis baseline is elevated",
                        )
                    )

            return VisualAnalysisResult(issues=issues, raw_response=data)

        except Exception as e:
            logger.warning(f"Failed to parse axis response: {e}")
            return VisualAnalysisResult()

    def _parse_3d_response(self, content: str) -> VisualAnalysisResult:
        """解析 3D 分析回應"""
        try:
            data = self._extract_json(content)

            issues = []
            for issue_data in data.get("issues", []):
                issue = self._parse_issue(issue_data)
                if issue:
                    issue.location = "chart-area"
                    issues.append(issue)

            # 從整體資訊補充問題
            if data.get("has_3d_effects") and data.get("affects_perception"):
                severity = data.get("distortion_severity", 0.5)
                effect_type = data.get("effect_type", "3d")

                has_3d_issue = any(
                    i.issue_type == MisleaderType.THREE_D_DISTORTION for i in issues
                )
                if not has_3d_issue:
                    issues.append(
                        VisualIssue(
                            issue_type=MisleaderType.THREE_D_DISTORTION,
                            severity=severity,
                            confidence=0.75,
                            location="chart-area",
                            description=f"3D {effect_type} effect distorts perception",
                            visual_evidence="3D rendering affects accurate comparison",
                        )
                    )

            return VisualAnalysisResult(issues=issues, raw_response=data)

        except Exception as e:
            logger.warning(f"Failed to parse 3D response: {e}")
            return VisualAnalysisResult()

    def _parse_color_response(self, content: str) -> VisualAnalysisResult:
        """解析顏色分析回應"""
        try:
            data = self._extract_json(content)

            issues = []
            for issue_data in data.get("issues", []):
                issue = self._parse_issue(issue_data)
                if issue:
                    issues.append(issue)

            color_scheme = data.get("color_scheme_type", "unknown")

            return VisualAnalysisResult(
                issues=issues,
                color_scheme=color_scheme,
                raw_response=data,
            )

        except Exception as e:
            logger.warning(f"Failed to parse color response: {e}")
            return VisualAnalysisResult()

    def _parse_issue(self, issue_data: Dict[str, Any]) -> Optional[VisualIssue]:
        """解析單個問題"""
        try:
            issue_type_str = issue_data.get("type", "")
            issue_type = self._parse_misleader_type(issue_type_str)

            if issue_type is None:
                return None

            return VisualIssue(
                issue_type=issue_type,
                severity=float(issue_data.get("severity", 0.5)),
                confidence=float(issue_data.get("confidence", 0.5)),
                location=issue_data.get("location"),
                description=issue_data.get("description", ""),
                visual_evidence=issue_data.get("visual_evidence", ""),
            )

        except Exception as e:
            logger.warning(f"Failed to parse issue: {e}")
            return None

    def _parse_misleader_type(self, type_str: str) -> Optional[MisleaderType]:
        """解析誤導類型字串"""
        if not type_str:
            return None

        # 清理字串
        clean = type_str.upper().replace(" ", "_").replace("-", "_")

        # 嘗試直接匹配（包含 LLM 可能回傳的別名）
        type_mapping = {
            # 軸相關
            "TRUNCATED_AXIS": MisleaderType.TRUNCATED_AXIS,
            "INVERTED_AXIS": MisleaderType.INVERTED_AXIS,
            "NON_LINEAR_SCALE": MisleaderType.NON_LINEAR_SCALE,
            "DUAL_AXIS_MANIPULATION": MisleaderType.DUAL_AXIS_MANIPULATION,
            "INCONSISTENT_INTERVALS": MisleaderType.INCONSISTENT_INTERVALS,
            "MISSING_AXIS_LABELS": MisleaderType.MISSING_AXIS_LABELS,
            # 視覺扭曲
            "THREE_D_DISTORTION": MisleaderType.THREE_D_DISTORTION,
            "3D_DISTORTION": MisleaderType.THREE_D_DISTORTION,
            "ASPECT_RATIO_DISTORTION": MisleaderType.ASPECT_RATIO_DISTORTION,
            "PERSPECTIVE_DISTORTION": MisleaderType.PERSPECTIVE_DISTORTION,
            "AREA_SIZE_MANIPULATION": MisleaderType.AREA_SIZE_MANIPULATION,
            # 設計欺騙（LLM 別名對應）
            "COLOR_MANIPULATION": MisleaderType.COLOR_MANIPULATION,
            "INAPPROPRIATE_COLOR": MisleaderType.COLOR_MANIPULATION,  # 別名
            "MISLEADING_COLOR": MisleaderType.COLOR_MANIPULATION,  # 別名
            "MISLEADING_ANNOTATION": MisleaderType.MISLEADING_ANNOTATION,
            "LEGEND_MANIPULATION": MisleaderType.LEGEND_MANIPULATION,
            "MISSING_LEGEND": MisleaderType.LEGEND_MANIPULATION,  # 別名
            "CHART_TYPE_MISMATCH": MisleaderType.CHART_TYPE_MISMATCH,
            # 認知利用
            "FRAMING_BIAS": MisleaderType.FRAMING_BIAS,
            "CONTEXT_OMISSION": MisleaderType.CONTEXT_OMISSION,
            "CORRELATION_CAUSATION": MisleaderType.CORRELATION_CAUSATION,
            # 數據操控
            "CHERRY_PICKING": MisleaderType.CHERRY_PICKING,
            "BASELINE_MANIPULATION": MisleaderType.BASELINE_MANIPULATION,
            "MISREPRESENTATION": MisleaderType.MISREPRESENTATION,
        }

        if clean in type_mapping:
            return type_mapping[clean]

        # 嘗試 enum 匹配
        for mt in MisleaderType:
            if mt.name == clean or mt.value == clean.lower():
                return mt

        logger.debug(f"Unknown misleader type: {type_str}")
        return None

    def _extract_json(self, content: str) -> Dict[str, Any]:
        """從回應中提取 JSON"""
        content = content.strip()

        # 移除 markdown code block
        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines)

        return json.loads(content)

    def _deduplicate_issues(self, issues: List[VisualIssue]) -> List[VisualIssue]:
        """去除重複問題，保留最高信心度的"""
        seen: Dict[MisleaderType, VisualIssue] = {}

        for issue in issues:
            key = issue.issue_type
            if key not in seen or issue.confidence > seen[key].confidence:
                seen[key] = issue

        return list(seen.values())


# ========== Sync Wrapper ==========


class LLMVisionAnalyzerSync:
    """同步版本的視覺分析器"""

    def __init__(self, *args, **kwargs):
        import asyncio

        self._async_analyzer = LLMVisionAnalyzer(*args, **kwargs)
        self._loop = asyncio.new_event_loop()

    def analyze(self, image) -> VisualAnalysisResult:
        return self._loop.run_until_complete(self._async_analyzer.analyze(image))

    def analyze_axis(self, image) -> VisualAnalysisResult:
        return self._loop.run_until_complete(self._async_analyzer.analyze_axis(image))

    def analyze_3d_effects(self, image) -> VisualAnalysisResult:
        return self._loop.run_until_complete(
            self._async_analyzer.analyze_3d_effects(image)
        )

    def analyze_colors(self, image) -> VisualAnalysisResult:
        return self._loop.run_until_complete(self._async_analyzer.analyze_colors(image))

    def comprehensive_analysis(self, image) -> VisualAnalysisResult:
        return self._loop.run_until_complete(
            self._async_analyzer.comprehensive_analysis(image)
        )
