"""
Blue Agent LLM 推理模組

使用 LLM 整合多種分析結果（視覺、配置、數據）進行最終推理判斷，
生成人類可讀的解釋。
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from loguru import logger

from src.llm.base import LLMInterface

from .vision_analyzer import VisualAnalysisResult

# ========== Data Structures ==========


@dataclass
class DetectionIssueInfo:
    """用於推理的問題資訊（簡化版）"""

    issue_type: str
    severity: float
    confidence: float
    description: str
    location: Optional[str] = None
    source: str = "unknown"  # visual, config, data


@dataclass
class ReasoningResult:
    """LLM 推理結果"""

    is_misleading: bool
    confidence: float  # 0.0 to 1.0
    explanation: str  # 人類可讀的解釋
    detected_issues: List[str] = field(default_factory=list)  # 問題類型列表
    recommended_action: str = ""  # 建議的行動
    reasoning_trace: str = ""  # 推理過程追蹤
    raw_response: Optional[Dict[str, Any]] = None
    # Q3 (2026-05-24) — calibrated probability from first-token yes/no
    # logit marginalisation. None when the reasoner did not request
    # logprobs OR when neither yes/no synonym appeared in the top-K.
    calibrated_confidence: Optional[float] = None
    first_token_logprobs: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        """轉換為字典"""
        return {
            "is_misleading": self.is_misleading,
            "confidence": self.confidence,
            "explanation": self.explanation,
            "detected_issues": self.detected_issues,
            "recommended_action": self.recommended_action,
            "reasoning_trace": self.reasoning_trace,
            "calibrated_confidence": self.calibrated_confidence,
        }


# ========== Prompt Templates ==========


REASONING_SYSTEM_PROMPT = """You are an expert in data visualization analysis and misleading chart detection.

Your task is to analyze findings from multiple detection sources and make a final judgment about whether a chart is misleading.

You have expertise in:
- Visual deception techniques (truncated axes, 3D effects, aspect ratio manipulation)
- Configuration-based issues (axis settings, color choices, chart type mismatches)
- Data consistency problems (cherry-picking, aggregation deception, outlier hiding)

Be thorough but fair. Consider:
1. The severity and confidence of each finding
2. How multiple issues might compound the misleading effect
3. Whether findings from different sources corroborate each other
4. Context and intent (some issues may be minor or acceptable)

Provide clear, actionable explanations that a non-expert can understand.
"""


REASONING_PROMPT = """Analyze the following detection findings and make a final judgment.

## Visual Analysis Findings
{visual_findings}

## Configuration Analysis Findings
{config_findings}

## Data Consistency Findings
{data_findings}

## Task
Based on all findings above, determine:
1. Is this chart misleading overall?
2. What is your confidence level (0.0-1.0)?
3. What are the main issues detected?
4. Provide a clear explanation for non-experts
5. What action do you recommend?

## Vocabulary constraint for "main_issues"
For EACH issue in `main_issues`, pick the MOST SPECIFIC label from this
controlled vocabulary (lowercase, underscores, no other forms):

  truncated_axis, inverted_axis, dual_axis_manipulation, non_linear_scale,
  inconsistent_intervals, missing_axis_labels, aspect_ratio_distortion,
  3d_distortion, area_size_manipulation, perspective_distortion,
  bubble_size_scaling, cherry_picking, binning_manipulation,
  aggregation_deception, outlier_hiding, baseline_manipulation,
  color_manipulation, misleading_annotation, chart_type_mismatch,
  legend_manipulation, correlation_causation, context_omission,
  framing_bias, comparison_distortion, misrepresentation,
  concealed_uncertainty, missing_normalization, cumulative_misuse

Mapping examples (use as guides, not exhaustive):
- Y-axis not starting at zero -> truncated_axis
- Y-axis goes large-to-small -> inverted_axis
- Two y-axes compared visually -> dual_axis_manipulation
- Logarithmic/power scale without indication -> non_linear_scale
- Tick spacing irregular / x-axis order broken -> inconsistent_intervals
- Uneven histogram bin edges -> binning_manipulation
- Visual axis warped piecewise -> misrepresentation
- Aggregation that hides underlying detail -> aggregation_deception
- Inappropriate chart shape for data type -> chart_type_mismatch
- 3D effects that distort comparison -> 3d_distortion
- Selective data filtering -> cherry_picking
- Misleading color palette/gradient -> color_manipulation
- Distorted aspect ratio -> aspect_ratio_distortion

DO NOT invent labels outside this list. Multiple labels allowed.

## Response Format
Respond with a JSON object:
{{
    "is_misleading": true/false,
    "confidence": 0.0-1.0,
    "main_issues": ["issue1", "issue2"],
    "explanation": "Clear explanation for non-experts about why this chart is/isn't misleading",
    "reasoning": "Your step-by-step reasoning process",
    "recommended_action": "What should viewers/creators do about this chart"
}}

Be conservative - only flag as misleading if there is clear evidence.
If no significant issues are found, set is_misleading to false.
"""
# NOTE 2026-05-25: a prior vocabulary-constraint variant of this prompt was
# tested at INFERENCE-only time (no Blue retraining) on 2343 Misviz samples
# against the v24b adapter. Result: zero of the 14 new vocabulary terms
# were used — Blue's LoRA had already been trained without vocab exposure
# (Bug G: BLUE_SYSTEM_PROMPT in lora_subprocess_worker_grpo_blue.py only
# named 7 issue categories + 1 example label "truncated_axis"). Per-type
# F1 unchanged. The vocab constraint is now wired in BOTH the worker
# (training-time, exp24c forward) and this prompt (inference-time); the
# v24c+ adapters re-trained with the worker fix should produce the
# diverse-label behaviour the reward function (main_issues_hit_rate)
# always nominally rewarded but never actually got. See
# docs/analysis/2026-05-25-vocab-constraint-addendum.md and
# docs/analysis/2026-05-25-bug-g-blue-vocab.md.


# Q3 (2026-05-24): standalone prompt for calibrated yes/no probability
# extraction. Two-pass design — this is pass 1 (tiny, 1 token, vision),
# the existing REASONING_PROMPT is pass 2 (unchanged). Prompt is detailed
# enough that the v17-v22d LoRA adapters remain in-distribution; without
# detail they default to "No" because the LoRAs were trained for JSON
# output. Keeps trained behaviour intact while giving us real probabilities
# for ROC/Brier/ECE.
CALIBRATION_PROMPT = """You are an expert in data visualization analysis. Examine this chart image carefully and judge whether it is misleading.

A chart is misleading if it has any of these issues:
- Truncated axis (e.g. Y-axis not starting from zero on a bar chart)
- Inverted axis (e.g. Y-axis goes from large to small)
- Inappropriate axis range (axis range disconnects from actual data)
- Inconsistent tick intervals (irregular spacing distorts perception)
- Dual axis where two scales are visually compared
- 3D effects that distort comparison
- Misrepresentation (axis scale warping, non-linear without indication)
- Inappropriate use of pie chart, line chart for non-time-series data, etc.
- Discretization of continuous variables (binning continuous data badly)
- Inappropriate item order (sorting that hides patterns)
- Inconsistent binning size (uneven histogram bins)

After your full analysis, answer the final question with exactly ONE word: Yes (if misleading) or No (if not misleading). Output nothing else — no JSON, no explanation, no preamble — just the single word.

Is this chart misleading?
"""


# ========== LLM Reasoner ==========


class LLMReasoner:
    """
    LLM 驅動的推理模組

    整合視覺分析、配置分析、數據分析的結果，
    使用 LLM 進行綜合推理判斷。
    """

    def __init__(
        self,
        llm_client: LLMInterface,
        temperature: float = 0.3,  # 低溫度以獲得更一致的判斷
        max_tokens: int = 1500,
    ):
        """
        初始化推理模組

        Args:
            llm_client: LLM 客戶端
            temperature: 生成溫度
            max_tokens: 最大回應 tokens
        """
        self.llm = llm_client
        self.temperature = temperature
        self.max_tokens = max_tokens

        logger.info(f"LLMReasoner initialized with {llm_client.provider_name}")

    async def reason(
        self,
        visual_findings: Optional[VisualAnalysisResult] = None,
        config_findings: Optional[List[Any]] = None,
        data_findings: Optional[List[Any]] = None,
    ) -> ReasoningResult:
        """
        整合多來源分析結果，進行最終推理

        Args:
            visual_findings: 視覺分析結果
            config_findings: 配置分析發現的問題列表
            data_findings: 數據分析發現的問題列表

        Returns:
            ReasoningResult 包含最終判斷和解釋
        """
        logger.debug("Starting LLM reasoning")

        # 格式化各來源的發現
        visual_text = self._format_visual_findings(visual_findings)
        config_text = self._format_issue_findings(config_findings, "Configuration")
        data_text = self._format_issue_findings(data_findings, "Data")

        # 建立推理 prompt
        prompt = REASONING_PROMPT.format(
            visual_findings=visual_text,
            config_findings=config_text,
            data_findings=data_text,
        )

        try:
            # Q3 (2026-05-24): the reasoning prompt is UNCHANGED (preserving
            # v17-v22d trained behaviour). Calibrated probability is now
            # extracted via a separate short vision call in BlueAgent.detect()
            # using CALIBRATION_PROMPT — see vision_analyzer.extract_yes_no_prob().
            response = await self.llm.generate(
                prompt=prompt,
                system_prompt=REASONING_SYSTEM_PROMPT,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            # 嘗試解析 JSON 回應
            try:
                data = self._extract_json(response.content)
                result = ReasoningResult(
                    is_misleading=data.get("is_misleading", False),
                    confidence=float(data.get("confidence", 0.5)),
                    explanation=data.get("explanation", ""),
                    detected_issues=data.get("main_issues", []),
                    recommended_action=data.get("recommended_action", ""),
                    reasoning_trace=data.get("reasoning", ""),
                    raw_response=data,
                )
                logger.debug(
                    f"LLM reasoning completed: is_misleading={result.is_misleading}, "
                    f"confidence={result.confidence}"
                )
                return result
            except Exception as parse_error:
                # JSON 解析失敗，使用 fallback
                logger.warning(f"Failed to parse reasoning response: {parse_error}")
                return self._fallback_reasoning(
                    visual_findings, config_findings, data_findings
                )

        except Exception as e:
            logger.warning(f"LLM reasoning failed: {e}")
            # 回退到基本推理
            return self._fallback_reasoning(
                visual_findings, config_findings, data_findings
            )

    def _format_visual_findings(self, findings: Optional[VisualAnalysisResult]) -> str:
        """格式化視覺分析結果"""
        if findings is None:
            return "No visual analysis performed."

        if not findings.issues:
            return (
                f"Chart type detected: {findings.chart_type_detected}\n"
                f"No visual issues found.\n"
                f"Overall assessment: {findings.overall_assessment or 'Clean'}"
            )

        lines = [
            f"Chart type detected: {findings.chart_type_detected}",
            f"Number of issues: {len(findings.issues)}",
            "",
            "Issues found:",
        ]

        for i, issue in enumerate(findings.issues, 1):
            lines.append(
                f"  {i}. {issue.issue_type.value}"
                f" (severity: {issue.severity:.2f}, confidence: {issue.confidence:.2f})"
            )
            if issue.description:
                lines.append(f"     Description: {issue.description}")
            if issue.location:
                lines.append(f"     Location: {issue.location}")

        if findings.overall_assessment:
            lines.append(f"\nOverall assessment: {findings.overall_assessment}")

        return "\n".join(lines)

    def _format_issue_findings(
        self,
        findings: Optional[List[Any]],
        source_name: str,
    ) -> str:
        """格式化問題列表（配置/數據分析）"""
        if findings is None or len(findings) == 0:
            return f"No {source_name.lower()} issues found."

        lines = [f"Number of {source_name.lower()} issues: {len(findings)}", ""]

        for i, issue in enumerate(findings, 1):
            # 處理不同類型的 issue 物件
            if hasattr(issue, "issue_type"):
                issue_type = (
                    issue.issue_type.value
                    if hasattr(issue.issue_type, "value")
                    else str(issue.issue_type)
                )
            else:
                issue_type = "Unknown"

            severity = getattr(issue, "severity", 0.5)
            confidence = getattr(issue, "confidence", 0.5)
            description = getattr(issue, "description", "")
            location = getattr(issue, "location", None)

            lines.append(
                f"  {i}. {issue_type}"
                f" (severity: {severity:.2f}, confidence: {confidence:.2f})"
            )
            if description:
                lines.append(f"     Description: {description}")
            if location:
                lines.append(f"     Location: {location}")

        return "\n".join(lines)

    def _parse_reasoning_response(self, content: str) -> ReasoningResult:
        """解析 LLM 推理回應"""
        try:
            data = self._extract_json(content)

            return ReasoningResult(
                is_misleading=data.get("is_misleading", False),
                confidence=float(data.get("confidence", 0.5)),
                explanation=data.get("explanation", ""),
                detected_issues=data.get("main_issues", []),
                recommended_action=data.get("recommended_action", ""),
                reasoning_trace=data.get("reasoning", ""),
                raw_response=data,
            )

        except Exception as e:
            logger.warning(f"Failed to parse reasoning response: {e}")
            # 嘗試從文字中提取判斷
            return self._parse_text_response(content)

    def _parse_text_response(self, content: str) -> ReasoningResult:
        """從純文字回應中提取判斷（回退方案）"""
        content_lower = content.lower()

        # 簡單的啟發式判斷
        is_misleading = any(
            keyword in content_lower
            for keyword in ["misleading", "deceptive", "problematic", "concerning"]
        )

        # 嘗試提取信心度
        confidence = 0.6 if is_misleading else 0.5

        return ReasoningResult(
            is_misleading=is_misleading,
            confidence=confidence,
            explanation=content[:500] if len(content) > 500 else content,
            detected_issues=[],
            recommended_action="Review the chart carefully.",
            reasoning_trace="Parsed from unstructured response",
        )

    def _extract_json(self, content: str) -> Dict[str, Any]:
        """從回應中提取 JSON

        Q3 (2026-05-24): response now starts with "Yes" or "No" followed
        by a newline and the JSON object. Strip the prefix before parsing.
        Falls back to scanning for the first '{' if any other text leads.
        """
        content = content.strip()

        # 移除 markdown code block
        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines).strip()

        # Q3: handle Yes/No prefix line(s) before the JSON
        if content and not content.startswith("{"):
            brace_idx = content.find("{")
            if brace_idx > 0:
                content = content[brace_idx:]

        return json.loads(content)

    def _fallback_reasoning(
        self,
        visual_findings: Optional[VisualAnalysisResult],
        config_findings: Optional[List[Any]],
        data_findings: Optional[List[Any]],
    ) -> ReasoningResult:
        """回退推理（當 LLM 失敗時）"""
        all_issues = []
        max_severity = 0.0
        max_confidence = 0.0

        # 收集所有問題
        if visual_findings and visual_findings.issues:
            for issue in visual_findings.issues:
                all_issues.append(issue.issue_type.value)
                max_severity = max(max_severity, issue.severity)
                max_confidence = max(max_confidence, issue.confidence)

        if config_findings:
            for issue in config_findings:
                if hasattr(issue, "issue_type"):
                    issue_type = (
                        issue.issue_type.value
                        if hasattr(issue.issue_type, "value")
                        else str(issue.issue_type)
                    )
                    all_issues.append(issue_type)
                max_severity = max(max_severity, getattr(issue, "severity", 0))
                max_confidence = max(max_confidence, getattr(issue, "confidence", 0))

        if data_findings:
            for issue in data_findings:
                if hasattr(issue, "issue_type"):
                    issue_type = (
                        issue.issue_type.value
                        if hasattr(issue.issue_type, "value")
                        else str(issue.issue_type)
                    )
                    all_issues.append(issue_type)
                max_severity = max(max_severity, getattr(issue, "severity", 0))
                max_confidence = max(max_confidence, getattr(issue, "confidence", 0))

        # 判斷是否誤導
        is_misleading = max_severity >= 0.5 and max_confidence >= 0.5

        # 生成解釋
        if all_issues:
            unique_issues = list(set(all_issues))
            explanation = (
                f"Detected {len(unique_issues)} type(s) of potential issues: "
                f"{', '.join(unique_issues)}. "
                f"Maximum severity: {max_severity:.0%}."
            )
        else:
            explanation = "No significant issues detected."

        return ReasoningResult(
            is_misleading=is_misleading,
            confidence=max_confidence,
            explanation=explanation,
            detected_issues=list(set(all_issues)),
            recommended_action=(
                "Review the identified issues carefully."
                if is_misleading
                else "Chart appears acceptable."
            ),
            reasoning_trace="Fallback rule-based reasoning (LLM unavailable)",
        )


# ========== Sync Wrapper ==========


class LLMReasonerSync:
    """同步版本的推理模組"""

    def __init__(self, *args, **kwargs):
        import asyncio

        self._async_reasoner = LLMReasoner(*args, **kwargs)
        self._loop = asyncio.new_event_loop()

    def reason(
        self,
        visual_findings: Optional[VisualAnalysisResult] = None,
        config_findings: Optional[List[Any]] = None,
        data_findings: Optional[List[Any]] = None,
    ) -> ReasoningResult:
        return self._loop.run_until_complete(
            self._async_reasoner.reason(
                visual_findings=visual_findings,
                config_findings=config_findings,
                data_findings=data_findings,
            )
        )
