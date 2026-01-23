"""
Blue Agent 多模態融合模組

整合視覺、配置、數據三種分析結果，產出綜合偵測結果。
提供結果融合策略、信心度加權機制、衝突解決機制。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from loguru import logger

from src.data.misleader_types import MisleaderType

# 使用 TYPE_CHECKING 避免循環引用
# 運行時需要的類型通過 Any 或字符串標註處理
if TYPE_CHECKING:
    from .agent import DetectionIssue, DetectionMode, DetectionResult  # noqa: F401
    from .vision_analyzer import VisualAnalysisResult  # noqa: F401


# ========== Enums ==========


class AnalysisSource(Enum):
    """分析來源"""

    VISUAL = "visual"
    CONFIG = "config"
    DATA = "data"


class ConflictType(Enum):
    """衝突類型"""

    NONE = "none"  # 無衝突
    SEVERITY_MISMATCH = "severity_mismatch"  # 嚴重度不一致
    CONTRADICTORY = "contradictory"  # 矛盾結論
    PARTIAL_AGREEMENT = "partial_agreement"  # 部分一致


class ConflictResolutionStrategy(Enum):
    """衝突解決策略"""

    HIGHEST_CONFIDENCE = "highest_confidence"  # 取最高信心度
    WEIGHTED_AVERAGE = "weighted_average"  # 加權平均
    CONSERVATIVE = "conservative"  # 保守策略（傾向標記為誤導）
    LIBERAL = "liberal"  # 寬鬆策略（傾向標記為非誤導）
    MAJORITY_VOTE = "majority_vote"  # 多數決


# ========== Data Structures ==========


@dataclass
class SourceWeight:
    """各分析來源的權重配置"""

    visual: float = 0.35
    config: float = 0.35
    data: float = 0.30

    def __post_init__(self):
        """確保權重總和為 1.0"""
        total = self.visual + self.config + self.data
        if abs(total - 1.0) > 0.001:
            # 正規化
            self.visual /= total
            self.config /= total
            self.data /= total

    def to_dict(self) -> Dict[str, float]:
        return {
            "visual": self.visual,
            "config": self.config,
            "data": self.data,
        }


@dataclass
class ConflictInfo:
    """衝突資訊"""

    conflict_type: ConflictType
    conflicting_sources: List[AnalysisSource] = field(default_factory=list)
    description: str = ""
    resolution_applied: ConflictResolutionStrategy = (
        ConflictResolutionStrategy.HIGHEST_CONFIDENCE
    )
    resolution_explanation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conflict_type": self.conflict_type.value,
            "conflicting_sources": [s.value for s in self.conflicting_sources],
            "description": self.description,
            "resolution_applied": self.resolution_applied.value,
            "resolution_explanation": self.resolution_explanation,
        }


@dataclass
class SourceResult:
    """單一來源的分析結果"""

    source: AnalysisSource
    is_misleading: bool
    confidence: float
    severity: float
    issues: List[Any] = field(default_factory=list)  # List[DetectionIssue]
    raw_result: Optional[Any] = None

    @property
    def issue_count(self) -> int:
        return len(self.issues)


@dataclass
class FusionConfig:
    """融合配置"""

    # 權重配置
    source_weights: SourceWeight = field(default_factory=SourceWeight)

    # 閾值配置
    misleading_threshold: float = 0.5  # 判定為誤導的信心度閾值
    severity_threshold: float = 0.4  # 判定為高嚴重度的閾值

    # 衝突處理
    conflict_resolution_strategy: ConflictResolutionStrategy = (
        ConflictResolutionStrategy.WEIGHTED_AVERAGE
    )
    severity_conflict_threshold: float = 0.3  # 嚴重度差異超過此值視為衝突

    # Critic 評分配置
    critic_score_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "no_misleading": 0.4,  # 無誤導得分
            "low_severity": 0.3,  # 低嚴重度得分
            "high_confidence": 0.2,  # 高信心度得分
            "consistency": 0.1,  # 一致性得分
        }
    )


class _DetectionModeProxy:
    """代理類用於延遲獲取 DetectionMode.COMPREHENSIVE"""

    COMPREHENSIVE = "comprehensive"


@dataclass
class FinalDetectionResult:
    """最終偵測結果"""

    # 核心判斷
    is_misleading: bool
    overall_confidence: float  # 0.0 to 1.0
    severity_score: float  # 0.0 to 1.0

    # 各來源結果
    visual_result: Optional[SourceResult] = None
    config_result: Optional[SourceResult] = None
    data_result: Optional[SourceResult] = None

    # 融合後的問題列表
    issues: List[Any] = field(default_factory=list)  # List[DetectionIssue]

    # 衝突資訊
    conflict_info: Optional[ConflictInfo] = None

    # 人類可讀輸出
    explanation: str = ""
    recommendation: str = ""

    # Critic 評估用（-1.0 到 1.0，正值表示好、負值表示有問題）
    critic_score: float = 0.0

    # 偵測模式（字符串或 DetectionMode enum）
    detection_mode: Any = None  # Will be set to DetectionMode.COMPREHENSIVE

    # 元資料
    fusion_weights_used: Optional[Dict[str, float]] = None
    processing_info: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """設置默認值"""
        if self.detection_mode is None:
            self.detection_mode = _DetectionModeProxy.COMPREHENSIVE

    @property
    def has_conflicts(self) -> bool:
        """是否有衝突"""
        return (
            self.conflict_info is not None
            and self.conflict_info.conflict_type != ConflictType.NONE
        )

    @property
    def num_issues(self) -> int:
        return len(self.issues)

    @property
    def max_severity(self) -> float:
        if not self.issues:
            return 0.0
        return max(issue.severity for issue in self.issues)

    @property
    def source_agreement(self) -> float:
        """來源一致性分數（0-1，1 表示完全一致）"""
        sources = [self.visual_result, self.config_result, self.data_result]
        available = [s for s in sources if s is not None]
        if len(available) <= 1:
            return 1.0

        misleading_votes = sum(1 for s in available if s.is_misleading)
        # 計算一致性：全部同意為 1.0，一半一半為 0.0
        agreement = abs(misleading_votes / len(available) - 0.5) * 2
        return agreement

    def to_dict(self) -> Dict[str, Any]:
        """轉換為字典"""
        return {
            "is_misleading": self.is_misleading,
            "overall_confidence": self.overall_confidence,
            "severity_score": self.severity_score,
            "critic_score": self.critic_score,
            "num_issues": self.num_issues,
            "has_conflicts": self.has_conflicts,
            "source_agreement": self.source_agreement,
            "issues": [
                {
                    "type": issue.issue_type.value,
                    "severity": issue.severity,
                    "confidence": issue.confidence,
                    "location": issue.location,
                    "description": issue.description,
                }
                for issue in self.issues
            ],
            "visual_result": (
                {
                    "is_misleading": self.visual_result.is_misleading,
                    "confidence": self.visual_result.confidence,
                    "severity": self.visual_result.severity,
                    "issue_count": self.visual_result.issue_count,
                }
                if self.visual_result
                else None
            ),
            "config_result": (
                {
                    "is_misleading": self.config_result.is_misleading,
                    "confidence": self.config_result.confidence,
                    "severity": self.config_result.severity,
                    "issue_count": self.config_result.issue_count,
                }
                if self.config_result
                else None
            ),
            "data_result": (
                {
                    "is_misleading": self.data_result.is_misleading,
                    "confidence": self.data_result.confidence,
                    "severity": self.data_result.severity,
                    "issue_count": self.data_result.issue_count,
                }
                if self.data_result
                else None
            ),
            "conflict_info": (
                self.conflict_info.to_dict() if self.conflict_info else None
            ),
            "explanation": self.explanation,
            "recommendation": self.recommendation,
            "detection_mode": (
                self.detection_mode.value
                if hasattr(self.detection_mode, "value")
                else self.detection_mode
            ),
            "fusion_weights_used": self.fusion_weights_used,
        }


# ========== Multi-Modal Fusion Engine ==========


class MultiModalFusionEngine:
    """
    多模態融合引擎

    整合視覺、配置、數據三種分析結果，
    透過加權融合和衝突解決產出最終判斷。
    """

    def __init__(self, config: Optional[FusionConfig] = None):
        """
        初始化融合引擎

        Args:
            config: 融合配置
        """
        self.config = config or FusionConfig()
        logger.info("MultiModalFusionEngine initialized")

    def fuse(
        self,
        visual_result: Optional[Any] = None,  # DetectionResult
        config_result: Optional[Any] = None,  # DetectionResult
        data_result: Optional[Any] = None,  # DetectionResult
        visual_analysis: Optional[Any] = None,  # VisualAnalysisResult
        mode: Any = None,  # DetectionMode
    ) -> FinalDetectionResult:
        """
        融合多來源分析結果

        Args:
            visual_result: 視覺分析結果
            config_result: 配置分析結果
            data_result: 數據分析結果
            visual_analysis: 原始視覺分析結果（用於額外資訊）
            mode: 偵測模式

        Returns:
            FinalDetectionResult 最終偵測結果
        """
        logger.debug("Starting multi-modal fusion")

        # 設置默認 mode
        if mode is None:
            mode = _DetectionModeProxy.COMPREHENSIVE

        # 1. 轉換為統一的 SourceResult 格式
        source_results = self._prepare_source_results(
            visual_result, config_result, data_result
        )

        # 2. 偵測衝突
        conflict_info = self._detect_conflicts(source_results)

        # 3. 計算加權融合結果
        fused_confidence, fused_severity = self._calculate_weighted_fusion(
            source_results, conflict_info
        )

        # 4. 融合問題列表（去重）
        fused_issues = self._merge_issues(source_results)

        # 5. 判斷是否誤導
        is_misleading = self._determine_misleading(
            fused_confidence, fused_severity, fused_issues, source_results
        )

        # 6. 生成解釋
        explanation = self._generate_explanation(
            is_misleading, fused_issues, source_results, conflict_info
        )

        # 7. 生成建議
        recommendation = self._generate_recommendation(
            is_misleading, fused_issues, fused_severity
        )

        # 8. 計算 Critic 評分
        critic_score = self._calculate_critic_score(
            is_misleading, fused_confidence, fused_severity, source_results
        )

        # 構建最終結果
        final_result = FinalDetectionResult(
            is_misleading=is_misleading,
            overall_confidence=fused_confidence,
            severity_score=fused_severity,
            visual_result=source_results.get(AnalysisSource.VISUAL),
            config_result=source_results.get(AnalysisSource.CONFIG),
            data_result=source_results.get(AnalysisSource.DATA),
            issues=fused_issues,
            conflict_info=conflict_info,
            explanation=explanation,
            recommendation=recommendation,
            critic_score=critic_score,
            detection_mode=mode,
            fusion_weights_used=self.config.source_weights.to_dict(),
            processing_info={
                "num_sources": len(source_results),
                "total_issues_before_dedup": sum(
                    len(r.issues) for r in source_results.values()
                ),
                "total_issues_after_dedup": len(fused_issues),
            },
        )

        logger.debug(
            f"Fusion completed: is_misleading={is_misleading}, "
            f"confidence={fused_confidence:.2f}, severity={fused_severity:.2f}"
        )

        return final_result

    def _prepare_source_results(
        self,
        visual_result: Optional[Any],  # DetectionResult
        config_result: Optional[Any],  # DetectionResult
        data_result: Optional[Any],  # DetectionResult
    ) -> Dict[AnalysisSource, SourceResult]:
        """準備各來源結果"""
        results = {}

        if visual_result is not None:
            results[AnalysisSource.VISUAL] = SourceResult(
                source=AnalysisSource.VISUAL,
                is_misleading=visual_result.is_misleading,
                confidence=visual_result.confidence,
                severity=visual_result.max_severity,
                issues=visual_result.issues,
                raw_result=visual_result,
            )

        if config_result is not None:
            results[AnalysisSource.CONFIG] = SourceResult(
                source=AnalysisSource.CONFIG,
                is_misleading=config_result.is_misleading,
                confidence=config_result.confidence,
                severity=config_result.max_severity,
                issues=config_result.issues,
                raw_result=config_result,
            )

        if data_result is not None:
            results[AnalysisSource.DATA] = SourceResult(
                source=AnalysisSource.DATA,
                is_misleading=data_result.is_misleading,
                confidence=data_result.confidence,
                severity=data_result.max_severity,
                issues=data_result.issues,
                raw_result=data_result,
            )

        return results

    def _detect_conflicts(
        self, source_results: Dict[AnalysisSource, SourceResult]
    ) -> ConflictInfo:
        """偵測來源間的衝突"""
        if len(source_results) <= 1:
            return ConflictInfo(conflict_type=ConflictType.NONE)

        sources = list(source_results.values())
        misleading_votes = [s.is_misleading for s in sources]
        severities = [s.severity for s in sources]

        # 檢查是否有矛盾結論
        if len(set(misleading_votes)) > 1:
            # 有不同的誤導判斷
            true_sources = [s.source for s in sources if s.is_misleading]
            false_sources = [s.source for s in sources if not s.is_misleading]

            # 判斷衝突嚴重程度
            max_severity_diff = max(severities) - min(severities)

            if max_severity_diff > self.config.severity_conflict_threshold:
                conflict_type = ConflictType.CONTRADICTORY
                description = (
                    f"Sources disagree: {[s.value for s in true_sources]} "
                    f"indicate misleading, while {[s.value for s in false_sources]} "
                    f"do not. Severity difference: {max_severity_diff:.2f}"
                )
            else:
                conflict_type = ConflictType.PARTIAL_AGREEMENT
                description = (
                    f"Partial agreement: some sources ({[s.value for s in true_sources]}) "
                    f"found issues while others did not."
                )

            # 應用衝突解決策略
            resolution, resolution_explanation = self._resolve_conflict(
                sources, conflict_type
            )

            return ConflictInfo(
                conflict_type=conflict_type,
                conflicting_sources=true_sources + false_sources,
                description=description,
                resolution_applied=resolution,
                resolution_explanation=resolution_explanation,
            )

        # 檢查嚴重度不一致
        if len(severities) >= 2:
            max_severity_diff = max(severities) - min(severities)
            if max_severity_diff > self.config.severity_conflict_threshold:
                return ConflictInfo(
                    conflict_type=ConflictType.SEVERITY_MISMATCH,
                    conflicting_sources=[s.source for s in sources],
                    description=f"Severity estimates differ significantly: {max_severity_diff:.2f}",
                    resolution_applied=self.config.conflict_resolution_strategy,
                    resolution_explanation="Using weighted average to reconcile severity differences.",
                )

        return ConflictInfo(conflict_type=ConflictType.NONE)

    def _resolve_conflict(
        self,
        sources: List[SourceResult],
        conflict_type: ConflictType,
    ) -> Tuple[ConflictResolutionStrategy, str]:
        """解決衝突並返回解決策略和說明"""
        strategy = self.config.conflict_resolution_strategy

        if strategy == ConflictResolutionStrategy.HIGHEST_CONFIDENCE:
            highest = max(sources, key=lambda s: s.confidence)
            return (
                strategy,
                f"Adopted {highest.source.value} analysis result (confidence: {highest.confidence:.2f})",
            )

        elif strategy == ConflictResolutionStrategy.WEIGHTED_AVERAGE:
            return (
                strategy,
                "Combined results using weighted average based on source reliability.",
            )

        elif strategy == ConflictResolutionStrategy.CONSERVATIVE:
            return (
                strategy,
                "Applied conservative approach: flagging as misleading when any source indicates issues.",
            )

        elif strategy == ConflictResolutionStrategy.LIBERAL:
            return (
                strategy,
                "Applied liberal approach: only flagging as misleading when majority agrees.",
            )

        elif strategy == ConflictResolutionStrategy.MAJORITY_VOTE:
            misleading_count = sum(1 for s in sources if s.is_misleading)
            total = len(sources)
            return (
                strategy,
                f"Majority vote: {misleading_count}/{total} sources indicate misleading.",
            )

        return (strategy, "Applied default resolution strategy.")

    def _calculate_weighted_fusion(
        self,
        source_results: Dict[AnalysisSource, SourceResult],
        conflict_info: ConflictInfo,
    ) -> Tuple[float, float]:
        """計算加權融合的信心度和嚴重度"""
        if not source_results:
            return 0.0, 0.0

        weights = self.config.source_weights
        weight_map = {
            AnalysisSource.VISUAL: weights.visual,
            AnalysisSource.CONFIG: weights.config,
            AnalysisSource.DATA: weights.data,
        }

        # 計算可用來源的權重總和
        available_weight = sum(weight_map[source] for source in source_results.keys())

        if available_weight == 0:
            return 0.0, 0.0

        # 正規化權重
        normalized_weights = {
            source: weight_map[source] / available_weight
            for source in source_results.keys()
        }

        # 計算加權信心度
        weighted_confidence = sum(
            result.confidence * normalized_weights[source]
            for source, result in source_results.items()
        )

        # 計算加權嚴重度
        weighted_severity = sum(
            result.severity * normalized_weights[source]
            for source, result in source_results.items()
        )

        # 根據衝突情況調整
        if conflict_info.conflict_type == ConflictType.CONTRADICTORY:
            # 矛盾衝突時降低信心度
            weighted_confidence *= 0.8

        return weighted_confidence, weighted_severity

    def _merge_issues(
        self, source_results: Dict[AnalysisSource, SourceResult]
    ) -> List[Any]:  # List[DetectionIssue]
        """合併並去重問題列表"""
        all_issues: List[Any] = []
        for result in source_results.values():
            all_issues.extend(result.issues)

        # 去重：相同類型的問題保留信心度最高的
        issue_map: Dict[MisleaderType, Any] = {}
        for issue in all_issues:
            key = issue.issue_type
            if key not in issue_map or issue.confidence > issue_map[key].confidence:
                issue_map[key] = issue

        # 按嚴重度排序
        sorted_issues = sorted(
            issue_map.values(), key=lambda x: (-x.severity, -x.confidence)
        )

        return sorted_issues

    def _determine_misleading(
        self,
        fused_confidence: float,
        fused_severity: float,
        issues: List[Any],  # List[DetectionIssue]
        source_results: Dict[AnalysisSource, SourceResult],
    ) -> bool:
        """判斷是否為誤導性視覺化"""
        strategy = self.config.conflict_resolution_strategy

        if strategy == ConflictResolutionStrategy.CONSERVATIVE:
            # 保守策略：任何來源發現問題就標記
            return any(r.is_misleading for r in source_results.values())

        elif strategy == ConflictResolutionStrategy.LIBERAL:
            # 寬鬆策略：多數來源同意才標記
            if len(source_results) == 0:
                return False
            misleading_count = sum(
                1 for r in source_results.values() if r.is_misleading
            )
            return misleading_count > len(source_results) / 2

        elif strategy == ConflictResolutionStrategy.MAJORITY_VOTE:
            # 多數決
            if len(source_results) == 0:
                return False
            misleading_count = sum(
                1 for r in source_results.values() if r.is_misleading
            )
            return misleading_count > len(source_results) / 2

        else:
            # 預設：基於融合信心度和嚴重度
            if fused_confidence >= self.config.misleading_threshold:
                return True
            if fused_severity >= self.config.severity_threshold and len(issues) > 0:
                return True
            return False

    def _generate_explanation(
        self,
        is_misleading: bool,
        issues: List[Any],  # List[DetectionIssue]
        source_results: Dict[AnalysisSource, SourceResult],
        conflict_info: ConflictInfo,
    ) -> str:
        """生成人類可讀的解釋"""
        parts = []

        # 主要判斷
        if is_misleading:
            parts.append("This chart contains misleading elements.")
        else:
            parts.append("This chart appears to be properly designed.")

        # 來源摘要
        source_summary = []
        for source, result in source_results.items():
            status = "found issues" if result.is_misleading else "found no issues"
            source_summary.append(
                f"{source.value.capitalize()} analysis {status} "
                f"(confidence: {result.confidence:.0%})"
            )
        if source_summary:
            parts.append("Analysis summary: " + "; ".join(source_summary) + ".")

        # 問題詳情
        if issues:
            parts.append(f"\nDetected {len(issues)} type(s) of issues:")
            for i, issue in enumerate(issues[:5], 1):  # 最多顯示 5 個
                parts.append(
                    f"  {i}. {issue.issue_type.value}: {issue.description} "
                    f"(severity: {issue.severity:.0%})"
                )
            if len(issues) > 5:
                parts.append(f"  ... and {len(issues) - 5} more issues.")

        # 衝突說明
        if conflict_info.conflict_type != ConflictType.NONE:
            parts.append(f"\nNote: {conflict_info.description}")
            parts.append(f"Resolution: {conflict_info.resolution_explanation}")

        return "\n".join(parts)

    def _generate_recommendation(
        self,
        is_misleading: bool,
        issues: List[Any],  # List[DetectionIssue]
        severity_score: float,
    ) -> str:
        """生成建議"""
        if not is_misleading:
            return "No action required. The chart follows good visualization practices."

        recommendations = []

        if severity_score >= 0.7:
            recommendations.append(
                "CRITICAL: This chart requires significant redesign to avoid misleading viewers."
            )
        elif severity_score >= 0.4:
            recommendations.append(
                "IMPORTANT: Consider revising the chart to address the identified issues."
            )
        else:
            recommendations.append(
                "MINOR: Some improvements could enhance the chart's clarity and accuracy."
            )

        # 根據具體問題類型給出建議
        issue_types = {issue.issue_type for issue in issues}

        if MisleaderType.TRUNCATED_AXIS in issue_types:
            recommendations.append(
                "- Ensure the Y-axis starts from zero for bar charts to show accurate proportions."
            )

        if MisleaderType.THREE_D_DISTORTION in issue_types:
            recommendations.append(
                "- Remove 3D effects that distort perception. Use 2D charts for accurate comparisons."
            )

        if MisleaderType.ASPECT_RATIO_DISTORTION in issue_types:
            recommendations.append(
                "- Adjust the aspect ratio to avoid exaggerating or minimizing trends."
            )

        if MisleaderType.CHERRY_PICKING in issue_types:
            recommendations.append(
                "- Include complete data to provide full context and avoid selective presentation."
            )

        if MisleaderType.COLOR_MANIPULATION in issue_types:
            recommendations.append(
                "- Use neutral color schemes that don't imply unintended meanings."
            )

        if MisleaderType.MISSING_AXIS_LABELS in issue_types:
            recommendations.append(
                "- Add clear labels to all axes for better readability."
            )

        return "\n".join(recommendations)

    def _calculate_critic_score(
        self,
        is_misleading: bool,
        confidence: float,
        severity: float,
        source_results: Dict[AnalysisSource, SourceResult],
    ) -> float:
        """
        計算 Critic 評分（用於 Generator 訓練）

        評分範圍：-1.0 到 1.0
        - 正值：好的視覺化
        - 負值：有問題的視覺化
        """
        weights = self.config.critic_score_weights

        # 1. 無誤導得分（如果無誤導得正分）
        no_misleading_score = 1.0 if not is_misleading else -1.0

        # 2. 低嚴重度得分（嚴重度越低越好）
        low_severity_score = 1.0 - 2.0 * severity  # 0 -> 1.0, 1 -> -1.0

        # 3. 高信心度得分（信心度越高判斷越可靠）
        # 如果無誤導，高信心度是正面的；如果有誤導，高信心度表示問題明確
        if is_misleading:
            high_confidence_score = -confidence  # 問題越明確，扣分越多
        else:
            high_confidence_score = confidence  # 確定無問題，加分

        # 4. 一致性得分（來源一致性）
        sources = list(source_results.values())
        if len(sources) > 1:
            agreements = sum(1 for s in sources if s.is_misleading == is_misleading)
            consistency_score = (agreements / len(sources)) * 2 - 1
        else:
            consistency_score = 0.0

        # 加權計算
        critic_score = (
            weights["no_misleading"] * no_misleading_score
            + weights["low_severity"] * low_severity_score
            + weights["high_confidence"] * high_confidence_score
            + weights["consistency"] * consistency_score
        )

        # 確保在 [-1, 1] 範圍內
        return max(-1.0, min(1.0, critic_score))


# ========== Convenience Functions ==========


def create_fusion_engine(
    visual_weight: float = 0.35,
    config_weight: float = 0.35,
    data_weight: float = 0.30,
    misleading_threshold: float = 0.5,
    conflict_strategy: ConflictResolutionStrategy = ConflictResolutionStrategy.WEIGHTED_AVERAGE,
) -> MultiModalFusionEngine:
    """
    建立融合引擎的便捷函數

    Args:
        visual_weight: 視覺分析權重
        config_weight: 配置分析權重
        data_weight: 數據分析權重
        misleading_threshold: 誤導判定閾值
        conflict_strategy: 衝突解決策略

    Returns:
        MultiModalFusionEngine 實例
    """
    config = FusionConfig(
        source_weights=SourceWeight(
            visual=visual_weight,
            config=config_weight,
            data=data_weight,
        ),
        misleading_threshold=misleading_threshold,
        conflict_resolution_strategy=conflict_strategy,
    )
    return MultiModalFusionEngine(config)
