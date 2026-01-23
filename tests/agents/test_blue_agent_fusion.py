"""
Blue Agent 多模態融合模組測試

測試結果融合策略、信心度加權機制、衝突解決機制、Critic 評估介面。
"""

import pytest
from PIL import Image

from src.agents.blue_agent import (
    BlueAgent,
    BlueAgentConfig,
    CritiqueResult,
    DetectionIssue,
    DetectionMode,
    DetectionResult,
)
from src.agents.blue_agent.fusion import (
    AnalysisSource,
    ConflictInfo,
    ConflictResolutionStrategy,
    ConflictType,
    FinalDetectionResult,
    FusionConfig,
    MultiModalFusionEngine,
    SourceResult,
    SourceWeight,
    create_fusion_engine,
)
from src.data.misleader_types import MisleaderType

# ========== Fixtures ==========


@pytest.fixture
def sample_visual_result():
    """建立範例視覺分析結果"""
    return DetectionResult(
        is_misleading=True,
        confidence=0.8,
        issues=[
            DetectionIssue(
                issue_type=MisleaderType.TRUNCATED_AXIS,
                severity=0.7,
                confidence=0.8,
                description="Y-axis starts at 50 instead of 0",
                location="y-axis",
            ),
        ],
        detection_mode=DetectionMode.VISUAL_ONLY,
    )


@pytest.fixture
def sample_config_result():
    """建立範例配置分析結果"""
    return DetectionResult(
        is_misleading=True,
        confidence=0.9,
        issues=[
            DetectionIssue(
                issue_type=MisleaderType.TRUNCATED_AXIS,
                severity=0.6,
                confidence=0.9,
                description="Y-axis min_value set to 50",
                location="y-axis",
            ),
            DetectionIssue(
                issue_type=MisleaderType.ASPECT_RATIO_DISTORTION,
                severity=0.4,
                confidence=0.7,
                description="Aspect ratio 0.25 is too narrow",
                location="chart-area",
            ),
        ],
        detection_mode=DetectionMode.CONFIG_AWARE,
    )


@pytest.fixture
def sample_data_result():
    """建立範例數據分析結果"""
    return DetectionResult(
        is_misleading=True,
        confidence=0.85,
        issues=[
            DetectionIssue(
                issue_type=MisleaderType.CHERRY_PICKING,
                severity=0.5,
                confidence=0.75,
                description="Time series has 3 large gaps",
                location="x-axis data",
            ),
        ],
        detection_mode=DetectionMode.COMPREHENSIVE,
    )


@pytest.fixture
def non_misleading_result():
    """建立無問題的分析結果"""
    return DetectionResult(
        is_misleading=False,
        confidence=0.1,
        issues=[],
        detection_mode=DetectionMode.VISUAL_ONLY,
    )


@pytest.fixture
def fusion_engine():
    """建立融合引擎"""
    return MultiModalFusionEngine()


@pytest.fixture
def mock_chart_image():
    """建立 mock 圖表圖片"""
    return Image.new("RGB", (800, 600), color="white")


# ========== SourceWeight Tests ==========


class TestSourceWeight:
    """測試來源權重配置"""

    def test_default_weights(self):
        """測試預設權重"""
        weights = SourceWeight()
        assert weights.visual == 0.35
        assert weights.config == 0.35
        assert weights.data == 0.30
        assert abs(weights.visual + weights.config + weights.data - 1.0) < 0.001

    def test_custom_weights_normalized(self):
        """測試自訂權重自動正規化"""
        weights = SourceWeight(visual=1.0, config=1.0, data=1.0)
        total = weights.visual + weights.config + weights.data
        assert abs(total - 1.0) < 0.001

    def test_to_dict(self):
        """測試轉換為字典"""
        weights = SourceWeight()
        d = weights.to_dict()
        assert "visual" in d
        assert "config" in d
        assert "data" in d


# ========== ConflictInfo Tests ==========


class TestConflictInfo:
    """測試衝突資訊"""

    def test_no_conflict(self):
        """測試無衝突情況"""
        info = ConflictInfo(conflict_type=ConflictType.NONE)
        assert info.conflict_type == ConflictType.NONE
        assert len(info.conflicting_sources) == 0

    def test_contradictory_conflict(self):
        """測試矛盾衝突"""
        info = ConflictInfo(
            conflict_type=ConflictType.CONTRADICTORY,
            conflicting_sources=[AnalysisSource.VISUAL, AnalysisSource.CONFIG],
            description="Sources disagree on misleading status",
            resolution_applied=ConflictResolutionStrategy.WEIGHTED_AVERAGE,
        )
        assert info.conflict_type == ConflictType.CONTRADICTORY
        assert len(info.conflicting_sources) == 2

    def test_to_dict(self):
        """測試轉換為字典"""
        info = ConflictInfo(
            conflict_type=ConflictType.SEVERITY_MISMATCH,
            conflicting_sources=[AnalysisSource.VISUAL],
        )
        d = info.to_dict()
        assert d["conflict_type"] == "severity_mismatch"
        assert "visual" in d["conflicting_sources"]


# ========== FinalDetectionResult Tests ==========


class TestFinalDetectionResult:
    """測試最終偵測結果"""

    def test_basic_creation(self):
        """測試基本建立"""
        result = FinalDetectionResult(
            is_misleading=True,
            overall_confidence=0.8,
            severity_score=0.6,
        )
        assert result.is_misleading is True
        assert result.overall_confidence == 0.8
        assert result.severity_score == 0.6

    def test_has_conflicts_property(self):
        """測試衝突屬性"""
        # 無衝突
        result1 = FinalDetectionResult(
            is_misleading=True,
            overall_confidence=0.8,
            severity_score=0.6,
            conflict_info=ConflictInfo(conflict_type=ConflictType.NONE),
        )
        assert result1.has_conflicts is False

        # 有衝突
        result2 = FinalDetectionResult(
            is_misleading=True,
            overall_confidence=0.8,
            severity_score=0.6,
            conflict_info=ConflictInfo(conflict_type=ConflictType.CONTRADICTORY),
        )
        assert result2.has_conflicts is True

    def test_source_agreement(self):
        """測試來源一致性計算"""
        # 全部同意
        result = FinalDetectionResult(
            is_misleading=True,
            overall_confidence=0.8,
            severity_score=0.6,
            visual_result=SourceResult(
                source=AnalysisSource.VISUAL,
                is_misleading=True,
                confidence=0.8,
                severity=0.6,
            ),
            config_result=SourceResult(
                source=AnalysisSource.CONFIG,
                is_misleading=True,
                confidence=0.9,
                severity=0.5,
            ),
        )
        assert result.source_agreement == 1.0

    def test_to_dict(self):
        """測試轉換為字典"""
        result = FinalDetectionResult(
            is_misleading=True,
            overall_confidence=0.8,
            severity_score=0.6,
            issues=[
                DetectionIssue(
                    issue_type=MisleaderType.TRUNCATED_AXIS,
                    severity=0.7,
                    confidence=0.8,
                    description="Test issue",
                )
            ],
        )
        d = result.to_dict()
        assert d["is_misleading"] is True
        assert d["overall_confidence"] == 0.8
        assert len(d["issues"]) == 1


# ========== MultiModalFusionEngine Tests ==========


class TestMultiModalFusionEngine:
    """測試多模態融合引擎"""

    def test_initialization(self, fusion_engine):
        """測試初始化"""
        assert fusion_engine is not None
        assert fusion_engine.config is not None

    def test_fuse_single_source(self, fusion_engine, sample_visual_result):
        """測試單一來源融合"""
        result = fusion_engine.fuse(visual_result=sample_visual_result)

        assert result.is_misleading is True
        assert result.visual_result is not None
        assert result.config_result is None
        assert result.data_result is None

    def test_fuse_multiple_sources(
        self,
        fusion_engine,
        sample_visual_result,
        sample_config_result,
        sample_data_result,
    ):
        """測試多來源融合"""
        result = fusion_engine.fuse(
            visual_result=sample_visual_result,
            config_result=sample_config_result,
            data_result=sample_data_result,
        )

        assert result.is_misleading is True
        assert result.visual_result is not None
        assert result.config_result is not None
        assert result.data_result is not None
        assert result.overall_confidence > 0

    def test_fuse_with_conflict(
        self, fusion_engine, sample_visual_result, non_misleading_result
    ):
        """測試有衝突的融合"""
        result = fusion_engine.fuse(
            visual_result=sample_visual_result,
            config_result=non_misleading_result,
        )

        # 應該偵測到衝突
        assert result.conflict_info is not None
        assert result.conflict_info.conflict_type in [
            ConflictType.CONTRADICTORY,
            ConflictType.PARTIAL_AGREEMENT,
        ]

    def test_issue_deduplication(
        self, fusion_engine, sample_visual_result, sample_config_result
    ):
        """測試問題去重"""
        result = fusion_engine.fuse(
            visual_result=sample_visual_result,
            config_result=sample_config_result,
        )

        # TRUNCATED_AXIS 出現在兩個來源，應該只保留一個（信心度較高的）
        truncated_issues = [
            i for i in result.issues if i.issue_type == MisleaderType.TRUNCATED_AXIS
        ]
        assert len(truncated_issues) == 1
        # 應該保留 config_result 的版本（confidence 0.9 > 0.8）
        assert truncated_issues[0].confidence == 0.9

    def test_weighted_fusion_calculation(self, fusion_engine):
        """測試加權融合計算"""
        visual = DetectionResult(
            is_misleading=True,
            confidence=0.6,
            issues=[
                DetectionIssue(
                    issue_type=MisleaderType.TRUNCATED_AXIS,
                    severity=0.5,
                    confidence=0.6,
                )
            ],
        )
        config = DetectionResult(
            is_misleading=True,
            confidence=0.8,
            issues=[
                DetectionIssue(
                    issue_type=MisleaderType.TRUNCATED_AXIS,
                    severity=0.7,
                    confidence=0.8,
                )
            ],
        )

        result = fusion_engine.fuse(visual_result=visual, config_result=config)

        # 加權後的信心度應該在兩者之間
        assert 0.6 < result.overall_confidence < 0.8

    def test_critic_score_calculation(self, fusion_engine, sample_visual_result):
        """測試 Critic 評分計算"""
        result = fusion_engine.fuse(visual_result=sample_visual_result)

        # 有誤導的圖表應該得到負分
        assert result.critic_score < 0

    def test_critic_score_for_good_chart(self, fusion_engine, non_misleading_result):
        """測試無誤導圖表的 Critic 評分"""
        result = fusion_engine.fuse(visual_result=non_misleading_result)

        # 無誤導的圖表應該得到正分
        assert result.critic_score > 0

    def test_explanation_generation(
        self, fusion_engine, sample_visual_result, sample_config_result
    ):
        """測試解釋生成"""
        result = fusion_engine.fuse(
            visual_result=sample_visual_result,
            config_result=sample_config_result,
        )

        assert result.explanation != ""
        assert "misleading" in result.explanation.lower()

    def test_recommendation_generation(self, fusion_engine, sample_visual_result):
        """測試建議生成"""
        result = fusion_engine.fuse(visual_result=sample_visual_result)

        assert result.recommendation != ""
        # 應該包含針對 truncated axis 的建議
        assert (
            "axis" in result.recommendation.lower()
            or "zero" in result.recommendation.lower()
        )


# ========== Conflict Resolution Tests ==========


class TestConflictResolution:
    """測試衝突解決機制"""

    def test_conservative_strategy(self):
        """測試保守策略"""
        config = FusionConfig(
            conflict_resolution_strategy=ConflictResolutionStrategy.CONSERVATIVE
        )
        engine = MultiModalFusionEngine(config)

        # 一個來源有問題，一個沒問題
        visual = DetectionResult(is_misleading=True, confidence=0.6, issues=[])
        config_result = DetectionResult(is_misleading=False, confidence=0.4, issues=[])

        result = engine.fuse(visual_result=visual, config_result=config_result)

        # 保守策略應該標記為誤導（任一來源有問題就標記）
        assert result.is_misleading is True

    def test_liberal_strategy(self):
        """測試寬鬆策略"""
        config = FusionConfig(
            conflict_resolution_strategy=ConflictResolutionStrategy.LIBERAL
        )
        engine = MultiModalFusionEngine(config)

        # 一個來源有問題，兩個沒問題
        visual = DetectionResult(is_misleading=True, confidence=0.6, issues=[])
        config_result = DetectionResult(is_misleading=False, confidence=0.4, issues=[])
        data = DetectionResult(is_misleading=False, confidence=0.5, issues=[])

        result = engine.fuse(
            visual_result=visual, config_result=config_result, data_result=data
        )

        # 寬鬆策略應該標記為非誤導（多數來源同意才標記）
        assert result.is_misleading is False

    def test_majority_vote_strategy(self):
        """測試多數決策略"""
        config = FusionConfig(
            conflict_resolution_strategy=ConflictResolutionStrategy.MAJORITY_VOTE
        )
        engine = MultiModalFusionEngine(config)

        # 兩個來源有問題，一個沒問題
        visual = DetectionResult(is_misleading=True, confidence=0.6, issues=[])
        config_result = DetectionResult(is_misleading=True, confidence=0.7, issues=[])
        data = DetectionResult(is_misleading=False, confidence=0.5, issues=[])

        result = engine.fuse(
            visual_result=visual, config_result=config_result, data_result=data
        )

        # 多數決應該標記為誤導（2 > 1）
        assert result.is_misleading is True

    def test_highest_confidence_strategy(self):
        """測試最高信心度策略"""
        config = FusionConfig(
            conflict_resolution_strategy=ConflictResolutionStrategy.HIGHEST_CONFIDENCE
        )
        engine = MultiModalFusionEngine(config)

        visual = DetectionResult(is_misleading=False, confidence=0.9, issues=[])
        config_result = DetectionResult(is_misleading=True, confidence=0.6, issues=[])

        result = engine.fuse(visual_result=visual, config_result=config_result)

        # 應該記錄使用最高信心度策略
        assert result.conflict_info is not None


# ========== create_fusion_engine Tests ==========


class TestCreateFusionEngine:
    """測試便捷建立函數"""

    def test_default_creation(self):
        """測試預設建立"""
        engine = create_fusion_engine()
        assert engine is not None
        assert engine.config.source_weights.visual == 0.35

    def test_custom_weights(self):
        """測試自訂權重"""
        engine = create_fusion_engine(
            visual_weight=0.5,
            config_weight=0.3,
            data_weight=0.2,
        )
        weights = engine.config.source_weights
        assert abs(weights.visual - 0.5) < 0.01
        assert abs(weights.config - 0.3) < 0.01
        assert abs(weights.data - 0.2) < 0.01

    def test_custom_threshold(self):
        """測試自訂閾值"""
        engine = create_fusion_engine(misleading_threshold=0.7)
        assert engine.config.misleading_threshold == 0.7

    def test_custom_strategy(self):
        """測試自訂策略"""
        engine = create_fusion_engine(
            conflict_strategy=ConflictResolutionStrategy.CONSERVATIVE
        )
        assert (
            engine.config.conflict_resolution_strategy
            == ConflictResolutionStrategy.CONSERVATIVE
        )


# ========== BlueAgent Integration Tests ==========


class TestBlueAgentFusionIntegration:
    """測試 BlueAgent 融合整合"""

    def test_config_fusion_settings(self):
        """測試配置中的融合設定"""
        config = BlueAgentConfig(
            enable_fusion=True,
            fusion_visual_weight=0.4,
            fusion_config_weight=0.4,
            fusion_data_weight=0.2,
        )
        assert config.enable_fusion is True
        assert config.fusion_visual_weight == 0.4

    def test_agent_has_fusion_engine(self):
        """測試 Agent 有融合引擎"""
        config = BlueAgentConfig(enable_fusion=True)
        agent = BlueAgent(config=config)
        assert agent.fusion_engine is not None

    def test_agent_fusion_disabled(self):
        """測試停用融合"""
        config = BlueAgentConfig(enable_fusion=False)
        agent = BlueAgent(config=config)
        assert agent._fusion_engine is None


# ========== CritiqueResult Tests ==========


class TestCritiqueResult:
    """測試 Critic 評估結果"""

    def test_basic_creation(self):
        """測試基本建立"""
        result = CritiqueResult(
            is_good=True,
            has_issues=False,
            issues=[],
            feedback="Chart is well designed",
            score=0.9,
        )
        assert result.is_good is True
        assert result.score == 0.9

    def test_extended_fields(self):
        """測試擴展欄位"""
        result = CritiqueResult(
            is_good=False,
            has_issues=True,
            issues=[
                DetectionIssue(
                    issue_type=MisleaderType.TRUNCATED_AXIS,
                    severity=0.7,
                    confidence=0.8,
                )
            ],
            feedback="Chart has misleading elements",
            score=0.3,
            severity_score=0.7,
            critic_score=-0.5,
            recommendation="Fix the axis",
            issue_types=["truncated_axis"],
        )
        assert result.severity_score == 0.7
        assert result.critic_score == -0.5
        assert "truncated_axis" in result.issue_types

    def test_to_dict(self):
        """測試轉換為字典"""
        result = CritiqueResult(
            is_good=True,
            has_issues=False,
            issues=[],
            feedback="Good",
            score=0.9,
            critic_score=0.8,
        )
        d = result.to_dict()
        assert d["is_good"] is True
        assert d["critic_score"] == 0.8
        assert "issues" in d

    def test_get_reward_signal(self):
        """測試獲取獎勵信號"""
        result = CritiqueResult(
            is_good=False,
            has_issues=True,
            issues=[],
            feedback="Bad",
            score=0.3,
            critic_score=-0.6,
        )
        assert result.get_reward_signal() == -0.6


# ========== Edge Cases ==========


class TestEdgeCases:
    """測試邊界案例"""

    def test_empty_fusion(self):
        """測試空融合"""
        engine = MultiModalFusionEngine()
        result = engine.fuse()

        assert result.is_misleading is False
        assert result.overall_confidence == 0.0
        assert len(result.issues) == 0

    def test_all_sources_agree_no_issues(self):
        """測試所有來源都無問題"""
        engine = MultiModalFusionEngine()
        no_issue = DetectionResult(is_misleading=False, confidence=0.1, issues=[])

        result = engine.fuse(
            visual_result=no_issue,
            config_result=no_issue,
            data_result=no_issue,
        )

        assert result.is_misleading is False
        assert result.source_agreement == 1.0
        assert result.critic_score > 0

    def test_extreme_severity(self):
        """測試極端嚴重度"""
        engine = MultiModalFusionEngine()
        high_severity = DetectionResult(
            is_misleading=True,
            confidence=0.99,
            issues=[
                DetectionIssue(
                    issue_type=MisleaderType.TRUNCATED_AXIS,
                    severity=0.99,
                    confidence=0.99,
                )
            ],
        )

        result = engine.fuse(visual_result=high_severity)

        assert result.is_misleading is True
        assert result.severity_score > 0.9
        assert result.critic_score < -0.5

    def test_many_issues(self):
        """測試多個問題"""
        engine = MultiModalFusionEngine()
        many_issues = DetectionResult(
            is_misleading=True,
            confidence=0.9,
            issues=[
                DetectionIssue(
                    issue_type=MisleaderType.TRUNCATED_AXIS,
                    severity=0.7,
                    confidence=0.8,
                ),
                DetectionIssue(
                    issue_type=MisleaderType.THREE_D_DISTORTION,
                    severity=0.6,
                    confidence=0.7,
                ),
                DetectionIssue(
                    issue_type=MisleaderType.COLOR_MANIPULATION,
                    severity=0.5,
                    confidence=0.6,
                ),
                DetectionIssue(
                    issue_type=MisleaderType.CHERRY_PICKING,
                    severity=0.4,
                    confidence=0.5,
                ),
            ],
        )

        result = engine.fuse(visual_result=many_issues)

        assert len(result.issues) == 4
        # 問題應該按嚴重度排序
        assert result.issues[0].severity >= result.issues[-1].severity
