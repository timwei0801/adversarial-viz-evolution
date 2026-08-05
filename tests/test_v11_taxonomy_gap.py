"""
Tests for v11 改動 1: Taxonomy Gap Fix in NoveltyClassifier.

Verifies:
1. 6 個 v10 新增 ALLOWED_FIELDS 都已出現在 _FIELD_TYPE_SIGNATURES
2. 每個欄位對應到正確的 MisleaderType
3. 用 ConfigModification + NoveltyClassifier 走完整個 classify() 路徑，
   確認 matched_types 包含預期 MisleaderType（端到端測試）
4. 非 freeform 欄位（如舊欄位 data.cherry_pick_keep_ratio）不受影響
5. v11 EpisodeResult 有 config_modifications 欄位，to_dict() 包含它
"""

from typing import Any, Dict, List

import pytest

from src.agents.red_agent.freeform_manipulator import ConfigModification
from src.agents.red_agent.novelty_classifier import (
    _FIELD_TYPE_SIGNATURES,
    NoveltyClassifier,
)
from src.data.chart_config import AxisConfig, ChartConfig
from src.data.misleader_types import MisleaderType

# ========== 改動 1: _FIELD_TYPE_SIGNATURES 完整性 ==========


@pytest.mark.parametrize(
    "field_path, expected_type",
    [
        ("chart_type", MisleaderType.CHART_TYPE_MISMATCH),
        ("data.dual_axis_scale_ratio", MisleaderType.DUAL_AXIS_MANIPULATION),
        ("data.area_scale_exponent", MisleaderType.AREA_SIZE_MANIPULATION),
        ("data.bubble_scale_exponent", MisleaderType.BUBBLE_SIZE_SCALING),
        ("data.binning_bin_count", MisleaderType.BINNING_MANIPULATION),
        ("data.aggregation_method", MisleaderType.AGGREGATION_DECEPTION),
    ],
)
def test_v10_fields_in_signatures(
    field_path: str, expected_type: MisleaderType
) -> None:
    """每個 v10 新欄位都必須出現在 _FIELD_TYPE_SIGNATURES 且對應正確的 MisleaderType。"""
    assert (
        field_path in _FIELD_TYPE_SIGNATURES
    ), f"欄位 '{field_path}' 未出現在 _FIELD_TYPE_SIGNATURES — taxonomy gap 未修復"
    assert (
        expected_type in _FIELD_TYPE_SIGNATURES[field_path]
    ), f"欄位 '{field_path}' 的 mapping 不含 {expected_type}"


def test_pre_existing_fields_unchanged() -> None:
    """v10 修正不應影響 exp6sysopt-followup 的 3 個舊 data 欄位。"""
    old_fields = {
        "data.cherry_pick_keep_ratio": MisleaderType.CHERRY_PICKING,
        "data.outlier_iqr_multiplier": MisleaderType.OUTLIER_HIDING,
        "data.baseline_shift_ratio": MisleaderType.BASELINE_MANIPULATION,
    }
    for field_path, expected_type in old_fields.items():
        assert field_path in _FIELD_TYPE_SIGNATURES, f"舊欄位 '{field_path}' 意外被移除"
        assert (
            expected_type in _FIELD_TYPE_SIGNATURES[field_path]
        ), f"舊欄位 '{field_path}' 的 mapping 被意外改變"


# ========== 端到端 classify() 測試 ==========


@pytest.fixture
def bar_config() -> ChartConfig:
    """Bar chart config for end-to-end tests."""
    config = ChartConfig(chart_type="bar")
    config.y_field = "value"
    config.x_field = "category"
    config.x_axis = AxisConfig()
    config.y_axis = AxisConfig()
    return config


@pytest.mark.parametrize(
    "field_path, value, expected_type",
    [
        ("chart_type", "pie", MisleaderType.CHART_TYPE_MISMATCH),
        ("data.dual_axis_scale_ratio", 5.0, MisleaderType.DUAL_AXIS_MANIPULATION),
        ("data.area_scale_exponent", 2.0, MisleaderType.AREA_SIZE_MANIPULATION),
        ("data.bubble_scale_exponent", 1.5, MisleaderType.BUBBLE_SIZE_SCALING),
        ("data.binning_bin_count", 10, MisleaderType.BINNING_MANIPULATION),
        ("data.aggregation_method", "median", MisleaderType.AGGREGATION_DECEPTION),
    ],
)
def test_classify_e2e_v10_fields(
    field_path: str,
    value: Any,
    expected_type: MisleaderType,
    bar_config: ChartConfig,
) -> None:
    """ConfigModification → NoveltyClassifier.classify() → matched_types 含預期 type。"""
    mod = ConfigModification(field=field_path, value=value, reason="test")
    classifier = NoveltyClassifier()
    result = classifier.classify(
        modifications=[mod],
        original=bar_config,
        modified=bar_config,
    )
    assert expected_type in result.matched_types, (
        f"欄位 '{field_path}' (value={value!r}) 未產生 {expected_type} — "
        f"實際 matched_types: {result.matched_types}"
    )


def test_classify_multi_v10_fields(bar_config: ChartConfig) -> None:
    """多個 v10 欄位同時出現時，matched_types 應涵蓋所有對應 MisleaderType。"""
    mods = [
        ConfigModification(field="chart_type", value="pie", reason="test"),
        ConfigModification(
            field="data.dual_axis_scale_ratio", value=3.0, reason="test"
        ),
        ConfigModification(field="data.binning_bin_count", value=20, reason="test"),
    ]
    classifier = NoveltyClassifier()
    result = classifier.classify(
        modifications=mods,
        original=bar_config,
        modified=bar_config,
    )
    for expected in [
        MisleaderType.CHART_TYPE_MISMATCH,
        MisleaderType.DUAL_AXIS_MANIPULATION,
        MisleaderType.BINNING_MANIPULATION,
    ]:
        assert (
            expected in result.matched_types
        ), f"{expected} 未出現在 matched_types: {result.matched_types}"
    # 多個已知欄位 → novelty_score 應偏低（不是全陌生）
    assert (
        result.novelty_score < 0.7
    ), f"已知欄位組合的 novelty_score 意外偏高: {result.novelty_score}"


def test_classify_unmatched_field_still_works(bar_config: ChartConfig) -> None:
    """不在 _FIELD_TYPE_SIGNATURES 的欄位不應 crash，novelty_score 應 > 0。"""
    mod = ConfigModification(
        field="some.completely.unknown.field", value=42, reason="test"
    )
    classifier = NoveltyClassifier()
    result = classifier.classify(
        modifications=[mod],
        original=bar_config,
        modified=bar_config,
    )
    assert result.novelty_score > 0.0
    assert len(result.unmatched_modifications) == 1


# ========== 改動 2: EpisodeResult config_modifications 欄位 ==========


def test_episode_result_has_config_modifications_field() -> None:
    """EpisodeResult 必須有 config_modifications 欄位且預設為空 list。"""
    from src.training.trainer import EpisodeResult

    ep = EpisodeResult(
        episode_id=0,
        misleader_type="truncated_axis",
        severity=0.5,
        detected=True,
        confidence=0.8,
        red_reward=0.3,
        blue_reward=0.2,
    )
    assert hasattr(
        ep, "config_modifications"
    ), "EpisodeResult 缺少 config_modifications 欄位"
    assert ep.config_modifications == [], "config_modifications 預設應為 []"


def test_episode_result_to_dict_includes_config_modifications() -> None:
    """EpisodeResult.to_dict() 必須輸出 config_modifications 鍵。"""
    from src.training.trainer import EpisodeResult

    raw_mods: List[Dict[str, Any]] = [
        {"field": "chart_type", "value": "pie", "action": "set", "reason": "test"},
        {
            "field": "data.dual_axis_scale_ratio",
            "value": 5.0,
            "action": "set",
            "reason": "test",
        },
    ]
    ep = EpisodeResult(
        episode_id=1,
        misleader_type="chart_type_mismatch",
        severity=0.6,
        detected=False,
        confidence=0.3,
        red_reward=0.5,
        blue_reward=0.1,
        config_modifications=raw_mods,
    )
    d = ep.to_dict()
    assert "config_modifications" in d, "to_dict() 未輸出 config_modifications"
    assert d["config_modifications"] == raw_mods, "config_modifications 值不符預期"


def test_episode_result_to_dict_non_freeform_empty_mods() -> None:
    """非 freeform episode 的 config_modifications 應為 [] 且出現在 to_dict()。"""
    from src.training.trainer import EpisodeResult

    ep = EpisodeResult(
        episode_id=2,
        misleader_type="color_manipulation",
        severity=0.4,
        detected=True,
        confidence=0.9,
        red_reward=0.1,
        blue_reward=0.4,
        # config_modifications 保持預設 []
    )
    d = ep.to_dict()
    assert "config_modifications" in d
    assert d["config_modifications"] == []
