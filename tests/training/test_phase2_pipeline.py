"""
Unit tests for Phase2Pipeline and supporting helpers.

All tests run without GPU, vLLM, or real Blue checkpoints.
RewardCalculator is used as-is (pure Python, no external deps).
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.training.phase2_pipeline import (
    MockBlueAgent,
    MockGeneratorAgent,
    Phase2Config,
    Phase2Pipeline,
    Phase2Result,
    _make_mock_critique,
    _make_mock_generator_result,
    _parse_dataset_record,
)
from src.training.reward import RewardCalculator

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_CSV = "category,value\nA,10\nB,20\nC,15"

SAMPLE_RECORD = {
    "id": "ds_smoke_001",
    "domain": "business",
    "data": SAMPLE_CSV,
    "requirement": "Compare revenue by category",
}


def _make_smoke_config(**overrides) -> Phase2Config:
    cfg = Phase2Config(
        blue_checkpoint_path="",
        blue_adapter_name="blue-v5",
        output_dir=Path("outputs/phase2_test"),
        smoke_test=True,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def _make_mock_pipeline(use_mock_critic: bool = True) -> Phase2Pipeline:
    """Build a pipeline with mock generator + optional mock critic."""
    config = _make_smoke_config()
    reward_calc = RewardCalculator()
    generator = MockGeneratorAgent()
    critic = MockBlueAgent() if use_mock_critic else None
    return Phase2Pipeline(
        generator=generator,
        reward_calc=reward_calc,
        config=config,
        critic=critic,
    )


# ---------------------------------------------------------------------------
# _parse_dataset_record
# ---------------------------------------------------------------------------


def test_parse_dataset_record_basic():
    df, req, ds_id, domain = _parse_dataset_record(SAMPLE_RECORD)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert req == "Compare revenue by category"
    assert ds_id == "ds_smoke_001"
    assert domain == "business"


def test_parse_dataset_record_defaults():
    """Missing fields get safe defaults."""
    record = {"data": "x,y\n1,2\n3,4"}
    df, req, ds_id, domain = _parse_dataset_record(record)
    assert ds_id == "unknown"
    assert domain == "unknown"
    assert req == "Visualize this data"


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------


def test_make_mock_critique_is_good():
    c = _make_mock_critique(is_good=True)
    assert c.is_good is True
    assert c.has_issues is False
    d = c.to_dict()
    assert d["is_good"] is True


def test_make_mock_critique_is_bad():
    c = _make_mock_critique(is_good=False)
    assert c.is_good is False
    assert c.has_issues is True


def test_mock_blue_agent_alternates():
    agent = MockBlueAgent()
    r0 = agent.evaluate(None)
    r1 = agent.evaluate(None)
    r2 = agent.evaluate(None)
    assert r0.is_good is True  # even call
    assert r1.is_good is False  # odd call
    assert r2.is_good is True  # even call


def test_mock_generator_returns_result():
    gen = MockGeneratorAgent()
    import io

    import pandas as pd

    df = pd.read_csv(io.StringIO(SAMPLE_CSV))
    result = gen.generate(df, "test requirement")
    assert hasattr(result, "config")
    assert hasattr(result, "rationale")
    assert hasattr(result, "iterations")


# ---------------------------------------------------------------------------
# Phase2Pipeline.run() — with critic
# ---------------------------------------------------------------------------


def test_pipeline_run_with_critic():
    pipeline = _make_mock_pipeline(use_mock_critic=True)
    result = pipeline.run(SAMPLE_RECORD, use_critic=True)

    assert isinstance(result, Phase2Result)
    assert result.dataset_id == "ds_smoke_001"
    assert result.domain == "business"
    assert result.used_critic is True
    assert 0.0 <= result.rewards["total"] <= 1.0
    assert result.critique is not None


def test_pipeline_run_rewards_in_range():
    pipeline = _make_mock_pipeline(use_mock_critic=True)
    result = pipeline.run(SAMPLE_RECORD, use_critic=True)

    for dim in [
        "no_misleading",
        "chart_type_fit",
        "visual_clarity",
        "data_ink_ratio",
        "aesthetic",
        "accessibility",
    ]:
        val = result.rewards[dim]
        assert 0.0 <= val <= 1.0, f"dim={dim} out of range: {val}"


def test_pipeline_run_without_critic():
    pipeline = _make_mock_pipeline(use_mock_critic=True)
    result = pipeline.run(SAMPLE_RECORD, use_critic=False)

    assert result.used_critic is False
    assert result.critique is None
    assert 0.0 <= result.rewards["total"] <= 1.0


def test_pipeline_run_no_critic_agent():
    """Pipeline with critic=None always produces no_critic result."""
    pipeline = _make_mock_pipeline(use_mock_critic=False)
    result = pipeline.run(SAMPLE_RECORD, use_critic=True)

    # Even though use_critic=True, critic is None so it should be False
    assert result.used_critic is False
    assert result.critique is None


def test_pipeline_result_to_dict():
    pipeline = _make_mock_pipeline()
    result = pipeline.run(SAMPLE_RECORD)
    d = result.to_dict()
    assert "dataset_id" in d
    assert "rewards" in d
    assert "chart_config" in d
    assert "elapsed_sec" in d


def test_pipeline_elapsed_sec_positive():
    pipeline = _make_mock_pipeline()
    result = pipeline.run(SAMPLE_RECORD)
    assert result.elapsed_sec >= 0.0


# ---------------------------------------------------------------------------
# Phase2Pipeline.from_config() — smoke_test=True
# ---------------------------------------------------------------------------


def test_from_config_smoke_test():
    config = _make_smoke_config(smoke_test=True)
    pipeline = Phase2Pipeline.from_config(config)

    assert pipeline.critic is not None  # MockBlueAgent
    result = pipeline.run(SAMPLE_RECORD, use_critic=True)
    assert isinstance(result, Phase2Result)
    assert result.used_critic is True


def test_from_config_smoke_creates_mock_generator():
    config = _make_smoke_config(smoke_test=True)
    pipeline = Phase2Pipeline.from_config(config)
    assert isinstance(pipeline.generator, MockGeneratorAgent)


# ---------------------------------------------------------------------------
# Reward assertion guard
# ---------------------------------------------------------------------------


def test_reward_assertion_guard_triggered():
    """If reward.py returns out-of-range value, pipeline must raise AssertionError."""
    pipeline = _make_mock_pipeline()

    bad_rewards = {
        "no_misleading": 1.5,  # out of range
        "chart_type_fit": 0.5,
        "visual_clarity": 0.5,
        "data_ink_ratio": 0.5,
        "aesthetic": 0.5,
        "accessibility": 0.5,
        "total": 1.0,
    }
    with patch.object(pipeline.reward_calc, "calculate", return_value=bad_rewards):
        with pytest.raises(AssertionError, match="Reward dimension out of"):
            pipeline.run(SAMPLE_RECORD, use_critic=True)


# ---------------------------------------------------------------------------
# Dataset record parsing edge cases
# ---------------------------------------------------------------------------


def test_pipeline_handles_multirow_csv():
    record = {
        "id": "ds_multi",
        "domain": "timeseries",
        "data": "month,users\nJan,100\nFeb,200\nMar,300\nApr,250",
        "requirement": "Show monthly user trend",
    }
    pipeline = _make_mock_pipeline()
    result = pipeline.run(record)
    assert result.dataset_id == "ds_multi"
    assert result.domain == "timeseries"
