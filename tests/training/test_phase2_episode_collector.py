"""
Unit tests for Phase2EpisodeCollector.

Covers α and γ modes, EpisodeCollectorProtocol, and ChatML output.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.training.phase2_episode_collector import (
    AlphaEpisode,
    GammaEpisode,
    Phase2EpisodeCollector,
)
from src.training.phase2_pipeline import (
    MockBlueAgent,
    MockGeneratorAgent,
    Phase2Config,
    Phase2Pipeline,
    Phase2Result,
)
from src.training.reward import RewardCalculator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLE_CSV = "category,value\nA,10\nB,20\nC,15"
SAMPLE_RECORD = {
    "id": "ds_001",
    "domain": "business",
    "data": SAMPLE_CSV,
    "requirement": "Compare revenue by category",
}


def _make_result(dataset_id: str = "ds_001", used_critic: bool = True,
                 total: float = 0.7) -> Phase2Result:
    rewards = {
        "no_misleading": 1.0 if used_critic else 0.5,
        "chart_type_fit": 0.9,
        "visual_clarity": 0.8,
        "data_ink_ratio": 0.5,
        "aesthetic": 0.6,
        "accessibility": 0.7,
        "total": total,
    }
    return Phase2Result(
        dataset_id=dataset_id,
        domain="business",
        used_critic=used_critic,
        chart_config={"chart_type": "bar"},
        rationale="Bar chart for categorical comparison.",
        refinement_iterations=1 if used_critic else 0,
        rewards=rewards,
        critique={"is_good": True} if used_critic else None,
        elapsed_sec=0.1,
    )


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------


def test_constructor_alpha(tmp_path):
    c = Phase2EpisodeCollector(mode="alpha", output_dir=tmp_path)
    assert c.mode == "alpha"
    assert c.total_episodes == 0


def test_constructor_gamma(tmp_path):
    c = Phase2EpisodeCollector(mode="gamma", output_dir=tmp_path)
    assert c.mode == "gamma"
    assert c.total_episodes == 0


def test_constructor_invalid_mode(tmp_path):
    with pytest.raises(ValueError, match="mode must be"):
        Phase2EpisodeCollector(mode="omega", output_dir=tmp_path)


def test_output_dir_created(tmp_path):
    out = tmp_path / "nested" / "dir"
    Phase2EpisodeCollector(mode="alpha", output_dir=out)
    assert out.exists()


# ---------------------------------------------------------------------------
# α mode: collect_alpha + EpisodeCollectorProtocol
# ---------------------------------------------------------------------------


def test_collect_alpha_increments_count(tmp_path):
    c = Phase2EpisodeCollector(mode="alpha", output_dir=tmp_path)
    for i in range(3):
        ep = AlphaEpisode(
            dataset_id=f"ds_{i:03d}",
            with_critic_result=_make_result(used_critic=True, total=0.8),
            without_critic_result=_make_result(used_critic=False, total=0.5),
            reward_gain=0.3,
        )
        c.collect_alpha(ep)
    assert c.total_episodes == 3


def test_collect_alpha_wrong_mode(tmp_path):
    c = Phase2EpisodeCollector(mode="gamma", output_dir=tmp_path)
    ep = AlphaEpisode(
        dataset_id="ds_001",
        with_critic_result=_make_result(),
        without_critic_result=_make_result(),
        reward_gain=0.1,
    )
    with pytest.raises(RuntimeError, match="collect_alpha.*gamma"):
        c.collect_alpha(ep)


def test_is_ready_for_finetune_false(tmp_path):
    c = Phase2EpisodeCollector(mode="alpha", output_dir=tmp_path, min_episodes=5)
    assert c.is_ready_for_finetune() is False


def test_is_ready_for_finetune_true(tmp_path):
    c = Phase2EpisodeCollector(mode="alpha", output_dir=tmp_path, min_episodes=2)
    for _ in range(2):
        ep = AlphaEpisode(
            dataset_id="ds_001",
            with_critic_result=_make_result(total=0.8),
            without_critic_result=_make_result(total=0.5),
            reward_gain=0.3,
        )
        c.collect_alpha(ep)
    assert c.is_ready_for_finetune() is True


def test_get_alpha_summary_empty(tmp_path):
    c = Phase2EpisodeCollector(mode="alpha", output_dir=tmp_path)
    summary = c.get_alpha_summary()
    assert summary["n_episodes"] == 0
    assert summary["reward_gain_mean"] == 0.0


def test_get_alpha_summary_with_episodes(tmp_path):
    c = Phase2EpisodeCollector(mode="alpha", output_dir=tmp_path)
    gains = [0.1, 0.2, 0.3, -0.1, 0.05]
    for g in gains:
        ep = AlphaEpisode(
            dataset_id="ds_x",
            with_critic_result=_make_result(total=0.5 + g),
            without_critic_result=_make_result(total=0.5),
            reward_gain=g,
        )
        c.collect_alpha(ep)

    summary = c.get_alpha_summary()
    assert summary["n_episodes"] == 5
    assert abs(summary["reward_gain_mean"] - sum(gains) / len(gains)) < 1e-6
    assert 0.0 <= summary["win_rate"] <= 1.0
    assert "total" in summary["per_dimension_delta"]


def test_get_stats_alpha_delegates_to_get_alpha_summary(tmp_path):
    c = Phase2EpisodeCollector(mode="alpha", output_dir=tmp_path)
    stats = c.get_stats()
    assert "n_episodes" in stats


def test_save_jsonl_raises_in_alpha_mode(tmp_path):
    c = Phase2EpisodeCollector(mode="alpha", output_dir=tmp_path)
    with pytest.raises(RuntimeError, match="alpha-mode"):
        c.save_jsonl()


# ---------------------------------------------------------------------------
# γ mode: collect_gamma + build_gamma_episode + save_jsonl
# ---------------------------------------------------------------------------


def _make_candidates(n: int = 3) -> list:
    rewards = [0.4, 0.7, 0.6][:n]
    return [_make_result(dataset_id="ds_001", total=r) for r in rewards]


def test_collect_gamma_increments_count(tmp_path):
    c = Phase2EpisodeCollector(mode="gamma", output_dir=tmp_path)
    candidates = _make_candidates(2)
    ep = c.build_gamma_episode("ds_001", epoch=0, candidates=candidates)
    c.collect_gamma(ep)
    assert c.total_episodes == 1


def test_collect_gamma_wrong_mode(tmp_path):
    c = Phase2EpisodeCollector(mode="alpha", output_dir=tmp_path)
    candidates = _make_candidates(2)
    ep = GammaEpisode(
        dataset_id="ds_001",
        epoch=0,
        candidates=candidates,
        best_idx=1,
        best_reward=0.7,
        messages=[],
    )
    with pytest.raises(RuntimeError, match="collect_gamma.*alpha"):
        c.collect_gamma(ep)


def test_build_gamma_episode_selects_best(tmp_path):
    c = Phase2EpisodeCollector(mode="gamma", output_dir=tmp_path)
    candidates = _make_candidates(3)  # totals: 0.4, 0.7, 0.6
    ep = c.build_gamma_episode("ds_001", epoch=0, candidates=candidates)
    assert ep.best_idx == 1  # index with total=0.7
    assert abs(ep.best_reward - 0.7) < 1e-6


def test_build_gamma_episode_messages_format(tmp_path):
    c = Phase2EpisodeCollector(mode="gamma", output_dir=tmp_path)
    candidates = _make_candidates(2)
    ep = c.build_gamma_episode("ds_001", epoch=0, candidates=candidates)

    assert len(ep.messages) == 3
    roles = [m["role"] for m in ep.messages]
    assert roles == ["system", "user", "assistant"]
    assert len(ep.messages[0]["content"]) > 0  # system prompt not empty
    assert len(ep.messages[2]["content"]) > 0  # assistant has rationale


def test_save_jsonl_gamma(tmp_path):
    c = Phase2EpisodeCollector(mode="gamma", output_dir=tmp_path)
    for i in range(3):
        candidates = _make_candidates(2)
        ep = c.build_gamma_episode(f"ds_{i:03d}", epoch=0, candidates=candidates)
        c.collect_gamma(ep)

    out = tmp_path / "test_gamma.jsonl"
    saved = c.save_jsonl(out)
    assert saved == out
    assert out.exists()

    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    for line in lines:
        record = json.loads(line)
        assert "messages" in record
        assert len(record["messages"]) == 3


def test_save_jsonl_gamma_default_path(tmp_path):
    c = Phase2EpisodeCollector(mode="gamma", output_dir=tmp_path)
    candidates = _make_candidates(2)
    ep = c.build_gamma_episode("ds_001", epoch=0, candidates=candidates)
    c.collect_gamma(ep)

    saved = c.save_jsonl()
    assert saved.name == "gamma_chatml.jsonl"
    assert saved.exists()


def test_get_stats_gamma(tmp_path):
    c = Phase2EpisodeCollector(mode="gamma", output_dir=tmp_path)
    for i in range(3):
        candidates = _make_candidates(2)
        ep = c.build_gamma_episode(f"ds_{i:03d}", epoch=i, candidates=candidates)
        c.collect_gamma(ep)

    stats = c.get_stats()
    assert stats["n_episodes"] == 3
    assert "mean_best_reward" in stats


# ---------------------------------------------------------------------------
# EpisodeCollectorProtocol compatibility (for LoRAFineTuner)
# ---------------------------------------------------------------------------


def test_protocol_attrs_present(tmp_path):
    """Check all EpisodeCollectorProtocol methods exist."""
    c = Phase2EpisodeCollector(mode="gamma", output_dir=tmp_path)
    assert hasattr(c, "total_episodes")
    assert hasattr(c, "is_ready_for_finetune")
    assert hasattr(c, "get_stats")
    assert hasattr(c, "save_jsonl")
