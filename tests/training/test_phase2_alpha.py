"""
Unit tests for Phase2AlphaRunner and the phase2_alpha.py CLI script.

All tests run without GPU, vLLM, or real Blue checkpoints.
"""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from src.training.phase2_alpha_runner import Phase2AlphaRunner
from src.training.phase2_episode_collector import AlphaEpisode, Phase2EpisodeCollector
from src.training.phase2_pipeline import (
    MockBlueAgent,
    MockGeneratorAgent,
    Phase2Config,
    Phase2Pipeline,
)
from src.training.reward import RewardCalculator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

PYTHON = "/Users/weiqihong/miniconda3/envs/adviz/bin/python"
ALPHA_SCRIPT = str(
    Path(__file__).parent.parent.parent / "experiments" / "phase2_alpha.py"
)
SMOKE_CONFIG = str(
    Path(__file__).parent.parent.parent
    / "experiments"
    / "configs"
    / "phase2_alpha_v5critic.yaml"
)

MINI_DATASETS = [
    {
        "id": f"ds_test_{i:03d}",
        "domain": "business",
        "data": f"category,value\nA,{10+i}\nB,{20+i}\nC,{15+i}",
        "requirement": "Compare values by category",
    }
    for i in range(5)
]


def _make_smoke_config(tmp_path: Path) -> Phase2Config:
    return Phase2Config(
        blue_checkpoint_path="",
        blue_adapter_name="blue-v5",
        output_dir=tmp_path / "alpha_out",
        smoke_test=True,
    )


def _make_runner(tmp_path: Path) -> Phase2AlphaRunner:
    config = _make_smoke_config(tmp_path)
    reward_calc = RewardCalculator()

    gen_with = MockGeneratorAgent()
    gen_without = MockGeneratorAgent()

    pipeline_with = Phase2Pipeline(
        generator=gen_with,
        reward_calc=reward_calc,
        config=config,
        critic=MockBlueAgent(),
    )
    pipeline_without = Phase2Pipeline(
        generator=gen_without,
        reward_calc=reward_calc,
        config=config,
        critic=None,
    )
    collector = Phase2EpisodeCollector(
        mode="alpha",
        output_dir=config.output_dir,
        min_episodes=1,
    )
    return Phase2AlphaRunner(
        pipeline_with_critic=pipeline_with,
        pipeline_without_critic=pipeline_without,
        collector=collector,
        config=config,
    )


# ---------------------------------------------------------------------------
# Phase2AlphaRunner.run()
# ---------------------------------------------------------------------------


def test_alpha_runner_run_returns_dict(tmp_path):
    runner = _make_runner(tmp_path)
    result = runner.run(MINI_DATASETS[:3])
    assert isinstance(result, dict)
    assert "per_dataset" in result
    assert "summary" in result


def test_alpha_runner_per_dataset_count(tmp_path):
    runner = _make_runner(tmp_path)
    result = runner.run(MINI_DATASETS)
    assert len(result["per_dataset"]) == 5


def test_alpha_runner_each_has_both_results(tmp_path):
    runner = _make_runner(tmp_path)
    result = runner.run(MINI_DATASETS)
    for item in result["per_dataset"]:
        assert "with_critic" in item
        assert "without_critic" in item
        assert "reward_gain" in item


def test_alpha_runner_summary_structure(tmp_path):
    runner = _make_runner(tmp_path)
    result = runner.run(MINI_DATASETS)
    summary = result["summary"]
    assert "n_datasets" in summary
    assert "with_critic" in summary
    assert "without_critic" in summary
    assert "ttest" in summary
    assert "win_rate" in summary
    assert summary["n_datasets"] == 5


def test_alpha_runner_rewards_in_range(tmp_path):
    runner = _make_runner(tmp_path)
    result = runner.run(MINI_DATASETS)
    for item in result["per_dataset"]:
        for mode in ["with_critic", "without_critic"]:
            total = item[mode]["rewards"]["total"]
            assert 0.0 <= total <= 1.0, f"{mode} total reward out of range: {total}"


def test_alpha_runner_ttest_has_total(tmp_path):
    runner = _make_runner(tmp_path)
    result = runner.run(MINI_DATASETS)
    ttest = result["summary"]["ttest"]
    assert "total" in ttest


def test_alpha_runner_output_file_created(tmp_path):
    runner = _make_runner(tmp_path)
    out = tmp_path / "test_alpha_out.json"
    runner.run(MINI_DATASETS, output_path=out)
    assert out.exists()
    with open(out) as fh:
        data = json.load(fh)
    assert "per_dataset" in data
    assert "summary" in data


def test_alpha_runner_collector_has_episodes(tmp_path):
    runner = _make_runner(tmp_path)
    runner.run(MINI_DATASETS)
    assert runner.collector.total_episodes == 5


# ---------------------------------------------------------------------------
# Phase2AlphaRunner.from_config()
# ---------------------------------------------------------------------------


def test_from_config_smoke_creates_runner(tmp_path):
    config = _make_smoke_config(tmp_path)
    runner = Phase2AlphaRunner.from_config(config)
    assert isinstance(runner, Phase2AlphaRunner)
    assert runner.pipeline_with.critic is not None
    assert runner.pipeline_without.critic is None


def test_from_config_smoke_run(tmp_path):
    config = _make_smoke_config(tmp_path)
    runner = Phase2AlphaRunner.from_config(config)
    result = runner.run(MINI_DATASETS[:2])
    assert len(result["per_dataset"]) == 2


# ---------------------------------------------------------------------------
# CLI smoke test via subprocess
# ---------------------------------------------------------------------------


def test_cli_smoke_test_exits_zero():
    """
    Run the CLI with --smoke-test; expect exit code 0 and valid JSON on stdout.
    """
    proc = subprocess.run(
        [
            PYTHON,
            ALPHA_SCRIPT,
            "--config", SMOKE_CONFIG,
            "--smoke-test",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"CLI exited with code {proc.returncode}\n"
        f"STDOUT:\n{proc.stdout[-2000:]}\n"
        f"STDERR:\n{proc.stderr[-2000:]}"
    )


def test_cli_smoke_test_stdout_json():
    """CLI prints valid JSON summary to stdout."""
    proc = subprocess.run(
        [PYTHON, ALPHA_SCRIPT, "--config", SMOKE_CONFIG, "--smoke-test"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    # stdout contains a JSON object (the summary dict printed at the end)
    stdout = proc.stdout.strip()
    # Try to parse the entire stdout as JSON; if it contains multiple objects
    # we extract the last top-level one by scanning for '{' ... '}'
    parsed = None
    # Walk backwards to find a complete JSON object
    for start in range(len(stdout) - 1, -1, -1):
        if stdout[start] == "{":
            try:
                parsed = json.loads(stdout[start:])
                break
            except json.JSONDecodeError:
                continue

    assert parsed is not None, f"No valid JSON found in stdout:\n{stdout}"
    assert "n_datasets" in parsed
    assert parsed["n_datasets"] == 5


def test_cli_smoke_test_output_file_exists():
    """CLI creates the smoke_alpha_results.json file."""
    out_dir = Path("outputs/phase2/alpha_v5critic")
    out_file = out_dir / "smoke_alpha_results.json"

    proc = subprocess.run(
        [PYTHON, ALPHA_SCRIPT, "--config", SMOKE_CONFIG, "--smoke-test"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-1000:]
    assert out_file.exists(), f"Output file not found: {out_file}"

    with open(out_file) as fh:
        data = json.load(fh)
    assert "per_dataset" in data
    assert len(data["per_dataset"]) == 5
