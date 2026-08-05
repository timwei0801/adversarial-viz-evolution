"""v15 Phase 6 — Fixed-Mix Curriculum + exp15 yaml wiring.

Covers (per master spec §2.Q3 + §11):

* ``FixedMixCurriculum`` validation
    - valid 0.3 / 0.5 / 0.2 succeeds and stores the weights verbatim
    - sum != 1.0 raises ValueError with the bad weights echoed
    - negative weight raises ValueError
    - NaN weight raises ValueError

* Sampling determinism
    - same seed → same samples
    - different seeds → different samples

* Sampling distribution
    - 10 000 draws of 0.3/0.5/0.2 within ±2 % of target
    - sample 0 levels returns empty list

* Edge cases
    - one-hot mix (1.0/0.0/0.0) returns all L1
    - equal mix (1/3 each) within ±2 % of target

* Trainer integration
    - ``curriculum_use_fixed_mix=True`` → ``_fixed_mix_curriculum`` instantiated
    - ``curriculum_use_fixed_mix=False`` → attribute is None
    - prompt-build wires per-prompt ``curriculum_level`` from fixed mix

* yaml load
    - ``experiments/configs/exp15_dual_grpo.yaml`` loads cleanly, all v15
      fields propagate into ``TrainerConfig``

* End-to-end dual-epoch mix
    - calling ``_build_red_prompts_dual_grpo`` with ``grpo_prompts_per_step=1000``
      produces per-prompt levels whose empirical distribution is within
      ±5 % of the 30/50/20 target
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import yaml

from src.training.curriculum import FixedMixCurriculum
from src.training.trainer import AdversarialTrainer, TrainerConfig

# ---------------------------------------------------------------------------
# FixedMixCurriculum: validation
# ---------------------------------------------------------------------------


class TestFixedMixCurriculumValidation:
    """Constructor argument validation (master spec §2.Q3)."""

    def test_valid_303050_20_accepted(self):
        c = FixedMixCurriculum(0.30, 0.50, 0.20)
        assert c.mix_l1 == pytest.approx(0.30)
        assert c.mix_l2 == pytest.approx(0.50)
        assert c.mix_l3 == pytest.approx(0.20)

    def test_sum_not_one_raises(self):
        with pytest.raises(ValueError, match="sum to 1.0"):
            FixedMixCurriculum(0.30, 0.50, 0.30)

    def test_sum_slightly_off_raises(self):
        # 0.30 + 0.50 + 0.19 = 0.99 — outside 1e-6 tolerance.
        with pytest.raises(ValueError, match="sum to 1.0"):
            FixedMixCurriculum(0.30, 0.50, 0.19)

    def test_sum_within_tolerance_accepted(self):
        # 1.0 + 1e-7 sum is within tolerance.
        c = FixedMixCurriculum(0.5 + 5e-8, 0.5 - 5e-8, 0.0 + 5e-8)
        # _probs must be renormalised so np.random.choice never complains.
        assert c._probs.sum() == pytest.approx(1.0)

    def test_negative_weight_raises(self):
        with pytest.raises(ValueError, match="negative"):
            FixedMixCurriculum(-0.1, 0.5, 0.6)

    def test_nan_weight_raises(self):
        with pytest.raises(ValueError, match="not a finite"):
            FixedMixCurriculum(float("nan"), 0.5, 0.5)

    def test_inf_weight_raises(self):
        with pytest.raises(ValueError, match="not a finite"):
            FixedMixCurriculum(float("inf"), 0.0, 0.0)


# ---------------------------------------------------------------------------
# FixedMixCurriculum: determinism
# ---------------------------------------------------------------------------


class TestFixedMixCurriculumDeterminism:
    """Deterministic sampling when caller supplies a seeded RandomState."""

    def test_same_seed_same_samples(self):
        rng1 = np.random.RandomState(42)
        rng2 = np.random.RandomState(42)
        c1 = FixedMixCurriculum(0.30, 0.50, 0.20, rng=rng1)
        c2 = FixedMixCurriculum(0.30, 0.50, 0.20, rng=rng2)
        s1 = c1.sample_levels(100)
        s2 = c2.sample_levels(100)
        assert s1 == s2

    def test_different_seeds_differ(self):
        c1 = FixedMixCurriculum(0.30, 0.50, 0.20, rng=np.random.RandomState(42))
        c2 = FixedMixCurriculum(0.30, 0.50, 0.20, rng=np.random.RandomState(123))
        # 100 IID draws make collision astronomically unlikely.
        assert c1.sample_levels(100) != c2.sample_levels(100)

    def test_repeated_calls_advance_rng(self):
        # Within a single instance successive calls must NOT repeat — the
        # RandomState is mutated by np.random.choice.
        c = FixedMixCurriculum(0.30, 0.50, 0.20, rng=np.random.RandomState(42))
        s_first = c.sample_levels(100)
        s_second = c.sample_levels(100)
        assert s_first != s_second


# ---------------------------------------------------------------------------
# FixedMixCurriculum: empirical distribution
# ---------------------------------------------------------------------------


class TestFixedMixCurriculumDistribution:
    """Large-sample distribution within tolerance of target."""

    def test_10k_distribution_within_2pct(self):
        c = FixedMixCurriculum(0.30, 0.50, 0.20, rng=np.random.RandomState(42))
        samples = c.sample_levels(10_000)
        dist = FixedMixCurriculum.level_distribution(samples)
        assert dist[1] == pytest.approx(0.30, abs=0.02), f"L1: {dist[1]}"
        assert dist[2] == pytest.approx(0.50, abs=0.02), f"L2: {dist[2]}"
        assert dist[3] == pytest.approx(0.20, abs=0.02), f"L3: {dist[3]}"

    def test_zero_samples_empty(self):
        c = FixedMixCurriculum(0.30, 0.50, 0.20)
        assert c.sample_levels(0) == []

    def test_negative_n_raises(self):
        c = FixedMixCurriculum(0.30, 0.50, 0.20)
        with pytest.raises(ValueError, match="non-negative"):
            c.sample_levels(-1)

    def test_level_distribution_empty_input(self):
        d = FixedMixCurriculum.level_distribution([])
        assert d == {1: 0.0, 2: 0.0, 3: 0.0}

    def test_level_distribution_keys_always_present(self):
        d = FixedMixCurriculum.level_distribution([1, 1, 1])
        assert set(d.keys()) == {1, 2, 3}
        assert d[1] == pytest.approx(1.0)
        assert d[2] == pytest.approx(0.0)
        assert d[3] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# FixedMixCurriculum: edge cases
# ---------------------------------------------------------------------------


class TestFixedMixCurriculumEdgeCases:

    def test_one_hot_l1_all_l1(self):
        c = FixedMixCurriculum(1.0, 0.0, 0.0, rng=np.random.RandomState(0))
        samples = c.sample_levels(500)
        assert set(samples) == {1}
        d = FixedMixCurriculum.level_distribution(samples)
        assert d[1] == pytest.approx(1.0)
        assert d[2] == pytest.approx(0.0)
        assert d[3] == pytest.approx(0.0)

    def test_equal_mix_within_2pct(self):
        third = 1.0 / 3.0
        c = FixedMixCurriculum(third, third, third, rng=np.random.RandomState(42))
        samples = c.sample_levels(10_000)
        d = FixedMixCurriculum.level_distribution(samples)
        assert d[1] == pytest.approx(third, abs=0.02), f"L1: {d[1]}"
        assert d[2] == pytest.approx(third, abs=0.02), f"L2: {d[2]}"
        assert d[3] == pytest.approx(third, abs=0.02), f"L3: {d[3]}"

    def test_one_hot_l3_all_l3(self):
        c = FixedMixCurriculum(0.0, 0.0, 1.0, rng=np.random.RandomState(0))
        samples = c.sample_levels(100)
        assert set(samples) == {3}


# ---------------------------------------------------------------------------
# Trainer integration
# ---------------------------------------------------------------------------


@pytest.fixture
def base_dual_grpo_config(tmp_path):
    """Minimal dual-grpo TrainerConfig that never touches GPUs."""
    return TrainerConfig(
        phase1_epochs=1,
        phase1_episodes_per_epoch=1,
        phase2_epochs=0,
        phase2_episodes_per_epoch=1,
        checkpoint_frequency=1,
        eval_frequency=1,
        output_dir=tmp_path / "outputs",
        checkpoint_dir=tmp_path / "checkpoints",
        log_dir=tmp_path / "logs",
        use_wandb=False,
        save_sample_charts=False,
        training_mode="dual_grpo",
        enable_lora_finetune=True,
        enable_red_lora_finetune=True,
        seed=42,
    )


class TestTrainerFixedMixIntegration:

    def test_fixed_mix_on_constructs_curriculum(self, base_dual_grpo_config):
        cfg = base_dual_grpo_config
        cfg.curriculum_use_fixed_mix = True
        cfg.fixed_mix_l1 = 0.30
        cfg.fixed_mix_l2 = 0.50
        cfg.fixed_mix_l3 = 0.20
        trainer = AdversarialTrainer(config=cfg)
        assert trainer._fixed_mix_curriculum is not None
        assert isinstance(trainer._fixed_mix_curriculum, FixedMixCurriculum)
        assert trainer._fixed_mix_curriculum.mix_l1 == pytest.approx(0.30)
        assert trainer._fixed_mix_curriculum.mix_l2 == pytest.approx(0.50)
        assert trainer._fixed_mix_curriculum.mix_l3 == pytest.approx(0.20)

    def test_fixed_mix_off_attribute_none(self, base_dual_grpo_config):
        cfg = base_dual_grpo_config
        cfg.curriculum_use_fixed_mix = False
        trainer = AdversarialTrainer(config=cfg)
        assert trainer._fixed_mix_curriculum is None

    def test_fixed_mix_seeded_by_config_seed(self, base_dual_grpo_config):
        # Two trainers built with the same seed must produce identical samples.
        base_dual_grpo_config.curriculum_use_fixed_mix = True
        cfg_a = base_dual_grpo_config
        cfg_b = TrainerConfig(
            **{
                **{k: getattr(cfg_a, k) for k in cfg_a.__dataclass_fields__},
            }
        )
        t_a = AdversarialTrainer(config=cfg_a)
        t_b = AdversarialTrainer(config=cfg_b)
        s_a = t_a._fixed_mix_curriculum.sample_levels(200)
        s_b = t_b._fixed_mix_curriculum.sample_levels(200)
        assert s_a == s_b


# ---------------------------------------------------------------------------
# End-to-end: per-prompt mix in dual-epoch prompt builder
# ---------------------------------------------------------------------------


def _make_synthetic_dataset():
    import pandas as pd

    return pd.DataFrame(
        {
            "x": ["a", "b", "c", "d"] * 50,
            "y": list(range(200)),
        }
    )


class TestPromptBuilderFixedMix:
    """``_build_red_prompts_dual_grpo`` honours the per-prompt mix."""

    def test_per_prompt_curriculum_level_from_fixed_mix(self, base_dual_grpo_config):
        cfg = base_dual_grpo_config
        cfg.curriculum_use_fixed_mix = True
        cfg.fixed_mix_l1 = 0.30
        cfg.fixed_mix_l2 = 0.50
        cfg.fixed_mix_l3 = 0.20
        cfg.grpo_prompts_per_step = 1000
        trainer = AdversarialTrainer(config=cfg)

        # Stub the heavy prompt-build helpers so we can run 1000 prompts
        # in well under 60 s without GPU work.
        fake_chart = MagicMock()
        fake_chart.chart_type = "bar"
        fake_chart.y_field = "y"
        fake_chart.to_dict = lambda: {"chart_type": "bar"}

        dataset = _make_synthetic_dataset()

        with (
            patch.object(trainer, "_create_baseline_chart", return_value=fake_chart),
            patch.object(trainer, "_build_grpo_red_prompt", return_value="prompt"),
            patch("src.training.trainer.render_chart") as render_mock,
        ):
            # Disable real chart rendering.
            render_mock.return_value = MagicMock(success=False, data=None)
            prompts = trainer._build_red_prompts_dual_grpo(dataset, epoch=0)

        assert len(prompts) == 1000

        levels = [p["curriculum_level"] for p in prompts]
        # Every prompt must carry a 1/2/3 level (no Nones in fixed-mix mode).
        assert all(
            lvl in (1, 2, 3) for lvl in levels
        ), f"Found non-L1/2/3 levels: {set(levels)}"

        dist = FixedMixCurriculum.level_distribution(levels)
        # Tolerance ±5 % at n=1000 (binomial 95% CI ~ ±3 %; we give slack).
        assert dist[1] == pytest.approx(0.30, abs=0.05), f"L1 empirical: {dist[1]}"
        assert dist[2] == pytest.approx(0.50, abs=0.05), f"L2 empirical: {dist[2]}"
        assert dist[3] == pytest.approx(0.20, abs=0.05), f"L3 empirical: {dist[3]}"

    def test_fixed_mix_off_single_level_all_prompts(self, base_dual_grpo_config):
        # When fixed-mix is OFF every prompt must carry the SAME curriculum
        # level (dynamic curriculum's current_level), preserving v14b behaviour.
        cfg = base_dual_grpo_config
        cfg.curriculum_use_fixed_mix = False
        cfg.grpo_prompts_per_step = 20
        trainer = AdversarialTrainer(config=cfg)

        fake_chart = MagicMock()
        fake_chart.chart_type = "bar"
        fake_chart.y_field = "y"
        fake_chart.to_dict = lambda: {"chart_type": "bar"}

        dataset = _make_synthetic_dataset()

        with (
            patch.object(trainer, "_create_baseline_chart", return_value=fake_chart),
            patch.object(trainer, "_build_grpo_red_prompt", return_value="prompt"),
            patch("src.training.trainer.render_chart") as render_mock,
        ):
            render_mock.return_value = MagicMock(success=False, data=None)
            prompts = trainer._build_red_prompts_dual_grpo(dataset, epoch=0)

        assert len(prompts) == 20
        levels = {p["curriculum_level"] for p in prompts}
        assert len(levels) == 1, f"Expected single level, got {levels}"


# ---------------------------------------------------------------------------
# yaml load
# ---------------------------------------------------------------------------


class TestExp15YamlLoad:
    """``exp15_dual_grpo.yaml`` propagates every v15 field into TrainerConfig."""

    def test_yaml_loads_and_wires(self):
        from experiments.exp7_vl7b_adversarial import create_trainer_config

        yaml_path = Path("experiments/configs/exp15_dual_grpo.yaml")
        assert yaml_path.exists(), f"yaml missing: {yaml_path}"
        cfg = yaml.safe_load(yaml_path.read_text())
        tc = create_trainer_config(cfg, seed=42)

        # Required asserts mirror master spec §11.3 verify block.
        assert tc.training_mode == "dual_grpo"
        assert tc.blue_grpo_group_size == 8
        assert tc.curriculum_use_fixed_mix is True
        assert tc.fixed_mix_l1 == pytest.approx(0.30)
        assert tc.fixed_mix_l2 == pytest.approx(0.50)
        assert tc.fixed_mix_l3 == pytest.approx(0.20)
        assert tc.blue_grpo_reward_alpha == pytest.approx(0.6)
        assert tc.blue_grpo_reward_beta == pytest.approx(0.4)
        assert tc.adapter_swap_max_retries == 2

        # Additional v15 fields that exp15 sets explicitly.
        assert tc.red_grpo_group_size == 8
        assert tc.red_grpo_temperature == pytest.approx(1.0)
        assert tc.red_grpo_beta == pytest.approx(0.04)
        assert tc.red_grpo_use_real_blue is True
        assert tc.blue_grpo_temperature == pytest.approx(0.7)
        assert tc.blue_grpo_beta == pytest.approx(0.10)
        assert tc.blue_grpo_max_completion_length == 512

        # AdapterSwap timeouts.
        assert tc.adapter_swap_shutdown_timeout == pytest.approx(60.0)
        assert tc.adapter_swap_startup_timeout == pytest.approx(120.0)
        assert tc.adapter_swap_gpu_release_timeout == pytest.approx(30.0)
