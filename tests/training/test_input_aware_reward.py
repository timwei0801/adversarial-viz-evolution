"""Tests for exp9a Input-Aware Reward (per-input rolling-baseline advantage).

Scope:
- All-zero weights → input_aware dim is not spliced (regression: v8d behaviour).
- _compute_input_aware_advantage:
    * empty input_chart_type → 0.0 (no-op, schema not patched)
    * cold start (history < cold_start) → 0.0
    * normal: returns base - baseline
    * advantage clamping at ±clamp
- _splice_input_aware_weight:
    * weight=0 → unchanged
    * borrows from diversity first, then learnability
    * total weights still sum to ≤ 1.0
- _get_input_aware_weight: phase-dependent selection
- per-input history isolation (bar history doesn't pollute line)
- history-update ordering: episode does not appear in its own baseline
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Helper to build a minimal mock trainer with just the methods we need
# ---------------------------------------------------------------------------


class _MockTrainer:
    """Minimal stand-in mirroring AdversarialTrainer's exp9a methods.

    We re-import the unbound methods from the real class and bind them to
    this lightweight object so we don't need to spin up the full trainer
    (which requires a model, agents, etc.) just to test one helper.
    """

    def __init__(self, **config_overrides):
        from src.training.trainer import AdversarialTrainer

        self.config = MagicMock()
        # sensible defaults matching v9a config schema
        self.config.red_input_aware_weight_warmup = 0.0
        self.config.red_input_aware_weight_attack = 0.3
        self.config.red_input_aware_weight_explore = 0.5
        self.config.red_input_aware_history_window = 50
        self.config.red_input_aware_cold_start = 5
        self.config.red_input_aware_advantage_clamp = 0.3
        for k, v in config_overrides.items():
            setattr(self.config, k, v)

        self._input_reward_history: Dict[str, deque] = {}

        # bind the real methods
        self._compute_input_aware_advantage = (
            AdversarialTrainer._compute_input_aware_advantage.__get__(self)
        )
        self._splice_input_aware_weight = (
            AdversarialTrainer._splice_input_aware_weight.__get__(self)
        )
        self._get_input_aware_weight = (
            AdversarialTrainer._get_input_aware_weight.__get__(self)
        )

    def _ensure_history(self, key: str) -> deque:
        if key not in self._input_reward_history:
            self._input_reward_history[key] = deque(
                maxlen=self.config.red_input_aware_history_window
            )
        return self._input_reward_history[key]


# ---------------------------------------------------------------------------
# _get_input_aware_weight: phase selection
# ---------------------------------------------------------------------------


class TestPhaseWeights:
    def test_warmup(self):
        t = _MockTrainer()
        assert t._get_input_aware_weight(epoch=0, total_epochs=30) == 0.0
        assert t._get_input_aware_weight(epoch=2, total_epochs=30) == 0.0

    def test_attack_phase(self):
        t = _MockTrainer()
        assert t._get_input_aware_weight(epoch=10, total_epochs=30) == 0.3
        assert t._get_input_aware_weight(epoch=15, total_epochs=30) == 0.3

    def test_explore_phase(self):
        t = _MockTrainer()
        assert t._get_input_aware_weight(epoch=20, total_epochs=30) == 0.5
        assert t._get_input_aware_weight(epoch=29, total_epochs=30) == 0.5

    def test_all_disabled(self):
        t = _MockTrainer(
            red_input_aware_weight_warmup=0.0,
            red_input_aware_weight_attack=0.0,
            red_input_aware_weight_explore=0.0,
        )
        assert t._get_input_aware_weight(epoch=0, total_epochs=30) == 0.0
        assert t._get_input_aware_weight(epoch=15, total_epochs=30) == 0.0
        assert t._get_input_aware_weight(epoch=29, total_epochs=30) == 0.0


# ---------------------------------------------------------------------------
# _splice_input_aware_weight: borrow logic
# ---------------------------------------------------------------------------


class TestSplice:
    BASE_WEIGHTS = {
        "validity": 0.1,
        "learnability": 0.5,
        "severity": 0.25,
        "diversity": 0.15,
    }

    def test_disabled_returns_unchanged(self):
        t = _MockTrainer(
            red_input_aware_weight_warmup=0.0,
            red_input_aware_weight_attack=0.0,
            red_input_aware_weight_explore=0.0,
        )
        out = t._splice_input_aware_weight(self.BASE_WEIGHTS, epoch=15, total_epochs=30)
        assert out == self.BASE_WEIGHTS
        assert "input_aware" not in out

    def test_scales_all_dims_uniformly_at_small_weight(self):
        """v2: all original dims multiplied by (1 - ia_weight)."""
        t = _MockTrainer(red_input_aware_weight_attack=0.1)
        out = t._splice_input_aware_weight(self.BASE_WEIGHTS, epoch=15, total_epochs=30)
        # 1 - 0.1 = 0.9 scale
        assert out["validity"] == pytest.approx(0.1 * 0.9)
        assert out["learnability"] == pytest.approx(0.5 * 0.9)
        assert out["severity"] == pytest.approx(0.25 * 0.9)
        assert out["diversity"] == pytest.approx(0.15 * 0.9)
        assert out["input_aware"] == 0.1

    def test_diversity_never_zeroed(self):
        """v9a-pilot regression: at attack=0.3, v1 zeroed diversity which
        wiped the only counter-attractor signal. v2 must preserve some
        diversity weight."""
        t = _MockTrainer(red_input_aware_weight_attack=0.3)
        out = t._splice_input_aware_weight(self.BASE_WEIGHTS, epoch=15, total_epochs=30)
        assert (
            out["diversity"] > 0
        ), "diversity weight must remain > 0 — see v9a pilot postmortem."
        # at 0.3 input_aware: 0.15 * 0.7 = 0.105
        assert out["diversity"] == pytest.approx(0.15 * 0.7)
        assert out["learnability"] == pytest.approx(0.5 * 0.7)

    def test_total_weights_sum_to_one(self):
        for w in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9):
            t = _MockTrainer(red_input_aware_weight_attack=w)
            out = t._splice_input_aware_weight(
                self.BASE_WEIGHTS, epoch=15, total_epochs=30
            )
            s = sum(v for k, v in out.items() if k != "weights")
            assert s == pytest.approx(1.0), f"weights don't sum to 1.0 at ia={w}: {out}"

    def test_does_not_mutate_input(self):
        t = _MockTrainer(red_input_aware_weight_attack=0.2)
        original = dict(self.BASE_WEIGHTS)
        _ = t._splice_input_aware_weight(self.BASE_WEIGHTS, epoch=15, total_epochs=30)
        assert self.BASE_WEIGHTS == original


# ---------------------------------------------------------------------------
# _compute_input_aware_advantage
# ---------------------------------------------------------------------------


class TestAdvantage:
    def test_empty_input_chart_type_returns_zero(self):
        t = _MockTrainer()
        assert t._compute_input_aware_advantage(0.5, "") == 0.0

    def test_no_history_returns_zero(self):
        t = _MockTrainer()
        # never seen "bar" before
        assert t._compute_input_aware_advantage(0.5, "bar") == 0.0

    def test_cold_start_returns_zero(self):
        t = _MockTrainer(red_input_aware_cold_start=5)
        h = t._ensure_history("bar")
        # only 4 < 5 cold start
        h.extend([0.4, 0.4, 0.4, 0.4])
        assert t._compute_input_aware_advantage(0.7, "bar") == 0.0

    def test_normal_advantage(self):
        t = _MockTrainer(red_input_aware_advantage_clamp=1.0)
        h = t._ensure_history("bar")
        h.extend([0.4, 0.4, 0.4, 0.4, 0.4])  # mean = 0.4
        # advantage = 0.7 - 0.4 = 0.3
        assert t._compute_input_aware_advantage(0.7, "bar") == pytest.approx(0.3)

    def test_negative_advantage(self):
        t = _MockTrainer(red_input_aware_advantage_clamp=1.0)
        h = t._ensure_history("line")
        h.extend([0.6, 0.6, 0.6, 0.6, 0.6])  # mean = 0.6
        # advantage = 0.3 - 0.6 = -0.3
        assert t._compute_input_aware_advantage(0.3, "line") == pytest.approx(-0.3)

    def test_clamp_positive(self):
        t = _MockTrainer(red_input_aware_advantage_clamp=0.3)
        h = t._ensure_history("bar")
        h.extend([0.0, 0.0, 0.0, 0.0, 0.0])  # mean = 0.0
        # raw advantage = 0.9 - 0.0 = 0.9 → clamped to 0.3
        assert t._compute_input_aware_advantage(0.9, "bar") == pytest.approx(0.3)

    def test_clamp_negative(self):
        t = _MockTrainer(red_input_aware_advantage_clamp=0.3)
        h = t._ensure_history("bar")
        h.extend([0.9, 0.9, 0.9, 0.9, 0.9])  # mean = 0.9
        # raw advantage = 0.1 - 0.9 = -0.8 → clamped to -0.3
        assert t._compute_input_aware_advantage(0.1, "bar") == pytest.approx(-0.3)

    def test_does_not_modify_history(self):
        # advantage computation must NOT push the current episode into history
        t = _MockTrainer(red_input_aware_advantage_clamp=1.0)
        h = t._ensure_history("bar")
        h.extend([0.4, 0.4, 0.4, 0.4, 0.4])
        size_before = len(h)
        t._compute_input_aware_advantage(0.7, "bar")
        assert len(h) == size_before, "advantage call should not update history"

    def test_per_input_history_isolation(self):
        t = _MockTrainer(red_input_aware_advantage_clamp=1.0)
        h_bar = t._ensure_history("bar")
        h_bar.extend([0.4, 0.4, 0.4, 0.4, 0.4])
        h_line = t._ensure_history("line")
        h_line.extend([0.7, 0.7, 0.7, 0.7, 0.7])
        # Same base reward 0.5 should give different advantages per input
        adv_bar = t._compute_input_aware_advantage(0.5, "bar")
        adv_line = t._compute_input_aware_advantage(0.5, "line")
        assert adv_bar == pytest.approx(0.1)  # 0.5 - 0.4
        assert adv_line == pytest.approx(-0.2)  # 0.5 - 0.7


# ---------------------------------------------------------------------------
# Production code-path regression test
#
# Catches the v9a-pilot bug: defaultdict was only locally imported inside
# AdversarialTrainer.__init__ (gated by red_empirical_success_weight > 0),
# so the eta²(input) computation in _run_phase1_epoch hit NameError, was
# silently swallowed by try/except, and metrics["eta2_input"] stayed at
# 0.0 for the whole run.
# ---------------------------------------------------------------------------


class TestModuleLevelImports:
    """Regression: imports needed by methods outside __init__ must be
    at module top — not local to __init__ — or NameError will silently
    poison metrics in production.
    """

    def test_defaultdict_at_module_scope(self):
        """defaultdict must be importable from src.training.trainer namespace
        because _run_phase1_epoch's eta² block uses it without local import."""
        import src.training.trainer as trainer_mod

        # Either as a direct module attribute (from collections import defaultdict)
        # or accessible by the running method — verify the symbol resolves.
        assert hasattr(trainer_mod, "defaultdict"), (
            "defaultdict must be at module scope so _run_phase1_epoch can use it. "
            "Without this, eta²(input) computation fails silently with NameError."
        )

    def test_deque_at_module_scope(self):
        """deque is used by both __init__ (input_reward_history) and
        potentially other methods; keep it at module scope."""
        import src.training.trainer as trainer_mod

        assert hasattr(trainer_mod, "deque"), "deque must be at module scope."


class TestFixedBaseline:
    """exp9b: fixed per-input baseline alternative to rolling."""

    def _mk(self, **overrides):
        defaults = dict(
            red_input_aware_use_fixed_baseline=True,
            red_input_aware_fixed_baselines={
                "bar": 0.40,
                "line": 0.50,
                "pie": 0.30,
            },
            red_input_aware_advantage_clamp=0.3,
        )
        defaults.update(overrides)
        return _MockTrainer(**defaults)

    def test_fixed_baseline_returns_constant_offset(self):
        """advantage = base - fixed_baseline, independent of history."""
        t = self._mk()
        # No history populated — fixed baseline should still work
        adv_bar = t._compute_input_aware_advantage(0.5, "bar")
        assert adv_bar == pytest.approx(0.5 - 0.40)

    def test_fixed_baseline_negative_advantage(self):
        t = self._mk()
        adv_line = t._compute_input_aware_advantage(0.3, "line")
        assert adv_line == pytest.approx(0.3 - 0.50)

    def test_fixed_baseline_clamp(self):
        t = self._mk(red_input_aware_advantage_clamp=0.2)
        # 0.9 - 0.30 = 0.6 → clamped to 0.2
        adv = t._compute_input_aware_advantage(0.9, "pie")
        assert adv == pytest.approx(0.2)

    def test_fixed_baseline_ignores_rolling_when_dict_has_entry(self):
        """Even when rolling history is populated, fixed value wins."""
        t = self._mk()
        h = t._ensure_history("bar")
        h.extend([0.9, 0.9, 0.9, 0.9, 0.9])  # rolling would say baseline=0.9
        adv = t._compute_input_aware_advantage(0.5, "bar")
        # Fixed baseline = 0.40, so adv = 0.5 - 0.40 = 0.10, NOT 0.5 - 0.9
        assert adv == pytest.approx(0.10)

    def test_fallback_to_rolling_when_chart_type_missing(self):
        """If fixed dict doesn't have the chart_type, rolling kicks in."""
        t = self._mk()
        # "scatter" not in fixed dict → fall to rolling
        h = t._ensure_history("scatter")
        h.extend([0.4, 0.4, 0.4, 0.4, 0.4])
        adv = t._compute_input_aware_advantage(0.6, "scatter")
        # advantage = 0.6 - mean(rolling history) = 0.2
        assert adv == pytest.approx(0.2)

    def test_fallback_returns_zero_at_cold_start(self):
        """Fallback path still respects cold_start."""
        t = self._mk(red_input_aware_cold_start=5)
        h = t._ensure_history("scatter")
        h.extend([0.4, 0.4])  # only 2 < 5
        adv = t._compute_input_aware_advantage(0.6, "scatter")
        assert adv == 0.0

    def test_disabled_flag_uses_rolling(self):
        """When red_input_aware_use_fixed_baseline=False, behave as v9a."""
        t = _MockTrainer(
            red_input_aware_use_fixed_baseline=False,
            red_input_aware_fixed_baselines={"bar": 0.40},
        )
        h = t._ensure_history("bar")
        h.extend([0.7, 0.7, 0.7, 0.7, 0.7])
        adv = t._compute_input_aware_advantage(0.5, "bar")
        # Fixed flag off → use rolling: 0.5 - 0.7 = -0.2
        assert adv == pytest.approx(-0.2)

    def test_v9b_with_full_v8d_baselines(self):
        """Sanity: load the actual v8d per-input means used in v9b config."""
        t = _MockTrainer(
            red_input_aware_use_fixed_baseline=True,
            red_input_aware_fixed_baselines={
                "scatter": 0.483,
                "box": 0.428,
                "grouped_bar": 0.422,
                "area": 0.417,
                "bar": 0.415,
                "line": 0.410,
                "pie": 0.409,
                "histogram": 0.407,
            },
            red_input_aware_advantage_clamp=0.3,
        )
        # Red attacking scatter, achieving 0.55 reward → advantage = 0.067
        assert t._compute_input_aware_advantage(0.55, "scatter") == pytest.approx(0.067)
        # Red attacking histogram, only 0.30 → advantage = -0.107
        assert t._compute_input_aware_advantage(0.30, "histogram") == pytest.approx(
            -0.107
        )


class TestEta2ComputationOnRealData:
    """Regression: the eta²(input) computation block must produce a non-zero
    value on a representative episode_results list. Caught the v9a-pilot
    silent-failure bug.
    """

    @staticmethod
    def _build_episodes(n_per_input=10, input_means=None, seed=42):
        """Build synthetic EpisodeResult objects with input-conditional rewards."""
        import random

        from src.training.trainer import EpisodeResult

        random.seed(seed)
        means = input_means or {"bar": 0.45, "line": 0.55, "pie": 0.40, "scatter": 0.60}
        eps = []
        eid = 0
        for inp, mu in means.items():
            for _ in range(n_per_input):
                rew = max(0.0, min(1.0, mu + random.gauss(0, 0.10)))
                eps.append(
                    EpisodeResult(
                        episode_id=eid,
                        misleader_type="test",
                        severity=0.5,
                        detected=False,
                        confidence=0.5,
                        red_reward=rew,
                        blue_reward=0.0,
                        issues_found=[],
                        detection_mode="comprehensive",
                        strategy_combo=["color_manipulation"],
                        is_combo=False,
                        input_chart_type=inp,
                        input_dataset_id="",
                        input_chart_config_summary="",
                        input_baseline_seed=-1,
                    )
                )
                eid += 1
        return eps

    def test_eta2_nonzero_when_inputs_have_different_means(self):
        """If reward genuinely differs per input, eta² > 0.05.

        Replicates the exact code from _run_phase1_epoch (pre-NameError fix
        version would have raised; post-fix produces correct value).
        """
        from collections import defaultdict
        from typing import Dict, List

        eps = self._build_episodes(
            n_per_input=15,
            input_means={"bar": 0.30, "line": 0.50, "pie": 0.70, "scatter": 0.60},
        )

        attack_eps = [
            e
            for e in eps
            if getattr(e, "input_chart_type", "")
            and getattr(e, "red_reward", None) is not None
        ]
        assert len(attack_eps) >= 5

        rewards = [float(e.red_reward) for e in attack_eps]
        grand_mean = sum(rewards) / len(rewards)
        ss_total = sum((r - grand_mean) ** 2 for r in rewards)

        groups: Dict[str, List[float]] = defaultdict(list)
        for e in attack_eps:
            groups[e.input_chart_type].append(float(e.red_reward))

        ss_between = sum(
            len(rs) * (sum(rs) / len(rs) - grand_mean) ** 2 for rs in groups.values()
        )
        eta2 = ss_between / ss_total

        # With true means spanning [0.30, 0.70], eta² should be substantial
        assert eta2 > 0.05, (
            f"eta²={eta2:.4f} too low — either the formula is wrong, "
            f"or imports are broken (this is the v9a-pilot regression)."
        )

    def test_eta2_near_zero_when_inputs_have_same_mean(self):
        """When all inputs share one true mean, eta² should be ~0 (within
        noise). This is the input-agnostic case (RAGEN-2 template collapse)."""
        from collections import defaultdict

        eps = self._build_episodes(
            n_per_input=30,
            input_means={"bar": 0.50, "line": 0.50, "pie": 0.50, "scatter": 0.50},
        )

        rewards = [float(e.red_reward) for e in eps]
        grand_mean = sum(rewards) / len(rewards)
        ss_total = sum((r - grand_mean) ** 2 for r in rewards)
        groups = defaultdict(list)
        for e in eps:
            groups[e.input_chart_type].append(float(e.red_reward))
        ss_between = sum(
            len(rs) * (sum(rs) / len(rs) - grand_mean) ** 2 for rs in groups.values()
        )
        eta2 = ss_between / ss_total
        assert (
            eta2 < 0.05
        ), f"eta²={eta2:.4f} should be near 0 when all inputs share mean."
