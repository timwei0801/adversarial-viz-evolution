"""Tests for exp5d R_combo_penalty reward dimension.

Scope:
- Default weight is 0 → behaviour identical to exp5b/5c (backwards compat).
- When enabled, a never-seen combo gets full 1.0 reward.
- When the window is full of the same combo, a repeat gets 0.0.
- Partial repetition (k of N) gets (1 - k/N).
- Renderable gate: None combo / render failure returns 1.0 (no penalty).
- Weight splice: combo weight borrowed from diversity, then learnability,
  so total weight stays ≤ 1.0 and never breaks other dimensions.
"""

from __future__ import annotations

from collections import deque

import pytest

from src.training.trainer import AdversarialTrainer, TrainerConfig


def _make_trainer(
    weight: float = 0.10, window: int = 5
) -> AdversarialTrainer:
    """Build a minimal trainer without touching agents/curriculum.

    Only the combo-penalty logic is exercised, so we set the deque and
    config directly and bypass __init__.
    """
    trainer = AdversarialTrainer.__new__(AdversarialTrainer)
    cfg = TrainerConfig(
        red_combo_penalty_weight=weight,
        red_combo_penalty_window=window,
    )
    trainer.config = cfg
    trainer._recent_combo_history = deque(maxlen=max(1, window))
    return trainer


def test_compute_combo_penalty_disabled_returns_one():
    trainer = _make_trainer(weight=0.0, window=5)
    # Even with a history of repeats, disabled weight must return 1.0.
    trainer._recent_combo_history.extend(
        [("a", "b"), ("a", "b"), ("a", "b")]
    )
    assert trainer._compute_combo_penalty(("a", "b")) == 1.0


def test_compute_combo_penalty_empty_window_returns_one():
    trainer = _make_trainer()
    assert trainer._compute_combo_penalty(("a", "b")) == 1.0


def test_compute_combo_penalty_none_combo_returns_one():
    # render_success==False path passes combo_key=None.
    trainer = _make_trainer()
    trainer._recent_combo_history.append(("a", "b"))
    assert trainer._compute_combo_penalty(None) == 1.0


def test_compute_combo_penalty_fully_saturated_returns_zero():
    trainer = _make_trainer(window=4)
    combo = ("baseline", "color", "truncated")
    for _ in range(4):
        trainer._recent_combo_history.append(combo)
    assert trainer._compute_combo_penalty(combo) == 0.0


def test_compute_combo_penalty_partial_saturation_is_linear():
    trainer = _make_trainer(window=4)
    combo = ("a", "b")
    other = ("c",)
    trainer._recent_combo_history.extend([combo, combo, other, other])
    # 2 of 4 slots match current combo → reward = 1 - 0.5 = 0.5
    assert trainer._compute_combo_penalty(combo) == 0.5


def test_compute_combo_penalty_distinct_combo_full_reward():
    trainer = _make_trainer(window=3)
    trainer._recent_combo_history.extend([("x",), ("y",), ("z",)])
    # Current combo absent from window → full reward.
    assert trainer._compute_combo_penalty(("new",)) == 1.0


def test_weight_schedule_disabled_has_no_combo_key():
    trainer = _make_trainer(weight=0.0)
    base = trainer._get_red_reward_weights(epoch=5, total_epochs=100)
    weights = trainer._splice_combo_penalty_weight(base)
    assert "combo_penalty" not in weights
    # Original weights preserved (warmup phase has diversity=0.1).
    assert weights["diversity"] == pytest.approx(0.1)


def test_weight_schedule_enabled_borrows_from_diversity():
    trainer = _make_trainer(weight=0.10)
    # Mid-phase has diversity=0.15, enough to cover the 0.10 borrow.
    base = trainer._get_red_reward_weights(epoch=30, total_epochs=100)
    weights = trainer._splice_combo_penalty_weight(base)
    assert weights["combo_penalty"] == pytest.approx(0.10)
    assert weights["diversity"] == pytest.approx(0.05)
    assert weights["learnability"] == pytest.approx(0.5)  # untouched


def test_weight_schedule_overflow_borrows_from_learnability():
    trainer = _make_trainer(weight=0.20)
    # Warmup has diversity=0.1, so 0.10 extra must come from learnability.
    base = trainer._get_red_reward_weights(epoch=0, total_epochs=100)
    weights = trainer._splice_combo_penalty_weight(base)
    assert weights["combo_penalty"] == pytest.approx(0.20)
    assert weights["diversity"] == pytest.approx(0.0)
    assert weights["learnability"] == pytest.approx(0.3 - 0.10)


def test_freeform_reward_includes_combo_penalty_when_enabled():
    trainer = _make_trainer(weight=0.10, window=4)
    combo = ("baseline", "color", "truncated")
    # Saturate the window with the same combo.
    for _ in range(4):
        trainer._recent_combo_history.append(combo)

    reward = trainer._calculate_red_freeform_reward(
        render_success=True,
        blue_confidence=0.5,
        strategy_is_novel=False,
        severity=0.3,
        epoch=30,
        combo_key=combo,
    )
    assert reward["combo_penalty"] == 0.0
    # weights.combo_penalty is 0.10 at mid-phase; total should reflect it.
    assert reward["weights"]["combo_penalty"] == pytest.approx(0.10)


def test_freeform_reward_novel_combo_full_penalty_reward():
    trainer = _make_trainer(weight=0.10, window=4)
    trainer._recent_combo_history.extend(
        [("other",), ("other",), ("other",), ("other",)]
    )

    reward = trainer._calculate_red_freeform_reward(
        render_success=True,
        blue_confidence=0.5,
        strategy_is_novel=True,
        severity=0.3,
        epoch=30,
        combo_key=("new_combo",),
    )
    assert reward["combo_penalty"] == 1.0


def test_freeform_reward_render_failure_combo_penalty_is_gated():
    trainer = _make_trainer(weight=0.10)
    reward = trainer._calculate_red_freeform_reward(
        render_success=False,
        blue_confidence=0.0,
        strategy_is_novel=False,
        severity=0.0,
        epoch=30,
        combo_key=("anything",),
    )
    # render_success=False → combo_key passed as None into the helper,
    # which returns 1.0 (no penalty for failed attacks).
    assert reward["combo_penalty"] == 1.0


def test_default_config_preserves_exp5b_reward_shape():
    # Base schedule must be the original 4-dim shape; splicing with a
    # disabled weight must leave it untouched. exp5b reruns are thus
    # byte-identical to their historical behaviour.
    trainer = _make_trainer(weight=0.0)
    base = trainer._get_red_reward_weights(epoch=0, total_epochs=100)
    spliced = trainer._splice_combo_penalty_weight(base)
    assert set(base.keys()) == {
        "validity", "learnability", "severity", "diversity"
    }
    assert sum(base.values()) == pytest.approx(1.0)
    assert base == spliced  # disabled splice is a no-op
