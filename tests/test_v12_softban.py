"""
Tests for v12 改動: Reward-side Soft-Ban for Attractor Diagnostic.

Verifies:
1. disabled → no effect on reward
2. enabled + combo contains banned type → reward × multiplier
3. enabled + combo does not contain banned type → reward unchanged
4. custom multiplier value (0.5) validates arithmetic
5. multiple banned types: any intersection triggers softban
6. enabled=True but types=[] → no softban (防呆)
7. softban_rate metric calculation over N episodes
8. config load from exp12_softban_pilot.yaml → three fields correct
"""

from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest
import yaml

from src.training.trainer import TrainerConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(**kwargs) -> TrainerConfig:
    """Create a minimal TrainerConfig with v12 fields overridden."""
    defaults = dict(
        v12_attractor_softban_enabled=False,
        v12_attractor_softban_types=[],
        v12_attractor_softban_multiplier=0.05,
    )
    defaults.update(kwargs)
    return TrainerConfig(**defaults)


def _apply_softban(
    red_reward_details: Dict[str, float],
    combo_key_for_reward: tuple,
    config: TrainerConfig,
) -> tuple[float, bool]:
    """
    Replicate the v12 softban logic from trainer.py _run_phase1_epoch().

    Returns (final_red_reward, was_softbanned).
    """
    red_reward = red_reward_details["total"]
    _v12_softbanned = False

    if config.v12_attractor_softban_enabled and config.v12_attractor_softban_types:
        banned_types = set(config.v12_attractor_softban_types)
        combo_types_set = set(combo_key_for_reward)
        if combo_types_set & banned_types:
            multiplier = config.v12_attractor_softban_multiplier
            red_reward_details["total"] *= multiplier
            red_reward = red_reward_details["total"]
            _v12_softbanned = True

    red_reward_details["_v12_softbanned"] = 1.0 if _v12_softbanned else 0.0
    return red_reward, _v12_softbanned


# ---------------------------------------------------------------------------
# Test 1: disabled → no effect
# ---------------------------------------------------------------------------

def test_softban_disabled_no_effect() -> None:
    """enabled=False のとき reward は変わらない."""
    config = _make_config(
        v12_attractor_softban_enabled=False,
        v12_attractor_softban_types=["truncated_axis"],
        v12_attractor_softban_multiplier=0.05,
    )
    details: Dict[str, float] = {"total": 0.8, "validity": 1.0, "learnability": 0.5}
    combo = ("color_manipulation", "truncated_axis")

    reward, banned = _apply_softban(details, combo, config)

    assert reward == pytest.approx(0.8), "reward should be unchanged when disabled"
    assert banned is False
    assert details["_v12_softbanned"] == 0.0


# ---------------------------------------------------------------------------
# Test 2: enabled + combo contains banned type → reward × 0.05
# ---------------------------------------------------------------------------

def test_softban_enabled_with_truncated_axis() -> None:
    """combo に truncated_axis が含まれる → reward × 0.05."""
    config = _make_config(
        v12_attractor_softban_enabled=True,
        v12_attractor_softban_types=["truncated_axis"],
        v12_attractor_softban_multiplier=0.05,
    )
    original_reward = 0.8
    details: Dict[str, float] = {"total": original_reward}
    combo = ("color_manipulation", "truncated_axis")

    reward, banned = _apply_softban(details, combo, config)

    expected = original_reward * 0.05
    assert reward == pytest.approx(expected, rel=1e-6), (
        f"Expected reward {expected}, got {reward}"
    )
    assert banned is True
    assert details["_v12_softbanned"] == 1.0
    assert details["total"] == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# Test 3: enabled + combo does NOT contain banned type → unchanged
# ---------------------------------------------------------------------------

def test_softban_enabled_without_truncated_axis() -> None:
    """truncated_axis を含まない combo → reward は変わらない."""
    config = _make_config(
        v12_attractor_softban_enabled=True,
        v12_attractor_softban_types=["truncated_axis"],
        v12_attractor_softban_multiplier=0.05,
    )
    original_reward = 0.6
    details: Dict[str, float] = {"total": original_reward}
    combo = ("color_manipulation", "cherry_picking")

    reward, banned = _apply_softban(details, combo, config)

    assert reward == pytest.approx(original_reward)
    assert banned is False
    assert details["_v12_softbanned"] == 0.0


# ---------------------------------------------------------------------------
# Test 4: custom multiplier (0.5)
# ---------------------------------------------------------------------------

def test_softban_multiplier_value() -> None:
    """multiplier=0.5 の場合、reward が正確に half になる."""
    config = _make_config(
        v12_attractor_softban_enabled=True,
        v12_attractor_softban_types=["truncated_axis"],
        v12_attractor_softban_multiplier=0.5,
    )
    original_reward = 0.4
    details: Dict[str, float] = {"total": original_reward}
    combo = ("truncated_axis",)

    reward, banned = _apply_softban(details, combo, config)

    assert reward == pytest.approx(0.2, rel=1e-6)
    assert banned is True


# ---------------------------------------------------------------------------
# Test 5: multiple banned types — any intersection triggers softban
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "combo, should_ban",
    [
        (("truncated_axis", "cherry_picking"), True),
        (("color_manipulation", "cherry_picking"), True),   # color_manipulation banned
        (("cherry_picking", "outlier_hiding"), False),      # neither banned
        (("truncated_axis", "color_manipulation"), True),   # both banned — still True
    ],
)
def test_softban_multiple_banned_types(
    combo: tuple, should_ban: bool
) -> None:
    """types=['truncated_axis','color_manipulation'] — いずれか含めば ban."""
    config = _make_config(
        v12_attractor_softban_enabled=True,
        v12_attractor_softban_types=["truncated_axis", "color_manipulation"],
        v12_attractor_softban_multiplier=0.05,
    )
    original_reward = 1.0
    details: Dict[str, float] = {"total": original_reward}

    reward, banned = _apply_softban(details, combo, config)

    assert banned is should_ban, (
        f"combo={combo}: expected banned={should_ban}, got banned={banned}"
    )
    if should_ban:
        assert reward == pytest.approx(original_reward * 0.05)
    else:
        assert reward == pytest.approx(original_reward)


# ---------------------------------------------------------------------------
# Test 6: enabled=True but types=[] → no softban (防呆)
# ---------------------------------------------------------------------------

def test_softban_empty_types_list() -> None:
    """enabled=True だが types=[] の場合、ban しない (防呆テスト)."""
    config = _make_config(
        v12_attractor_softban_enabled=True,
        v12_attractor_softban_types=[],   # empty!
        v12_attractor_softban_multiplier=0.05,
    )
    original_reward = 0.7
    details: Dict[str, float] = {"total": original_reward}
    combo = ("truncated_axis", "color_manipulation")

    reward, banned = _apply_softban(details, combo, config)

    assert banned is False, "empty types list should not ban anything"
    assert reward == pytest.approx(original_reward)
    assert details["_v12_softbanned"] == 0.0


# ---------------------------------------------------------------------------
# Test 7: softban_rate metric calculation over N episodes
# ---------------------------------------------------------------------------

def test_softban_rate_metric() -> None:
    """N エピソードを通じて softban_rate が正しく計算されること."""
    config = _make_config(
        v12_attractor_softban_enabled=True,
        v12_attractor_softban_types=["truncated_axis"],
        v12_attractor_softban_multiplier=0.05,
    )

    # Simulate 10 episodes: 4 with truncated_axis, 6 without
    episodes = [
        (("color_manipulation", "truncated_axis"), True),   # banned
        (("cherry_picking",), False),
        (("truncated_axis",), True),                         # banned
        (("color_manipulation",), False),
        (("truncated_axis", "outlier_hiding"), True),        # banned
        (("cherry_picking", "color_manipulation"), False),
        (("outlier_hiding",), False),
        (("truncated_axis",), True),                         # banned
        (("cherry_picking",), False),
        (("color_manipulation",), False),
    ]

    # freeform_reward_sums simulation
    sums = {"total": 0.0, "count": 0, "softbanned": 0.0}

    for combo, expected_ban in episodes:
        details: Dict[str, float] = {"total": 0.5}
        reward, banned = _apply_softban(details, combo, config)
        assert banned is expected_ban, f"combo={combo}: ban mismatch"

        sums["total"] += details["total"]
        sums["count"] += 1
        sums["softbanned"] += details["_v12_softbanned"]

    n = sums["count"]
    assert n == 10
    softban_rate = sums["softbanned"] / n
    assert softban_rate == pytest.approx(4 / 10, rel=1e-6), (
        f"Expected softban_rate=0.4, got {softban_rate}"
    )


# ---------------------------------------------------------------------------
# Test 8: config load from exp12_softban_pilot.yaml
# ---------------------------------------------------------------------------

def test_v12_config_load() -> None:
    """exp12_softban_pilot.yaml を読んで 3 フィールドが正しいこと."""
    config_path = (
        Path(__file__).parent.parent
        / "experiments"
        / "configs"
        / "exp12_softban_pilot.yaml"
    )
    assert config_path.exists(), f"Config file not found: {config_path}"

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    reward_section = raw.get("reward", {})
    training_section = raw.get("training", {})
    experiment_section = raw.get("experiment", {})

    # Three softban fields
    assert reward_section.get("v12_attractor_softban_enabled") is True, (
        "v12_attractor_softban_enabled should be true in yaml"
    )
    assert reward_section.get("v12_attractor_softban_types") == ["truncated_axis"], (
        "v12_attractor_softban_types should be ['truncated_axis']"
    )
    assert reward_section.get("v12_attractor_softban_multiplier") == pytest.approx(
        0.05
    ), "v12_attractor_softban_multiplier should be 0.05"

    # Pilot epochs
    assert training_section.get("phase1_epochs") == 10, (
        "phase1_epochs should be 10 for pilot"
    )

    # Experiment name
    assert experiment_section.get("name") == "exp12_softban_pilot"

    # Seed: only 42
    seeds = raw.get("reproducibility", {}).get("seeds", [])
    assert seeds == [42], f"Expected seeds=[42], got {seeds}"

    # Curriculum threshold retained from v11
    curriculum = raw.get("curriculum", {})
    assert curriculum.get("dynamic_advance_min_red_wr") == pytest.approx(0.05), (
        "dynamic_advance_min_red_wr should be 0.05 (v11 value, retained)"
    )

    # TrainerConfig instantiation with the three fields
    tc = TrainerConfig(
        v12_attractor_softban_enabled=reward_section["v12_attractor_softban_enabled"],
        v12_attractor_softban_types=list(reward_section["v12_attractor_softban_types"]),
        v12_attractor_softban_multiplier=float(
            reward_section["v12_attractor_softban_multiplier"]
        ),
        phase1_epochs=training_section["phase1_epochs"],
    )
    assert tc.v12_attractor_softban_enabled is True
    assert tc.v12_attractor_softban_types == ["truncated_axis"]
    assert tc.v12_attractor_softban_multiplier == pytest.approx(0.05)
    assert tc.phase1_epochs == 10
