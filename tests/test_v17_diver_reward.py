"""Unit tests for v17.1 DIVER diversity reward (src/training/diver_reward.py).

Covers:
- _jaccard_similarity edge cases
- Identical group → no bonus
- All-unique group → max bonus
- Partial / twin overlap → no bonus
- Empty-combo handling (all empty, mixed)
- Blue-conditional gating (all below, mixed, custom threshold)
- Clip semantics (weight × clipped R_int)
- Default constants locked
- Empty input / singleton edge cases
- Diagnostics dict completeness
"""

from src.training.diver_reward import (
    DEFAULT_DIVER_CLIP,
    DEFAULT_DIVER_GATE_THRESHOLD,
    DEFAULT_DIVER_WEIGHT,
    _jaccard_similarity,
    compute_diver_bonus_per_completion,
)

# ---------------------------------------------------------------------------
# _jaccard_similarity
# ---------------------------------------------------------------------------


def test_jaccard_both_empty_is_one():
    assert _jaccard_similarity(set(), set()) == 1.0


def test_jaccard_one_empty_one_nonempty_is_zero():
    assert _jaccard_similarity(set(), {"a"}) == 0.0
    assert _jaccard_similarity({"a", "b"}, set()) == 0.0


def test_jaccard_identical_nonempty_is_one():
    assert _jaccard_similarity({"a", "b"}, {"a", "b"}) == 1.0
    assert _jaccard_similarity({"truncated_axis"}, {"truncated_axis"}) == 1.0


def test_jaccard_partial_overlap():
    # {a,b} ∩ {b,c} = {b}; ∪ = {a,b,c}; → 1/3
    sim = _jaccard_similarity({"a", "b"}, {"b", "c"})
    assert abs(sim - (1.0 / 3.0)) < 1e-9


def test_jaccard_disjoint_nonempty_is_zero():
    assert _jaccard_similarity({"a", "b"}, {"c", "d"}) == 0.0


# ---------------------------------------------------------------------------
# Group-level behaviour
# ---------------------------------------------------------------------------


def test_identical_group_zero_bonus():
    """All 8 rollouts emit the same combo → max_sim=1 → R_int=0 → bonus=0."""
    combos = [["truncated_axis"]] * 8
    bonuses, diag = compute_diver_bonus_per_completion(combos)
    assert all(b == 0.0 for b in bonuses)
    assert diag["mean_R_int_raw"] == 0.0
    assert diag["mean_pairwise_jaccard"] == 1.0
    assert diag["n_gated_in"] == 8
    assert diag["n_gated_out"] == 0


def test_all_unique_group_max_bonus():
    """Every rollout has a unique combo → max_sim=0 → R_int=1 → bonus=weight."""
    combos = [["a"], ["b"], ["c"], ["d"], ["e"], ["f"], ["g"], ["h"]]
    bonuses, diag = compute_diver_bonus_per_completion(combos)
    for b in bonuses:
        assert abs(b - DEFAULT_DIVER_WEIGHT) < 1e-9
    assert diag["mean_R_int_raw"] == 1.0
    assert diag["mean_pairwise_jaccard"] == 0.0
    assert abs(diag["bonus_mean"] - DEFAULT_DIVER_WEIGHT) < 1e-9
    assert abs(diag["bonus_max"] - DEFAULT_DIVER_WEIGHT) < 1e-9
    assert abs(diag["bonus_min"] - DEFAULT_DIVER_WEIGHT) < 1e-9


def test_twin_overlap_zero_bonus():
    """Every rollout has an identical twin → max_sim=1 → R_int=0 → bonus=0."""
    combos = [
        ["truncated_axis"],
        ["truncated_axis"],
        ["color_manipulation"],
        ["color_manipulation"],
        ["context_omission"],
        ["context_omission"],
        ["framing_bias"],
        ["framing_bias"],
    ]
    bonuses, diag = compute_diver_bonus_per_completion(combos)
    assert all(b == 0.0 for b in bonuses)
    assert diag["mean_R_int_raw"] == 0.0


def test_partial_overlap_mixed_bonus():
    """One unique completion among twins → unique gets bonus, twins do not."""
    # Indices 0,1: twins ["a"]; indices 2,3: twins ["b"]; index 4: unique ["z"]
    combos = [["a"], ["a"], ["b"], ["b"], ["z"]]
    bonuses, _ = compute_diver_bonus_per_completion(combos)
    assert bonuses[0] == 0.0
    assert bonuses[1] == 0.0
    assert bonuses[2] == 0.0
    assert bonuses[3] == 0.0
    # index 4 has no peer with any overlap → max_sim=0 → R_int=1 → bonus=weight
    assert abs(bonuses[4] - DEFAULT_DIVER_WEIGHT) < 1e-9


# ---------------------------------------------------------------------------
# Empty / null combo handling
# ---------------------------------------------------------------------------


def test_all_empty_combos_zero_bonus():
    """All empty combos → jaccard(∅,∅)=1 → max_sim=1 → R_int=0 → bonus=0."""
    combos = [[]] * 8
    bonuses, diag = compute_diver_bonus_per_completion(combos)
    assert all(b == 0.0 for b in bonuses)
    assert diag["mean_R_int_raw"] == 0.0
    assert diag["mean_pairwise_jaccard"] == 1.0


def test_mixed_empty_and_nonempty_with_twins():
    """All groups have twins, empties pair with empties → all bonus=0."""
    combos = [
        [],
        [],
        ["truncated_axis"],
        ["truncated_axis"],
        ["color"],
        ["color"],
        [],
        [],
    ]
    bonuses, _ = compute_diver_bonus_per_completion(combos)
    assert all(b == 0.0 for b in bonuses)


# ---------------------------------------------------------------------------
# Blue-conditional gating
# ---------------------------------------------------------------------------


def test_gating_all_below_threshold_zero_bonus():
    combos = [["a"], ["b"], ["c"], ["d"]]
    learnability = [0.1, 0.2, 0.3, 0.4]  # all strictly below 0.5
    bonuses, diag = compute_diver_bonus_per_completion(combos, learnability)
    assert all(b == 0.0 for b in bonuses)
    assert diag["n_gated_in"] == 0
    assert diag["n_gated_out"] == 4


def test_gating_mixed_threshold():
    combos = [["a"], ["b"], ["c"], ["d"]]
    learnability = [0.8, 0.2, 0.9, 0.1]  # indices 0,2 pass; 1,3 fail
    bonuses, diag = compute_diver_bonus_per_completion(combos, learnability)
    assert bonuses[0] != 0.0
    assert bonuses[1] == 0.0
    assert bonuses[2] != 0.0
    assert bonuses[3] == 0.0
    assert diag["n_gated_in"] == 2
    assert diag["n_gated_out"] == 2


def test_gating_custom_threshold():
    combos = [["a"], ["b"], ["c"], ["d"]]
    learnability = [0.6, 0.7, 0.8, 0.9]
    bonuses, _ = compute_diver_bonus_per_completion(
        combos, learnability, gate_threshold=0.75
    )
    assert bonuses[0] == 0.0  # 0.6 below 0.75
    assert bonuses[1] == 0.0  # 0.7 below 0.75
    assert bonuses[2] != 0.0  # 0.8 above
    assert bonuses[3] != 0.0  # 0.9 above


def test_gating_strict_greater_than_at_threshold():
    """Score EQUAL to threshold must NOT pass (strict >)."""
    combos = [["a"], ["b"]]
    learnability = [0.5, 0.5]  # exactly at default threshold
    bonuses, diag = compute_diver_bonus_per_completion(combos, learnability)
    assert bonuses[0] == 0.0
    assert bonuses[1] == 0.0
    assert diag["n_gated_in"] == 0
    assert diag["n_gated_out"] == 2


# ---------------------------------------------------------------------------
# Clip semantics
# ---------------------------------------------------------------------------


def test_clip_caps_R_int_then_weighted():
    """Verify clip bounds R_int magnitude BEFORE weighting.

    With combos all unique → R_int=1; clip=0.3 caps to 0.3; weight=10 →
    bonus = 10 * 0.3 = 3.0.
    """
    combos = [["a"], ["b"], ["c"]]
    bonuses, _ = compute_diver_bonus_per_completion(combos, weight=10.0, clip=0.3)
    for b in bonuses:
        assert abs(b - 3.0) < 1e-9


def test_clip_noop_when_above_R_int_range():
    """clip=2.0 with R_int in [0,1] should be a no-op."""
    combos = [["a"], ["b"], ["c"]]
    bonuses, _ = compute_diver_bonus_per_completion(combos, weight=1.0, clip=2.0)
    # R_int=1, clip(1, -2, 2) = 1, weight=1 → bonus=1.0
    for b in bonuses:
        assert abs(b - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# Locked constants
# ---------------------------------------------------------------------------


def test_default_constants_locked():
    assert DEFAULT_DIVER_WEIGHT == 0.5
    assert DEFAULT_DIVER_CLIP == 1.0
    assert DEFAULT_DIVER_GATE_THRESHOLD == 0.5


# ---------------------------------------------------------------------------
# Degenerate inputs
# ---------------------------------------------------------------------------


def test_empty_group_returns_empty():
    bonuses, diag = compute_diver_bonus_per_completion([])
    assert bonuses == []
    assert diag["n_gated_in"] == 0
    assert diag["n_gated_out"] == 0
    assert diag["bonus_mean"] == 0.0
    assert diag["bonus_max"] == 0.0
    assert diag["bonus_min"] == 0.0


def test_singleton_group_max_diversity():
    """No peers → vacuously max diverse → bonus = weight * clip(1)."""
    combos = [["truncated_axis"]]
    bonuses, diag = compute_diver_bonus_per_completion(combos)
    assert abs(bonuses[0] - DEFAULT_DIVER_WEIGHT) < 1e-9
    assert diag["mean_R_int_raw"] == 1.0
    assert diag["mean_pairwise_jaccard"] == 0.0


def test_singleton_group_gated_out():
    """Singleton with low learnability → gated out → bonus=0."""
    combos = [["truncated_axis"]]
    bonuses, diag = compute_diver_bonus_per_completion(combos, [0.1])
    assert bonuses[0] == 0.0
    assert diag["n_gated_in"] == 0
    assert diag["n_gated_out"] == 1


# ---------------------------------------------------------------------------
# Diagnostics completeness
# ---------------------------------------------------------------------------


def test_diagnostics_keys_present():
    expected_keys = {
        "mean_pairwise_jaccard",
        "mean_R_int_raw",
        "n_gated_in",
        "n_gated_out",
        "bonus_mean",
        "bonus_max",
        "bonus_min",
    }
    _, diag = compute_diver_bonus_per_completion([["a"], ["b"]])
    assert set(diag.keys()) == expected_keys
    # Even for empty input the same keys should be present.
    _, diag_empty = compute_diver_bonus_per_completion([])
    assert set(diag_empty.keys()) == expected_keys


# ---------------------------------------------------------------------------
# Combo order invariance
# ---------------------------------------------------------------------------


def test_combo_order_invariance():
    """Two combos with same elements in different order must be treated identical."""
    combos = [
        ["truncated_axis", "color_manipulation"],
        ["color_manipulation", "truncated_axis"],
    ]
    bonuses, diag = compute_diver_bonus_per_completion(combos)
    # max_sim = jaccard({a,b},{a,b}) = 1 → R_int = 0 → bonus = 0
    assert bonuses[0] == 0.0
    assert bonuses[1] == 0.0
    assert diag["mean_pairwise_jaccard"] == 1.0
