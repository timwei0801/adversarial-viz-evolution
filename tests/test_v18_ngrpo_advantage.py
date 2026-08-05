"""Unit tests for v18.1 NGRPO Advantage Calibration + SPIRAL RAE.

Covers ``src/training/ngrpo_advantage.py``:
    - NGRPO eq 5-6 verified against hand-computed values (Figure 3 cases)
    - RAE EMA update formula
    - Combined dispatcher modes (grpo / ngrpo / rae / ngrpo+rae)
    - Edge cases (singleton group, all-zero, all-one)
    - Diagnostic dict completeness

NGRPO Figure 3 reference (paper 2509.18851):
    Case 1 (G=8, all incorrect):     A ≈ -0.35 per sample
    Case 2 (G=8, 1 correct):         A_correct ≈ +1.76, A_incorrect ≈ -0.50
    Case 3 (G=8, 7 correct):         A_correct ≈ +0.35, A_incorrect ≈ -2.67

Our impl uses paper eq 6 verbatim (biased estimator, divide by G+1) which
yields slightly different numbers (~6% off Figure 3); test asserts against
mathematically derived expected values, not the figure.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch", reason="server-side training dep")

from src.training.ngrpo_advantage import (
    compute_combined_advantages,
    compute_ngrpo_advantages,
    compute_rae_advantages,
    update_rae_baseline,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ngrpo_expected_scalar(
    rewards: list[float], r_max: float = 1.0
) -> tuple[float, float]:
    """Hand-compute (mu', sigma') with biased estimator over R ∪ {r_max}."""
    aug = rewards + [r_max]
    n = len(aug)
    mu = sum(aug) / n
    var = sum((x - mu) ** 2 for x in aug) / n
    sigma = math.sqrt(var)
    return mu, sigma


# ---------------------------------------------------------------------------
# NGRPO Advantage Calibration — paper eq 5-6
# ---------------------------------------------------------------------------


def test_ngrpo_homogeneous_zero_group_negative_advantage():
    """Case 1: G=8 all rewards=0, r_max=1.

    μ' = 1/9 ≈ 0.111;  σ' = sqrt((8*0.111² + 0.889²)/9) ≈ 0.314
    A_i = (0 - 0.111) / 0.314 ≈ -0.354 for all i.
    """
    rewards = torch.zeros(1, 8)
    adv = compute_ngrpo_advantages(rewards, r_max=1.0)
    mu, sigma = _ngrpo_expected_scalar([0.0] * 8, r_max=1.0)
    expected = (0.0 - mu) / (sigma + 1e-4)
    assert adv.shape == (1, 8)
    assert torch.allclose(adv, torch.full_like(adv, expected), atol=1e-5)
    # All negative, all equal — NGRPO breaks the GRPO zero-advantage trap.
    assert (adv < 0).all()


def test_ngrpo_low_accuracy_group_mixed_signs():
    """Case 2: G=8 with one correct (r=1) and seven incorrect (r=0)."""
    rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    adv = compute_ngrpo_advantages(rewards, r_max=1.0)
    mu, sigma = _ngrpo_expected_scalar([1.0, 0, 0, 0, 0, 0, 0, 0], r_max=1.0)
    a_correct = (1.0 - mu) / (sigma + 1e-4)
    a_incorrect = (0.0 - mu) / (sigma + 1e-4)
    assert torch.allclose(adv[0, 0], torch.tensor(a_correct), atol=1e-5)
    assert torch.allclose(adv[0, 1:], torch.full((7,), a_incorrect), atol=1e-5)
    assert adv[0, 0] > 0  # correct sample positive
    assert (adv[0, 1:] < 0).all()  # incorrect samples negative


def test_ngrpo_high_accuracy_group_single_failure_strongly_negative():
    """Case 3: G=8 with seven correct and one incorrect."""
    rewards = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]])
    adv = compute_ngrpo_advantages(rewards, r_max=1.0)
    mu, sigma = _ngrpo_expected_scalar([1, 1, 1, 1, 1, 1, 1, 0], r_max=1.0)
    a_correct = (1.0 - mu) / (sigma + 1e-4)
    a_incorrect = (0.0 - mu) / (sigma + 1e-4)
    assert torch.allclose(adv[0, :7], torch.full((7,), a_correct), atol=1e-5)
    assert torch.allclose(adv[0, 7], torch.tensor(a_incorrect), atol=1e-5)
    # Single failure gets much larger magnitude negative advantage than the
    # correct samples get positive — adaptive penalty per paper §4.1.
    assert abs(a_incorrect) > abs(a_correct)


def test_ngrpo_advantage_sum_always_negative():
    """Paper §4.2: ∑ A'_i < 0 across the group (negative bias property)."""
    torch.manual_seed(42)
    for _ in range(10):
        rewards = torch.rand(1, 8)  # random rewards in [0, 1)
        adv = compute_ngrpo_advantages(rewards, r_max=1.0)
        assert (
            adv.sum().item() < 0
        ), f"NGRPO advantages should sum to negative; got {adv.sum().item()}"


def test_ngrpo_multi_group_batch_independent():
    """Two groups in a batch should be standardized independently."""
    rewards = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # group 0: all zero
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],  # group 1: high accuracy
        ]
    )
    adv = compute_ngrpo_advantages(rewards, r_max=1.0)
    assert adv.shape == (2, 8)
    # Group 0 advantages are all equal and negative.
    assert torch.allclose(adv[0], adv[0, 0].expand(8))
    assert adv[0, 0] < 0
    # Group 1 has mixed signs.
    assert (adv[1, :7] > 0).all()
    assert adv[1, 7] < 0


def test_ngrpo_rejects_non_2d_input():
    with pytest.raises(ValueError, match="2-D"):
        compute_ngrpo_advantages(torch.tensor([0.0, 1.0]))


def test_ngrpo_preserves_dtype_and_device():
    rewards = torch.zeros(1, 4, dtype=torch.float64)
    adv = compute_ngrpo_advantages(rewards, r_max=1.0)
    assert adv.dtype == torch.float64


# ---------------------------------------------------------------------------
# SPIRAL RAE — EMA baseline + advantage
# ---------------------------------------------------------------------------


def test_rae_ema_cold_start_zero():
    """Cold-start baseline 0.0 with batch_reward 0.5, alpha 0.9:
    b_new = 0.9 * 0.0 + 0.1 * 0.5 = 0.05
    """
    assert update_rae_baseline(0.0, 0.5, alpha=0.9) == pytest.approx(0.05)


def test_rae_ema_steady_state_converges_to_input():
    """If batch_reward is constant at R for many updates, baseline → R."""
    b = 0.0
    for _ in range(200):
        b = update_rae_baseline(b, 0.7, alpha=0.9)
    assert b == pytest.approx(0.7, abs=1e-6)


def test_rae_ema_alpha_one_freezes_baseline():
    """alpha = 1.0 means baseline never updates."""
    assert update_rae_baseline(0.3, 0.9, alpha=1.0) == 0.3


def test_rae_ema_alpha_zero_replaces_baseline():
    """alpha = 0.0 means baseline = batch_reward (no memory)."""
    assert update_rae_baseline(0.3, 0.9, alpha=0.0) == 0.9


def test_rae_rejects_invalid_alpha():
    with pytest.raises(ValueError):
        update_rae_baseline(0.0, 0.5, alpha=1.5)
    with pytest.raises(ValueError):
        update_rae_baseline(0.0, 0.5, alpha=-0.1)


def test_rae_advantage_is_simple_subtraction():
    rewards = torch.tensor([[0.3, 0.5, 0.7, 0.9]])
    adv = compute_rae_advantages(rewards, baseline=0.6)
    expected = torch.tensor([[-0.3, -0.1, 0.1, 0.3]])
    assert torch.allclose(adv, expected, atol=1e-6)


def test_rae_advantage_preserves_variance():
    """Unlike GRPO/NGRPO, RAE does NOT divide by std — variance is preserved."""
    rewards = torch.tensor([[0.0, 0.4, 0.8, 1.2]])
    adv = compute_rae_advantages(rewards, baseline=0.6)
    assert adv.std().item() == pytest.approx(rewards.std().item(), abs=1e-6)


# ---------------------------------------------------------------------------
# Combined dispatcher
# ---------------------------------------------------------------------------


def test_combined_grpo_mode_when_both_flags_off():
    rewards = torch.tensor([[0.0, 1.0, 0.5, 0.5]])
    adv, diag = compute_combined_advantages(rewards, use_ngrpo=False, use_rae=False)
    assert diag["mode"] == "grpo"
    assert diag["rae_baseline_used"] is None
    assert diag["ngrpo_r_max_used"] is None
    # GRPO: (r - mean) / std.  Mean=0.5, std (biased TRL=unbiased default? — let's
    # verify it's standardized, not asserting exact values.
    assert adv.mean().item() == pytest.approx(0.0, abs=1e-5)


def test_combined_ngrpo_mode_sets_diagnostics():
    rewards = torch.zeros(1, 8)
    adv, diag = compute_combined_advantages(
        rewards, use_ngrpo=True, use_rae=False, ngrpo_r_max=1.0
    )
    assert diag["mode"] == "ngrpo"
    assert diag["ngrpo_r_max_used"] == 1.0
    assert diag["rae_baseline_used"] is None
    assert diag["advantage_sum"] < 0  # NGRPO negative-bias property


def test_combined_rae_only_mode_uses_raw_rewards():
    rewards = torch.tensor([[0.2, 0.4, 0.6, 0.8]])
    adv, diag = compute_combined_advantages(
        rewards, use_ngrpo=False, use_rae=True, rae_baseline=0.5
    )
    assert diag["mode"] == "rae"
    assert diag["rae_baseline_used"] == 0.5
    expected = torch.tensor([[-0.3, -0.1, 0.1, 0.3]])
    assert torch.allclose(adv, expected, atol=1e-6)


def test_combined_ngrpo_plus_rae_stacks():
    """When both flags on: NGRPO first, then subtract baseline."""
    rewards = torch.zeros(1, 8)
    adv_ngrpo, _ = compute_combined_advantages(
        rewards, use_ngrpo=True, use_rae=False, ngrpo_r_max=1.0
    )
    adv_both, diag = compute_combined_advantages(
        rewards, use_ngrpo=True, use_rae=True, ngrpo_r_max=1.0, rae_baseline=0.1
    )
    assert diag["mode"] == "ngrpo+rae"
    # Both adjustments applied.
    assert torch.allclose(adv_both, adv_ngrpo - 0.1, atol=1e-6)


def test_combined_diagnostics_has_all_keys():
    rewards = torch.zeros(1, 4)
    _, diag = compute_combined_advantages(
        rewards, use_ngrpo=True, use_rae=True, ngrpo_r_max=1.3, rae_baseline=0.2
    )
    expected_keys = {
        "mode",
        "advantage_sum",
        "advantage_mean",
        "advantage_std",
        "rae_baseline_used",
        "ngrpo_r_max_used",
    }
    assert set(diag.keys()) == expected_keys
