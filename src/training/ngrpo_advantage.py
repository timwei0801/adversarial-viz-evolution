"""v18.1 NGRPO Advantage Calibration + SPIRAL Role-conditioned Advantage Estimation.

Pure math, no TRL / no torch.nn dependency.  Subclassed into NGRPOTrainer
via ``src/training/ngrpo_trainer.py``.

References:
    NGRPO — Nan et al., "Negative-enhanced Group Relative Policy
        Optimization", arXiv:2509.18851 (Sep 2025).  Equations 5-6.
    SPIRAL — Liu et al., "SPIRAL: Self-Play on Zero-Sum Games
        Incentivizes Reasoning via Multi-Agent Multi-Turn RL",
        ICLR 2026, arXiv:2506.24119.  Algorithm 1, Equation 2.

v18 design choices:
    * NGRPO uses the BIASED std estimator (divide by G+1) per paper eq 6
      verbatim — Figure 3 numbers are reproducible to ~6% (paper figure
      likely uses unbiased /G; the algorithm specifies /(G+1)).
    * RAE update is per ``_generate_and_score_completions`` call using the
      BATCH mean of group rewards as ``R_p(τ)`` — simpler than per-trajectory
      and matches our "one prompt batch = one update" cadence.
    * Asymmetric clipping (NGRPO §4.2) is OUT OF SCOPE for v18.1 — would
      require modifying TRL's loss function; deferred to v18.2 if needed.
"""
from __future__ import annotations

from typing import Tuple

import torch


# ---------------------------------------------------------------------------
# NGRPO Advantage Calibration (paper eq 5-6)
# ---------------------------------------------------------------------------


def compute_ngrpo_advantages(
    rewards_grouped: torch.Tensor,
    *,
    r_max: float = 1.0,
    eps_std: float = 1e-4,
) -> torch.Tensor:
    """NGRPO Advantage Calibration — virtual maximum-reward sample.

    For each group of G rewards, augment with one virtual sample at ``r_max``,
    compute mean and biased-std over the augmented set, then standardize the
    original rewards.

    Per paper eq 5-6:
        R'  = R ∪ {r_max}
        μ'  = (Σ_{r∈R'} r) / (G+1)
        σ'  = sqrt((Σ_{r∈R'} (r-μ')²) / (G+1))      # biased estimator
        A'_i = (r_i - μ') / (σ' + ε_std)

    Properties:
        * ∑_i A'_i < 0 always (the virtual sample contributes +r_max to mean
          but is excluded from the advantage sum), producing persistent
          negative bias that increases policy entropy / encourages exploration.
        * On homogeneous-zero groups, A_i ≈ -0.35 (vs GRPO's 0.0), unlocking
          gradient from total-failure groups.

    Args:
        rewards_grouped: (n_groups, G) reward tensor.  Dtype preserved.
        r_max: virtual sample reward.  Default 1.0 — paper assumes
            correctness-scaled rewards in [0, 1].  For our v18 use, set to
            the practical max of Red / Blue reward formulas (Red ≈ 1.30 in
            v16; Blue ≈ 1.30).
        eps_std: numerical floor on σ' to prevent division-by-near-zero
            when an augmented group happens to have low spread.

    Returns:
        (n_groups, G) advantage tensor with same dtype / device as input.

    Raises:
        ValueError: if ``rewards_grouped`` is not 2-D.
    """
    if rewards_grouped.dim() != 2:
        raise ValueError(
            f"rewards_grouped must be 2-D (n_groups, G); got shape "
            f"{tuple(rewards_grouped.shape)}"
        )
    n_groups, G = rewards_grouped.shape
    device = rewards_grouped.device
    dtype = rewards_grouped.dtype

    # R' = R ∪ {r_max} — augment each group with a virtual sample.
    r_max_col = torch.full(
        (n_groups, 1), float(r_max), device=device, dtype=dtype
    )
    augmented = torch.cat([rewards_grouped, r_max_col], dim=1)  # (n_groups, G+1)

    # Biased moments over augmented set (denominator = G+1).
    mu_aug = augmented.mean(dim=1, keepdim=True)  # (n_groups, 1)
    var_aug = ((augmented - mu_aug) ** 2).mean(dim=1, keepdim=True)
    sigma_aug = torch.sqrt(var_aug)

    # Standardize the ORIGINAL (non-augmented) rewards.
    advantages = (rewards_grouped - mu_aug) / (sigma_aug + eps_std)
    return advantages


# ---------------------------------------------------------------------------
# SPIRAL RAE — Role-conditioned EMA baseline (paper Algorithm 1)
# ---------------------------------------------------------------------------


def update_rae_baseline(
    current_baseline: float,
    batch_reward: float,
    *,
    alpha: float = 0.9,
) -> float:
    """SPIRAL RAE baseline EMA update — paper eq 2.

        b_{G,p} ← α · b_{G,p} + (1 − α) · R_p(τ)

    Args:
        current_baseline: ``b_{G,p}`` before update (cold-start = 0.0).
        batch_reward: ``R_p(τ)`` — in our impl, the batch-mean group reward
            for role p across the current generation batch.
        alpha: decay rate ∈ [0, 1].  Higher = slower adaptation, more
            variance reduction.  Paper recommends 0.9-0.95 for online
            self-play.

    Returns:
        Updated baseline.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1]; got {alpha}")
    return alpha * float(current_baseline) + (1.0 - alpha) * float(batch_reward)


def compute_rae_advantages(
    rewards_grouped: torch.Tensor,
    baseline: float,
) -> torch.Tensor:
    """SPIRAL RAE advantage — subtract per-role baseline (no std division).

        A_p(τ) = R_p(τ) − b_{G,p}

    Paper note: RAE does NOT normalize by std — the per-role baseline
    already removes positional/asymmetry bias.  Variance is left intact so
    gradient magnitude reflects actual reward dispersion (which we want as
    a signal of "is this batch informative").

    Args:
        rewards_grouped: (n_groups, G) reward tensor.
        baseline: scalar role baseline ``b_{G,p}``.

    Returns:
        (n_groups, G) advantage tensor.
    """
    return rewards_grouped - float(baseline)


def compute_gopo_advantages(
    rewards_grouped: torch.Tensor,
) -> torch.Tensor:
    """v22 Wave 2b: GOPO rank-based advantage (arXiv:2602.03876, Feb 2026).

    Replaces GRPO's z-score advantage with the WITHIN-GROUP RANK normalised
    to [-1, +1].  Key property: when all rollouts in a group emit IDENTICAL
    rewards (which collapses GRPO's z-score advantage to 0 → vanishing
    gradient), GOPO's rank still produces a non-zero spread by deterministic
    tie-breaking (argsort returns stable indices), so the gradient signal
    survives.  This directly attacks the gradient-vanishing failure mode
    observed in v17-v22a (binary attractor with identical-reward groups).

    Math (per paper):
        ranks_i  = argsort(argsort(r))[i]   in {0, 1, ..., G-1}
        mean_rank = (G - 1) / 2
        A_i  = 2 * (ranks_i - mean_rank) / (G - 1)   ∈ [-1, +1]

    On ties (e.g. all rewards equal), argsort uses input order — providing
    a "synthetic" gradient direction toward later-index rollouts in each
    group.  Combined with random sampling, this prevents collapse.

    Args:
        rewards_grouped: (n_groups, G) reward tensor.

    Returns:
        (n_groups, G) advantage tensor in [-1, +1], same dtype/device.
    """
    if rewards_grouped.dim() != 2:
        raise ValueError(
            f"rewards_grouped must be 2-D (n_groups, G); got shape "
            f"{tuple(rewards_grouped.shape)}"
        )
    G = rewards_grouped.shape[1]
    if G < 2:
        return torch.zeros_like(rewards_grouped)
    # argsort.argsort gives the rank of each element in its row.
    ranks = rewards_grouped.argsort(dim=1).argsort(dim=1).to(
        rewards_grouped.dtype
    )
    mean_rank = (G - 1) / 2.0
    adv = 2.0 * (ranks - mean_rank) / (G - 1)
    return adv


def compute_combined_advantages(
    rewards_grouped: torch.Tensor,
    *,
    use_ngrpo: bool,
    use_rae: bool,
    ngrpo_r_max: float = 1.0,
    rae_baseline: float = 0.0,
    eps_std: float = 1e-4,
    use_gopo: bool = False,
) -> Tuple[torch.Tensor, dict]:
    """Combined dispatcher — NGRPO and/or RAE based on flags.

    Combination rule (v18 design):
        * both flags off  → GRPO baseline (group-mean / group-std)
        * NGRPO only      → eq 5-6
        * RAE only        → eq 2 (no std)
        * both on         → NGRPO calibration THEN subtract role baseline
                            from the calibrated advantages.  This stacks
                            the negative bias (exploration push) with the
                            cross-batch baseline (variance reduction).

    Args:
        rewards_grouped: (n_groups, G) reward tensor.
        use_ngrpo: whether to apply NGRPO Advantage Calibration.
        use_rae: whether to subtract the role baseline.
        ngrpo_r_max: virtual max reward (only used when use_ngrpo=True).
        rae_baseline: scalar role baseline (only used when use_rae=True).
        eps_std: epsilon on σ' (NGRPO only).

    Returns:
        (advantages, diagnostics).  ``diagnostics`` keys:
            * mode                — "grpo" | "ngrpo" | "rae" | "ngrpo+rae"
            * advantage_sum       — Σ A across full batch (NGRPO < 0 expected)
            * advantage_mean      — A.mean() across batch
            * advantage_std       — A.std() across batch
            * rae_baseline_used   — the baseline applied (or None)
            * ngrpo_r_max_used    — r_max applied (or None)
    """
    # GOPO takes priority over NGRPO/GRPO if enabled (different mechanism:
    # rank-based instead of reward-shape-based).  RAE baseline still applies
    # on top if use_rae=True.
    if use_gopo:
        adv = compute_gopo_advantages(rewards_grouped)
        mode = "gopo"
    elif use_ngrpo:
        adv = compute_ngrpo_advantages(
            rewards_grouped, r_max=ngrpo_r_max, eps_std=eps_std
        )
        mode = "ngrpo"
    else:
        # GRPO baseline: group-relative (subtract group mean, divide group std).
        mean = rewards_grouped.mean(dim=1, keepdim=True)
        std = rewards_grouped.std(dim=1, keepdim=True)
        adv = (rewards_grouped - mean) / (std + eps_std)
        mode = "grpo"

    if use_rae:
        adv = adv - float(rae_baseline)
        mode = f"{mode}+rae" if mode != "grpo" else "rae"
        if mode == "rae":
            # Pure RAE: no NGRPO calibration, just subtract baseline from
            # RAW rewards (not GRPO-normalized).  Override the GRPO path.
            adv = compute_rae_advantages(rewards_grouped, rae_baseline)

    diagnostics = {
        "mode": mode,
        "advantage_sum": float(adv.sum().item()),
        "advantage_mean": float(adv.mean().item()),
        "advantage_std": float(adv.std().item()) if adv.numel() > 1 else 0.0,
        "rae_baseline_used": float(rae_baseline) if use_rae else None,
        "ngrpo_r_max_used": float(ngrpo_r_max) if use_ngrpo else None,
    }
    return adv, diagnostics
