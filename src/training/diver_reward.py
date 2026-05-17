"""v17 DIVER diversity-incentivized exploration reward.

Reference: DIVER — Diversity-Incentivized Exploration for Versatile Reasoning
arXiv 2509.26209 (2025)

Adapted for v17 adversarial visualization training:
- Operates on combo-level (subset of misleader types), not text BLEU
- Group-level: each rollout's bonus depends on the entire group of 8
- Blue-conditional gating: bonus only awarded when r_learnability > threshold
- Clipped to prevent reward hacking

Design notes (v17.1):
- Combo similarity uses Jaccard over the SET of misleader type strings emitted
  by each Red rollout. This is invariant to ordering inside a combo and treats
  combos as unordered subsets — matches how NoveltyClassifier classifies them.
- Per-completion bonus uses the MAX pairwise Jaccard against all other rollouts
  in the group (so a completion is "unique" iff no other rollout matches it,
  not merely on average). This matches DIVER's intent: penalize duplicates,
  reward singletons.
- Gating by learnability ensures we don't reward random / un-learnable garbage
  just for being different — DIVER's Blue-conditional gate.
- Default constants are LOCKED per v17 spec; do NOT tune in this module.
"""
from typing import Dict, List, Optional, Set, Tuple


# Module-level defaults (LOCKED per v17 spec)
DEFAULT_DIVER_WEIGHT: float = 0.5
DEFAULT_DIVER_CLIP: float = 1.0
DEFAULT_DIVER_GATE_THRESHOLD: float = 0.5  # min r_learnability for bonus


def _jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    """Jaccard similarity between two sets of misleader type strings.

    Edge cases:
        - both empty       → 1.0  (identical "null" combos)
        - one empty, one not → 0.0  (completely different)
        - identical non-empty → 1.0
        - disjoint non-empty  → 0.0
        - partial overlap     → |a∩b| / |a∪b|
    """
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def compute_diver_bonus_per_completion(
    combos: List[List[str]],
    learnability_scores: Optional[List[float]] = None,
    *,
    weight: float = DEFAULT_DIVER_WEIGHT,
    clip: float = DEFAULT_DIVER_CLIP,
    gate_threshold: float = DEFAULT_DIVER_GATE_THRESHOLD,
) -> Tuple[List[float], Dict[str, float]]:
    """Compute DIVER diversity bonus for each completion in a group.

    For each completion i in the group:
        R_int(i) = 1 - max_{j != i} jaccard(combo_i, combo_j)

    Then gated and weighted:
        bonus(i) = weight * clip(R_int(i), -clip, +clip)
                       if learnability(i) > gate_threshold (or gating disabled)
        bonus(i) = 0.0
                       otherwise

    Args:
        combos: list of N combos. Each combo is a list of misleader type
            strings (e.g. ["truncated_axis", "color_manipulation"]). Empty
            lists ARE allowed and treated as a distinct "null" combo —
            two null combos are considered identical (Jaccard = 1.0).
        learnability_scores: list of N learnability rewards (one per
            completion). If None, gating is disabled and ALL completions
            are eligible for bonus. Pass actual scores to enable
            Blue-conditional DIVER gating.
        weight: λ multiplier applied to clipped R_int. Default 0.5.
        clip: bound on |R_int| before weighting. Default 1.0 (no-op since
            jaccard ∈ [0,1] already gives R_int ∈ [0,1], but kept for
            explicit safety and to support hypothetical signed extensions).
        gate_threshold: min learnability score for bonus eligibility.
            Default 0.5. Strict greater-than comparison.

    Returns:
        (bonuses, diagnostics_dict)
            bonuses: list of N floats — what to ADD to each completion's
                base reward. Same order as `combos`.
            diagnostics_dict: keys = {
                'mean_pairwise_jaccard',  # avg max-similarity across group
                                          # (low = diverse, high = collapsed)
                'mean_R_int_raw',          # avg raw diversity score
                                          # (pre-gating, pre-clip, pre-weight)
                'n_gated_in',              # # of completions that passed gate
                'n_gated_out',             # # of completions that failed gate
                'bonus_mean',              # avg actual bonus applied
                'bonus_max',
                'bonus_min',
            }
    """
    n = len(combos)
    empty_diag: Dict[str, float] = {
        "mean_pairwise_jaccard": 0.0,
        "mean_R_int_raw": 0.0,
        "n_gated_in": 0,
        "n_gated_out": 0,
        "bonus_mean": 0.0,
        "bonus_max": 0.0,
        "bonus_min": 0.0,
    }
    if n == 0:
        return [], empty_diag

    # Convert each combo to a set once (order-insensitive, dedupes internal repeats).
    combo_sets: List[Set[str]] = [set(c) for c in combos]

    # Compute raw R_int per completion.
    R_int_raws: List[float] = []
    max_sims: List[float] = []
    for i in range(n):
        if n == 1:
            # Singleton group — no peers to compare against. Treat as
            # vacuously maximally diverse (R_int = 1.0) so a singleton
            # rollout still receives the full bonus when ungated; this
            # matches DIVER's "unique = bonus" intuition.
            r_int = 1.0
            max_sim = 0.0
        else:
            sims = [
                _jaccard_similarity(combo_sets[i], combo_sets[j])
                for j in range(n)
                if j != i
            ]
            max_sim = max(sims)
            r_int = 1.0 - max_sim
        R_int_raws.append(r_int)
        max_sims.append(max_sim)

    # Apply gate → clip → weight.
    bonuses: List[float] = []
    n_gated_in = 0
    n_gated_out = 0
    for i in range(n):
        gate_pass = (
            learnability_scores is None
            or learnability_scores[i] > gate_threshold
        )
        if gate_pass:
            n_gated_in += 1
            clipped = max(-clip, min(clip, R_int_raws[i]))
            bonuses.append(weight * clipped)
        else:
            n_gated_out += 1
            bonuses.append(0.0)

    diag: Dict[str, float] = {
        "mean_pairwise_jaccard": sum(max_sims) / n,
        "mean_R_int_raw": sum(R_int_raws) / n,
        "n_gated_in": n_gated_in,
        "n_gated_out": n_gated_out,
        "bonus_mean": sum(bonuses) / n,
        "bonus_max": max(bonuses),
        "bonus_min": min(bonuses),
    }
    return bonuses, diag
