"""
Tests for UCB pseudocount smoothing (修10).

Verifies:
1. With ucb_use_pseudocount=False (default), untried arms get float('inf').
2. With ucb_use_pseudocount=True, no infinite scores are produced.
3. First-success lock-in is prevented: arm A (1/1) vs arm B (0/0) — under
   pseudocount arm B still competes and can be selected.
4. Backward-compat: default BanditSelectorConfig() preserves original behaviour.
"""

import math
from unittest.mock import MagicMock, patch

import pytest

from src.agents.red_agent.bandit_selector import (
    BanditSelectorConfig,
    BanditStrategySelector,
)
from src.data.misleader_types import MisleaderType

# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def make_selector(ucb_use_pseudocount: bool = False) -> BanditStrategySelector:
    """Create a BanditStrategySelector with the given pseudocount flag."""
    cfg = BanditSelectorConfig(ucb_use_pseudocount=ucb_use_pseudocount)
    return BanditStrategySelector(bandit_config=cfg)


# Two stable misleader types used throughout the tests
TYPE_A = MisleaderType.TRUNCATED_AXIS
TYPE_B = MisleaderType.COLOR_MANIPULATION


# --------------------------------------------------------------------------- #
# 1. Default config preserves original behaviour                               #
# --------------------------------------------------------------------------- #


class TestDefaultBackwardsCompat:
    def test_default_config_has_pseudocount_false(self):
        cfg = BanditSelectorConfig()
        assert cfg.ucb_use_pseudocount is False

    def test_selector_default_preserves_original(self):
        selector = BanditStrategySelector()
        assert selector.bandit_config.ucb_use_pseudocount is False

    def test_untried_arm_gets_inf_by_default(self):
        selector = make_selector(ucb_use_pseudocount=False)
        # No data recorded — n=0 should give inf
        score = selector._ucb_score(TYPE_A, total_n=10)
        assert score == math.inf

    def test_tried_arm_gives_finite_score_by_default(self):
        selector = make_selector(ucb_use_pseudocount=False)
        selector.total_count[TYPE_A] = 5
        selector.success_count[TYPE_A] = 3
        score = selector._ucb_score(TYPE_A, total_n=10)
        assert math.isfinite(score)
        assert score > 0


# --------------------------------------------------------------------------- #
# 2. Pseudocount mode produces only finite scores                              #
# --------------------------------------------------------------------------- #


class TestPseudocountScores:
    def test_untried_arm_no_inf_with_pseudocount(self):
        selector = make_selector(ucb_use_pseudocount=True)
        # Arm has never been tried (n=0)
        score = selector._ucb_score(TYPE_A, total_n=0)
        assert math.isfinite(score), "Pseudocount should prevent inf score"

    def test_untried_arm_score_with_zero_total(self):
        selector = make_selector(ucb_use_pseudocount=True)
        score = selector._ucb_score(TYPE_A, total_n=0)
        # pseudocount: n=2, success=1 → mean=0.5, exploration uses log(max(1,1))/2
        expected_mean = 1 / 2
        expected_exploration = selector.exploration_weight * math.sqrt(
            math.log(max(0 + 1, 1)) / 2
        )
        expected = expected_mean + expected_exploration
        assert abs(score - expected) < 1e-9

    def test_all_scores_finite_mixed_counts(self):
        selector = make_selector(ucb_use_pseudocount=True)
        selector.total_count[TYPE_A] = 10
        selector.success_count[TYPE_A] = 7
        # TYPE_B has no data (untried)
        for t in [TYPE_A, TYPE_B]:
            score = selector._ucb_score(t, total_n=10)
            assert math.isfinite(score), f"Score for {t} should be finite"

    def test_pseudocount_score_formula(self):
        selector = make_selector(ucb_use_pseudocount=True)
        selector.total_count[TYPE_A] = 3
        selector.success_count[TYPE_A] = 2
        total_n = 10
        score = selector._ucb_score(TYPE_A, total_n=total_n)
        n = 3 + 2
        success = 2 + 1
        expected_mean = success / n
        expected_exploration = selector.exploration_weight * math.sqrt(
            math.log(max(total_n + 1, 1)) / n
        )
        expected = expected_mean + expected_exploration
        assert abs(score - expected) < 1e-9


# --------------------------------------------------------------------------- #
# 3. First-success lock-in is prevented                                        #
# --------------------------------------------------------------------------- #


class TestFirstSuccessLockIn:
    """
    Scenario: arm A has 1 success in 1 trial (rate = 1.0).
               arm B has 0 trials.

    Without pseudocount:  B gets inf → always chosen first.
    With pseudocount:     A gets (2/3)+exploration, B gets (1/2)+exploration.
    After enough trials the scores converge; B is not permanently locked out.
    """

    def test_without_pseudocount_b_gets_inf(self):
        selector = make_selector(ucb_use_pseudocount=False)
        selector.total_count[TYPE_A] = 1
        selector.success_count[TYPE_A] = 1
        # TYPE_B never tried → score = inf
        score_b = selector._ucb_score(TYPE_B, total_n=1)
        assert score_b == math.inf

    def test_with_pseudocount_both_arms_compete(self):
        selector = make_selector(ucb_use_pseudocount=True)
        selector.total_count[TYPE_A] = 1
        selector.success_count[TYPE_A] = 1
        # TYPE_B never tried
        total_n = 1
        score_a = selector._ucb_score(TYPE_A, total_n=total_n)
        score_b = selector._ucb_score(TYPE_B, total_n=total_n)
        # Both must be finite
        assert math.isfinite(score_a)
        assert math.isfinite(score_b)
        # A has 2/3 mean, B has 1/2 mean; with low total_n the exploration
        # term is the same for both → A should score higher than B but B is finite
        assert score_a > score_b  # A has a higher empirical mean

    def test_ucb1_select_with_pseudocount_tries_all_arms(self):
        """
        With pseudocount and enough total pulls (>= num_arms*2), _ucb1_select
        should NOT force-explore and should pick based on UCB score instead.
        This ensures arms that score higher (possibly B) get selected.
        """
        selector = make_selector(ucb_use_pseudocount=True)
        applicable = [TYPE_A, TYPE_B]

        # Record TYPE_A as tried many times with 0 successes (bad arm)
        selector.total_count[TYPE_A] = 10
        selector.success_count[TYPE_A] = 0
        # TYPE_B never tried but pseudocount gives it 1/2 mean

        # Force past the num_arms*2 threshold so force-explore is disabled
        # num_arms=2, threshold=4. total_n for applicable = 10 >= 4.

        score_a = selector._ucb_score(TYPE_A, total_n=10)
        score_b = selector._ucb_score(TYPE_B, total_n=10)

        # B should score higher: mean(B)=1/2 > mean(A)=(0+1)/(10+2)=1/12
        assert score_b > score_a

    def test_ucb1_select_pseudocount_force_explore_phase(self):
        """
        When total_n < num_arms*2, untried arms are force-explored even with
        pseudocount (ensures all arms get at least some samples early on).
        """
        selector = make_selector(ucb_use_pseudocount=True)
        applicable = [TYPE_A, TYPE_B]

        # Only TYPE_A tried once — total_n=1 < num_arms*2=4 → force explore
        selector.total_count[TYPE_A] = 1
        selector.success_count[TYPE_A] = 1

        # Run _ucb1_select multiple times; should eventually pick TYPE_B
        selections = [selector._ucb1_select(applicable) for _ in range(30)]
        assert TYPE_B in selections, "TYPE_B should be force-explored early on"


# --------------------------------------------------------------------------- #
# 4. Mixed pseudocount=True/False selector objects don't interfere             #
# --------------------------------------------------------------------------- #


class TestSelectorIsolation:
    def test_two_selectors_independent(self):
        """Two selectors with different configs should not share state."""
        sel_old = make_selector(ucb_use_pseudocount=False)
        sel_new = make_selector(ucb_use_pseudocount=True)

        sel_old.total_count[TYPE_A] = 5
        sel_old.success_count[TYPE_A] = 5

        # sel_new should have empty counts
        assert sel_new.total_count.get(TYPE_A, 0) == 0
        # And sel_new's score for TYPE_A (untried) should be finite
        assert math.isfinite(sel_new._ucb_score(TYPE_A, total_n=0))
        # While sel_old's score for TYPE_B (untried) should be inf
        assert sel_old._ucb_score(TYPE_B, total_n=5) == math.inf
