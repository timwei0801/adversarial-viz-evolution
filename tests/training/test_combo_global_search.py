"""
Tests for global combo search (修11).

Verifies:
1. With combo_global_search=False (default), the _ucb_select_combo_partner
   path is used and combos are scoped to a primary arm.
2. With combo_global_search=True, _ucb_select_full_combo is used, which can
   pick combos that do NOT contain the UCB-best primary arm.
3. All valid combos are reachable under combo_global_search=True.
4. Backward-compat: default BanditSelectorConfig() has combo_global_search=False.
"""

import itertools
from typing import List, Optional, Set, Tuple
from unittest.mock import MagicMock, patch

import pytest

from src.agents.red_agent.bandit_selector import (
    BanditSelectorConfig,
    BanditStrategySelector,
    _normalize_combo_key,
)
from src.data.misleader_types import MisleaderType

# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def make_selector(
    combo_global_search: bool = False,
    ucb_use_pseudocount: bool = False,
) -> BanditStrategySelector:
    cfg = BanditSelectorConfig(
        combo_global_search=combo_global_search,
        ucb_use_pseudocount=ucb_use_pseudocount,
    )
    return BanditStrategySelector(bandit_config=cfg)


# Types that are known-good for combo testing (avoid import from agent.py
# internals; just pick a few stable enum members).
TYPE_A = MisleaderType.TRUNCATED_AXIS
TYPE_B = MisleaderType.COLOR_MANIPULATION
TYPE_C = MisleaderType.CHERRY_PICKING
TYPE_D = MisleaderType.ASPECT_RATIO_DISTORTION


# --------------------------------------------------------------------------- #
# 1. Default backward-compat                                                   #
# --------------------------------------------------------------------------- #


class TestDefaultBackwardsCompat:
    def test_default_config_has_global_search_false(self):
        cfg = BanditSelectorConfig()
        assert cfg.combo_global_search is False

    def test_selector_default_preserves_original(self):
        selector = BanditStrategySelector()
        assert selector.bandit_config.combo_global_search is False


# --------------------------------------------------------------------------- #
# 2. _ucb_select_full_combo returns a valid pair                               #
# --------------------------------------------------------------------------- #


class TestUcbSelectFullCombo:
    """Tests for the new _ucb_select_full_combo method."""

    def test_returns_none_when_no_valid_combos(self):
        """Should return None if StrategyCombinator rejects all combos."""
        selector = make_selector(combo_global_search=True)
        with patch(
            "src.agents.red_agent.bandit_selector.BanditStrategySelector"
            "._ucb_select_full_combo",
            wraps=selector._ucb_select_full_combo,
        ):
            # Patch validate_combination to reject everything
            with patch(
                "src.agents.red_agent.llm_strategy.StrategyCombinator"
                ".validate_combination",
                return_value=False,
            ):
                result = selector._ucb_select_full_combo([TYPE_A, TYPE_B], combo_size=2)
                assert result is None

    def test_returns_tuple_of_correct_size(self):
        """Should return a 2-tuple when combo_size=2."""
        selector = make_selector(combo_global_search=True)
        with patch(
            "src.agents.red_agent.llm_strategy.StrategyCombinator"
            ".validate_combination",
            return_value=True,
        ):
            result = selector._ucb_select_full_combo(
                [TYPE_A, TYPE_B, TYPE_C], combo_size=2
            )
            assert result is not None
            assert len(result) == 2

    def test_returns_normalized_key(self):
        """Returned combo should be a normalized (sorted) tuple."""
        selector = make_selector(combo_global_search=True)
        with patch(
            "src.agents.red_agent.llm_strategy.StrategyCombinator"
            ".validate_combination",
            return_value=True,
        ):
            result = selector._ucb_select_full_combo([TYPE_A, TYPE_B], combo_size=2)
            assert result is not None
            assert result == _normalize_combo_key(result)

    def test_all_valid_combos_reachable(self):
        """Over many calls, all valid combos should be returned at least once."""
        selector = make_selector(combo_global_search=True, ucb_use_pseudocount=True)
        applicable = [TYPE_A, TYPE_B, TYPE_C, TYPE_D]

        with patch(
            "src.agents.red_agent.llm_strategy.StrategyCombinator"
            ".validate_combination",
            return_value=True,
        ):
            expected_combos: Set[Tuple[MisleaderType, ...]] = {
                _normalize_combo_key(c) for c in itertools.combinations(applicable, 2)
            }

            seen: Set[Tuple[MisleaderType, ...]] = set()
            for _ in range(500):
                result = selector._ucb_select_full_combo(applicable, combo_size=2)
                if result is not None:
                    seen.add(result)

            # All combos should have been seen at least once
            assert seen == expected_combos, f"Missing combos: {expected_combos - seen}"


# --------------------------------------------------------------------------- #
# 3. combo_global_search=True vs False routing                                 #
# --------------------------------------------------------------------------- #


class TestRoutingBetweenPaths:
    """
    Verify that the combo_global_search flag routes to the correct internal
    method when _select_combo is invoked.
    """

    def test_global_false_calls_partner_method(self):
        """combo_global_search=False should call _ucb_select_combo_partner."""
        selector = make_selector(combo_global_search=False)

        call_log: List[str] = []

        original_partner = selector._ucb_select_combo_partner
        original_full = selector._ucb_select_full_combo

        def spy_partner(primary, candidates):
            call_log.append("partner")
            return original_partner(primary, candidates)

        def spy_full(applicable_types, combo_size=2):
            call_log.append("full")
            return original_full(applicable_types, combo_size)

        selector._ucb_select_combo_partner = spy_partner
        selector._ucb_select_full_combo = spy_full

        with (
            patch(
                "src.agents.red_agent.llm_strategy.StrategyCombinator"
                ".get_synergistic_strategies",
                return_value=[TYPE_B],
            ),
            patch(
                "src.agents.red_agent.llm_strategy.StrategyCombinator"
                ".validate_combination",
                return_value=True,
            ),
            patch(
                "src.agents.red_agent.llm_strategy.StrategyCombinator"
                ".calculate_combined_severity",
                return_value=0.5,
            ),
        ):
            from src.agents.red_agent.agent import Severity

            result = selector._select_combo(
                applicable_types=[TYPE_A, TYPE_B],
                target_severity=Severity.MODERATE,
                chart_type="bar",
            )

        assert "partner" in call_log, "Should call _ucb_select_combo_partner"
        assert "full" not in call_log, "Should NOT call _ucb_select_full_combo"

    def test_global_true_calls_full_method(self):
        """combo_global_search=True should call _ucb_select_full_combo."""
        selector = make_selector(combo_global_search=True)

        call_log: List[str] = []

        original_partner = selector._ucb_select_combo_partner
        original_full = selector._ucb_select_full_combo

        def spy_partner(primary, candidates):
            call_log.append("partner")
            return original_partner(primary, candidates)

        def spy_full(applicable_types, combo_size=2):
            call_log.append("full")
            return original_full(applicable_types, combo_size)

        selector._ucb_select_combo_partner = spy_partner
        selector._ucb_select_full_combo = spy_full

        with (
            patch(
                "src.agents.red_agent.llm_strategy.StrategyCombinator"
                ".validate_combination",
                return_value=True,
            ),
            patch(
                "src.agents.red_agent.llm_strategy.StrategyCombinator"
                ".calculate_combined_severity",
                return_value=0.5,
            ),
            patch(
                "src.agents.red_agent.llm_strategy.StrategyCombinator"
                ".get_synergistic_strategies",
                return_value=[TYPE_B],
            ),
        ):
            from src.agents.red_agent.agent import Severity

            result = selector._select_combo(
                applicable_types=[TYPE_A, TYPE_B],
                target_severity=Severity.MODERATE,
                chart_type="bar",
            )

        assert "full" in call_log, "Should call _ucb_select_full_combo"
        assert "partner" not in call_log, "Should NOT call _ucb_select_combo_partner"


# --------------------------------------------------------------------------- #
# 4. Global search can pick a combo not constrained by "primary"               #
# --------------------------------------------------------------------------- #


class TestGlobalSearchPicksAnyCombo:
    """
    Under combo_global_search=True, the selector can pick any valid pair.

    The key property of global search is that it is NOT constrained to
    "combos containing the current primary arm". This means combos like
    (TYPE_B, TYPE_C) can be selected even if TYPE_A dominates as a single arm.
    """

    def test_global_search_can_pick_combo_without_dominant_single_arm(self):
        """
        When all combos are equally untried, global search explores all of them.
        This includes combos that do NOT contain TYPE_A (the best single arm).
        """
        selector = make_selector(
            combo_global_search=True,
            ucb_use_pseudocount=True,
        )

        with patch(
            "src.agents.red_agent.llm_strategy.StrategyCombinator"
            ".validate_combination",
            return_value=True,
        ):
            selections: List[Optional[Tuple[MisleaderType, ...]]] = []
            for _ in range(500):
                result = selector._ucb_select_full_combo(
                    [TYPE_A, TYPE_B, TYPE_C, TYPE_D], combo_size=2
                )
                if result is not None:
                    selections.append(result)

        # Combos NOT containing TYPE_A should appear
        non_a_combos = [c for c in selections if TYPE_A not in c]
        assert len(non_a_combos) > 0, (
            "Global search should produce combos that do not contain TYPE_A. "
            f"Got 0 non-A combos out of {len(selections)} total."
        )

        # Specifically (TYPE_B, TYPE_C) normalized should appear
        bc_key = _normalize_combo_key((TYPE_B, TYPE_C))
        assert (
            bc_key in selections
        ), f"Expected {bc_key} to appear in global search results"

    def test_old_partner_flow_partner_must_be_from_candidates(self):
        """
        In the old (combo_global_search=False) primary→partner flow,
        _ucb_select_combo_partner ONLY returns an arm from the provided
        candidates list — which in turn only contains synergistic partners
        of the primary.

        This test verifies that the returned partner is always from the
        candidates and never the primary itself. The global-search path
        has no such constraint (any pair of applicable_types is fair game).
        """
        selector = make_selector(combo_global_search=False)

        candidates = [TYPE_B, TYPE_C, TYPE_D]
        # Run many times — all returns must be from candidates
        for _ in range(50):
            result = selector._ucb_select_combo_partner(TYPE_A, candidates)
            assert result in candidates, (
                f"_ucb_select_combo_partner should return from candidates; "
                f"got {result}"
            )
            assert result != TYPE_A, "Partner should not equal primary"
