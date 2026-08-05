"""Tests for src.training.severity_config — the single source of truth
for Severity enum → float mapping, introduced for exp5c.

Scope:
- Default mapping preserves pre-exp5c behaviour (SUBTLE/MODERATE/OBVIOUS
  = 0.3/0.6/0.9). Any regression here silently breaks exp5 and exp5b
  reproducibility.
- set_severity_mapping supports partial overrides (exp5c only touches
  MODERATE) and rejects unknown keys.
- All three legacy `_severity_to_float` call sites delegate to this
  module, so overriding here propagates without touching code.
"""

import pytest

from src.agents.red_agent.agent import RedAgent, RuleBasedSelector, Severity
from src.training.severity_config import (
    get_severity_mapping,
    reset_severity_mapping,
    set_severity_mapping,
    severity_to_float,
)


@pytest.fixture(autouse=True)
def _reset_mapping_after_each_test():
    """Ensure global mapping returns to defaults between tests."""
    yield
    reset_severity_mapping()


def test_default_mapping_matches_legacy_values():
    assert severity_to_float(Severity.SUBTLE) == 0.3
    assert severity_to_float(Severity.MODERATE) == 0.6
    assert severity_to_float(Severity.OBVIOUS) == 0.9


def test_unknown_severity_falls_back_to_default():
    # Passing a non-Severity sentinel exercises the .get(..., 0.5) path
    # that the legacy helpers relied on. A real Severity enum always hits
    # a known key.
    class _Stub:
        pass

    assert severity_to_float(_Stub()) == 0.5


def test_full_mapping_override_applies_all_keys():
    set_severity_mapping({"SUBTLE": 0.2, "MODERATE": 0.45, "OBVIOUS": 0.8})
    assert severity_to_float(Severity.SUBTLE) == 0.2
    assert severity_to_float(Severity.MODERATE) == 0.45
    assert severity_to_float(Severity.OBVIOUS) == 0.8


def test_partial_override_keeps_unspecified_keys():
    # This is the exp5c shape: only MODERATE changes.
    set_severity_mapping({"MODERATE": 0.45})
    assert severity_to_float(Severity.SUBTLE) == 0.3
    assert severity_to_float(Severity.MODERATE) == 0.45
    assert severity_to_float(Severity.OBVIOUS) == 0.9


def test_override_is_case_insensitive():
    set_severity_mapping({"moderate": 0.5})
    assert severity_to_float(Severity.MODERATE) == 0.5


def test_unknown_key_raises_value_error():
    with pytest.raises(ValueError, match="Unknown severity key"):
        set_severity_mapping({"EXTREME": 1.5})


def test_reset_restores_defaults():
    set_severity_mapping({"MODERATE": 0.45})
    assert severity_to_float(Severity.MODERATE) == 0.45
    reset_severity_mapping()
    assert severity_to_float(Severity.MODERATE) == 0.6


def test_get_mapping_returns_copy_not_live_reference():
    snapshot = get_severity_mapping()
    snapshot[Severity.MODERATE] = 99.0
    # Mutating the returned dict must not leak into the global state.
    assert severity_to_float(Severity.MODERATE) == 0.6


def test_redagent_helper_delegates_to_global_mapping():
    # RedAgent._severity_to_float is a staticmethod that must now pull
    # from the global mapping rather than its old hard-coded dict.
    set_severity_mapping({"MODERATE": 0.45})
    assert RedAgent._severity_to_float(Severity.MODERATE) == 0.45


def test_rule_based_selector_helper_delegates_to_global_mapping():
    # RuleBasedSelector has its own _severity_to_float (instance method).
    # BanditStrategySelector inherits from it, so this single check
    # covers the bandit path too.
    set_severity_mapping({"MODERATE": 0.45})
    selector = RuleBasedSelector()
    assert selector._severity_to_float(Severity.MODERATE) == 0.45
