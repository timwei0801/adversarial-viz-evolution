"""
Severity enum-to-float mapping — single source of truth.

Historically this mapping was hard-coded in three places (agent.py twice,
trainer.py once), all with {SUBTLE: 0.3, MODERATE: 0.6, OBVIOUS: 0.9}.

The curriculum module computes a continuous target severity via
`initial_severity + (level-1) * severity_increment` (default 0.3/0.15),
so L2 should be 0.45. But trainer quantizes this float into the three-bucket
enum at trainer.py:1067-1072 (< 0.4 → SUBTLE, < 0.7 → MODERATE, else OBVIOUS),
then downstream code converts MODERATE back to 0.6 via the hard-coded mapping.
The net effect is that L2 severity is silently bumped from 0.45 to 0.60,
doubling the L1→L2 gap instead of the designed 1.5×.

exp5b seed 42/123 dual-seed analysis (docs/analysis/exp5b_dual_seed_report.md
Section 3) identified this amplified gap as the probable cause of combo
collapse at L2. exp5c tests whether smoothing MODERATE back to 0.45 reduces
the collapse.

Usage
-----
The default mapping preserves pre-exp5c behaviour (MODERATE=0.6):

    from src.training.severity_config import severity_to_float

Experiments that want to override the mapping call set_severity_mapping at
startup, typically from a yaml config:

    from src.training.severity_config import set_severity_mapping
    set_severity_mapping({"SUBTLE": 0.3, "MODERATE": 0.45, "OBVIOUS": 0.9})

All call sites that previously hard-coded the mapping now delegate to
severity_to_float, so this single call propagates.
"""

from __future__ import annotations

from typing import Dict

from src.agents.red_agent.agent import Severity

_DEFAULT_MAPPING: Dict[Severity, float] = {
    Severity.SUBTLE: 0.3,
    Severity.MODERATE: 0.6,
    Severity.OBVIOUS: 0.9,
}

_current_mapping: Dict[Severity, float] = dict(_DEFAULT_MAPPING)


def severity_to_float(severity: Severity) -> float:
    """Return the float severity for a Severity enum value.

    Falls back to 0.5 if the enum is unrecognised (preserves legacy
    behaviour of per-class helpers that used mapping.get(severity, 0.5)).
    """
    return _current_mapping.get(severity, 0.5)


def set_severity_mapping(mapping: Dict[str, float]) -> None:
    """Override the global enum-to-float mapping.

    Accepts string keys ("SUBTLE", "MODERATE", "OBVIOUS") for yaml-friendly
    configuration. Unknown keys raise ValueError; missing keys keep their
    current value so a partial override is possible (e.g. only remap
    MODERATE for exp5c).
    """
    global _current_mapping
    updated = dict(_current_mapping)
    for key, value in mapping.items():
        try:
            enum_key = Severity[key.upper()]
        except KeyError as exc:
            raise ValueError(
                f"Unknown severity key: {key!r} (expected one of "
                f"{[s.name for s in Severity]})"
            ) from exc
        updated[enum_key] = float(value)
    _current_mapping = updated


def reset_severity_mapping() -> None:
    """Restore the default mapping. Primarily for tests."""
    global _current_mapping
    _current_mapping = dict(_DEFAULT_MAPPING)


def get_severity_mapping() -> Dict[Severity, float]:
    """Return a copy of the current mapping (for logging / diagnostics)."""
    return dict(_current_mapping)
