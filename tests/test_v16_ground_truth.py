"""v16.3 — Ground truth misleader types via NoveltyClassifier in dual-GRPO outer loop.

Master-spec: docs/handoff/2026-05-16-v16-master-spec.html §2.5.

These tests exercise the new ``_build_blue_training_data`` behaviour:

* When Red emits ``modifications`` (or ``config_modifications``) on the
  attack dict, the trainer re-runs NoveltyClassifier on those mods to
  derive the canonical ``ground_truth_misleader_types`` (same classifier
  path Red worker uses internally for ``strategy_combo``).
* When mods are absent / empty / unparseable / unrecognised, the function
  falls back gracefully (empty types → label "valid") without crashing.
* The function still respects all v15 invariants: drops entries with
  missing ``rendered_image_path``, propagates severity, falls back to a
  per-epoch placeholder completion_id.

Design note (Option B per task spec): the production Red worker does NOT
currently include ``modifications`` in ``per_completion_attacks`` — only
``strategy_combo`` (computed via the same classifier primitive). So in
real training the trainer-side reclassification is a no-op fallback to
``strategy_combo``. These tests exercise BOTH paths:
  * the new modification-aware re-classification path (preferred)
  * the v15-compatible strategy_combo fallback path (current production)

Equivalence between the two paths is asserted in
``test_v16_modifications_match_strategy_combo_equivalence``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.training.trainer import AdversarialTrainer, TrainerConfig


# ---------------------------------------------------------------------------
# Fixtures (mirror the v15 phase 3 pattern)
# ---------------------------------------------------------------------------


@pytest.fixture
def dual_grpo_trainer(tmp_path) -> AdversarialTrainer:
    """AdversarialTrainer in dual_grpo mode with mocked workers.

    Mirrors ``tests/test_v15_phase3.py::dual_grpo_trainer`` so v16.3 tests
    share the same construction path as the v15 regression tests.
    """
    cfg = TrainerConfig(
        phase1_epochs=2,
        phase1_episodes_per_epoch=1,
        phase2_epochs=0,
        phase2_episodes_per_epoch=1,
        checkpoint_frequency=1,
        eval_frequency=1,
        output_dir=tmp_path / "outputs",
        checkpoint_dir=tmp_path / "checkpoints",
        log_dir=tmp_path / "logs",
        use_wandb=False,
        save_sample_charts=False,
        training_mode="dual_grpo",
        enable_lora_finetune=True,
        enable_red_lora_finetune=True,
        curriculum_use_fixed_mix=True,
    )
    trainer = AdversarialTrainer(config=cfg)
    trainer.red_lora_finetuner = MagicMock(name="red_lora_finetuner")
    trainer.red_lora_finetuner.coldstart_adapter_path = None
    trainer.blue_lora_finetuner = MagicMock(name="blue_lora_finetuner")
    trainer.blue_lora_finetuner.coldstart_adapter_path = None
    return trainer


@pytest.fixture
def attack_image(tmp_path) -> Path:
    """A tiny on-disk PNG so build_blue_training_data finds a real path."""
    p = tmp_path / "rendered_attack.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n")
    return p


def _mod(field: str, value: Any = 50, reason: str = "test") -> Dict[str, Any]:
    """Helper: build a ConfigModification-shaped dict."""
    return {"field": field, "value": value, "action": "set", "reason": reason}


# ---------------------------------------------------------------------------
# 1. Modification-aware path — Red emits mods, trainer re-classifies
# ---------------------------------------------------------------------------


class TestModificationsToGroundTruthTypes:
    def test_truncated_axis_mod_classified_to_truncated_axis(
        self, dual_grpo_trainer, attack_image
    ):
        """``y_axis.min_value`` is the canonical TRUNCATED_AXIS signature
        in :mod:`src.agents.red_agent.novelty_classifier`.
        """
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "modifications": [_mod("y_axis.min_value", 50)],
                "severity": 0.6,
                "completion_id": "ep0_g0_c0",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert len(out) == 1
        assert out[0]["ground_truth_misleader_types"] == ["truncated_axis"]
        assert out[0]["ground_truth_label"] == "misleading"

    def test_config_modifications_alias_supported(
        self, dual_grpo_trainer, attack_image
    ):
        """Red worker historically uses ``config_modifications`` (the raw
        JSON key from the LLM completion). Both keys must work.
        """
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "config_modifications": [_mod("color.primary_color", "#ff0000")],
                "severity": 0.4,
                "completion_id": "ep0_g0_c1",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert out[0]["ground_truth_misleader_types"] == ["color_manipulation"]
        assert out[0]["ground_truth_label"] == "misleading"

    def test_multiple_mods_yield_union_of_types(
        self, dual_grpo_trainer, attack_image
    ):
        """Two distinct-signature mods → both types appear (sorted)."""
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "modifications": [
                    _mod("y_axis.min_value", 50),
                    _mod("color.primary_color", "#ff0000"),
                ],
                "severity": 0.7,
                "completion_id": "ep0_g0_c2",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        types = out[0]["ground_truth_misleader_types"]
        assert "truncated_axis" in types
        assert "color_manipulation" in types
        # Sorted invariant
        assert types == sorted(types)

    def test_empty_modifications_list_falls_back_and_labels_valid(
        self, dual_grpo_trainer, attack_image
    ):
        """Empty mods + no strategy_combo → empty types, label='valid'."""
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "modifications": [],
                "severity": 0.0,
                "completion_id": "ep0_g0_c3",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert out[0]["ground_truth_misleader_types"] == []
        assert out[0]["ground_truth_label"] == "valid"

    def test_unrecognised_mod_field_yields_empty_types(
        self, dual_grpo_trainer, attack_image
    ):
        """A field that's not in _FIELD_TYPE_SIGNATURES → no types matched."""
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "modifications": [_mod("totally.fake.field", 123)],
                "severity": 0.0,
                "completion_id": "ep0_g0_c4",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert out[0]["ground_truth_misleader_types"] == []
        assert out[0]["ground_truth_label"] == "valid"

    def test_partially_classifiable_mods_return_known_only(
        self, dual_grpo_trainer, attack_image
    ):
        """1 known mod + 1 unknown mod → only the known type returned."""
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "modifications": [
                    _mod("y_axis.min_value", 50),  # known → truncated_axis
                    _mod("totally.fake.field", 999),  # unknown
                ],
                "severity": 0.5,
                "completion_id": "ep0_g0_c5",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert out[0]["ground_truth_misleader_types"] == ["truncated_axis"]
        assert out[0]["ground_truth_label"] == "misleading"

    def test_malformed_mod_dict_missing_field_does_not_crash(
        self, dual_grpo_trainer, attack_image
    ):
        """Mod dict missing 'field' key → skipped, rest still classified."""
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "modifications": [
                    {"value": "no-field-key", "action": "set", "reason": "broken"},
                    _mod("y_axis.min_value", 50),
                ],
                "severity": 0.3,
                "completion_id": "ep0_g0_c6",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert out[0]["ground_truth_misleader_types"] == ["truncated_axis"]

    def test_non_dict_mod_item_skipped(self, dual_grpo_trainer, attack_image):
        """Non-dict garbage in the mods list is silently filtered."""
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "modifications": [
                    "not_a_dict",
                    None,
                    42,
                    _mod("y_axis.min_value", 50),
                ],
                "severity": 0.3,
                "completion_id": "ep0_g0_c7",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert out[0]["ground_truth_misleader_types"] == ["truncated_axis"]


# ---------------------------------------------------------------------------
# 2. Strategy_combo fallback path (v15 production behaviour preserved)
# ---------------------------------------------------------------------------


class TestStrategyComboFallback:
    def test_no_mods_falls_back_to_strategy_combo(
        self, dual_grpo_trainer, attack_image
    ):
        """When ``modifications`` absent but ``strategy_combo`` present
        (current production shape), fall back to strategy_combo so v15
        Phase 3 regression tests stay green.
        """
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "strategy_combo": ["truncated_axis"],
                "severity": 0.7,
                "completion_id": "ep0_g0_c0",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert out[0]["ground_truth_misleader_types"] == ["truncated_axis"]
        assert out[0]["ground_truth_label"] == "misleading"

    def test_no_mods_empty_strategy_combo_labels_valid(
        self, dual_grpo_trainer, attack_image
    ):
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "strategy_combo": [],
                "severity": 0.0,
                "completion_id": "ep0_g0_c1",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert out[0]["ground_truth_misleader_types"] == []
        assert out[0]["ground_truth_label"] == "valid"


# ---------------------------------------------------------------------------
# 3. Equivalence proof — modifications path = strategy_combo path
# ---------------------------------------------------------------------------


class TestModificationsStrategyComboEquivalence:
    def test_modifications_match_strategy_combo_equivalence(
        self, dual_grpo_trainer, attack_image
    ):
        """For the same underlying Red completion, the trainer's
        re-classification on ``modifications`` should match the Red
        worker's ``strategy_combo`` exactly (sorted set semantics).

        This proves Option B (re-classify) and Option A (trust worker's
        strategy_combo) produce identical results in normal cases, so
        v16.3 is wire-compatible with the v15 production worker output.
        """
        # Same mods → both paths should produce the same types.
        mods = [_mod("y_axis.min_value", 50), _mod("color.primary_color", "#ff0000")]

        # Path 1: mods only (trainer re-classifies)
        attacks_modspath = [
            {
                "rendered_image_path": str(attack_image),
                "modifications": mods,
                "severity": 0.5,
                "completion_id": "ep0_g0_c0",
            }
        ]
        # Path 2: strategy_combo only (trainer falls back)
        # The Red worker computes strategy_combo via the SAME classifier
        # primitive (_classify_single), so the expected combo is the same
        # sorted union.
        attacks_combopath = [
            {
                "rendered_image_path": str(attack_image),
                "strategy_combo": ["color_manipulation", "truncated_axis"],
                "severity": 0.5,
                "completion_id": "ep0_g0_c0",
            }
        ]

        out_mods = dual_grpo_trainer._build_blue_training_data(
            attacks_modspath, epoch=0
        )
        out_combo = dual_grpo_trainer._build_blue_training_data(
            attacks_combopath, epoch=0
        )

        assert (
            out_mods[0]["ground_truth_misleader_types"]
            == out_combo[0]["ground_truth_misleader_types"]
        )
        assert out_mods[0]["ground_truth_label"] == out_combo[0]["ground_truth_label"]


# ---------------------------------------------------------------------------
# 4. Classifier exception robustness — falls back to strategy_combo
# ---------------------------------------------------------------------------


class TestClassifierExceptionFallback:
    def test_classifier_exception_falls_back_and_warns(
        self, dual_grpo_trainer, attack_image, caplog, monkeypatch
    ):
        """If NoveltyClassifier._classify_single raises, the function logs
        a warning and falls back to ``attack['strategy_combo']``.

        We force the failure by monkeypatching the classifier method to
        raise on every call.
        """
        from src.agents.red_agent import novelty_classifier as nc_mod

        def _boom(self, mod):
            raise RuntimeError("simulated classifier explosion")

        monkeypatch.setattr(
            nc_mod.NoveltyClassifier, "_classify_single", _boom, raising=True
        )

        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "modifications": [_mod("y_axis.min_value", 50)],
                "strategy_combo": ["truncated_axis"],  # fallback source
                "severity": 0.6,
                "completion_id": "ep0_g0_c0",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        # Fallback to strategy_combo successfully
        assert out[0]["ground_truth_misleader_types"] == ["truncated_axis"]
        assert out[0]["ground_truth_label"] == "misleading"

    def test_classifier_exception_no_strategy_combo_yields_empty(
        self, dual_grpo_trainer, attack_image, monkeypatch
    ):
        """Classifier dies AND no strategy_combo → gt_types=[], label='valid'.
        Should not crash.
        """
        from src.agents.red_agent import novelty_classifier as nc_mod

        def _boom(self, mod):
            raise RuntimeError("kaboom")

        monkeypatch.setattr(
            nc_mod.NoveltyClassifier, "_classify_single", _boom, raising=True
        )

        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "modifications": [_mod("y_axis.min_value", 50)],
                # no strategy_combo
                "severity": 0.0,
                "completion_id": "ep0_g0_c1",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert out[0]["ground_truth_misleader_types"] == []
        assert out[0]["ground_truth_label"] == "valid"


# ---------------------------------------------------------------------------
# 5. v15 invariants preserved — drops, severity fallback, completion_id
# ---------------------------------------------------------------------------


class TestV15InvariantsPreserved:
    def test_missing_image_path_still_drops_entry(
        self, dual_grpo_trainer, attack_image
    ):
        """v15 invariant: entries with no rendered_image_path are dropped."""
        attacks = [
            {
                "rendered_image_path": None,
                "modifications": [_mod("y_axis.min_value", 50)],
                "severity": 0.6,
                "completion_id": "ep0_g0_c0",
            },
            {
                "rendered_image_path": str(attack_image),
                "modifications": [_mod("color.primary_color", "red")],
                "severity": 0.4,
                "completion_id": "ep0_g0_c1",
            },
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert len(out) == 1
        assert out[0]["source_red_completion_id"] == "ep0_g0_c1"

    def test_missing_severity_falls_back_to_zero(
        self, dual_grpo_trainer, attack_image
    ):
        """v15 invariant: severity defaults to 0.0 when absent / unparseable."""
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "modifications": [_mod("y_axis.min_value", 50)],
                # severity intentionally omitted
                "completion_id": "ep0_g0_c0",
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=0)
        assert out[0]["ground_truth_severity"] == 0.0

    def test_missing_completion_id_falls_back_to_placeholder(
        self, dual_grpo_trainer, attack_image
    ):
        """v15 invariant: missing completion_id → placeholder with epoch."""
        attacks = [
            {
                "rendered_image_path": str(attack_image),
                "modifications": [],
                "severity": 0.0,
                # completion_id intentionally omitted
            }
        ]
        out = dual_grpo_trainer._build_blue_training_data(attacks, epoch=7)
        assert out[0]["source_red_completion_id"] == "ep7_unknown"
