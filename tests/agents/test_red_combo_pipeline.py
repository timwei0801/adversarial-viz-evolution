"""GATE B — Red mixed-architecture pipeline (Step B).

Verifies the bottom-layer pipeline: a Red decision (which misleaders + severity)
flows through the FIXED manipulator functions and yields a modified ChartConfig
(+ optionally modified data) plus a GUARANTEED multi-label aligned to the v25cls
28-head label space. Applicability gate drops nonsensical combos.

Hermetic: builds tiny in-memory tables, no GPU / no data pool / no rendering.
"""

import pandas as pd
import pytest

from src.agents.red_agent.combo_pipeline import (
    TYPE_NAMES,
    ComboSpec,
    RedComboPipeline,
    label_vector,
    oracle_mods_from_manipulation,
)
from src.data.baseline_chart import build_baseline_chart
from src.data.misleader_types import MisleaderType


def _bar_table():
    return pd.DataFrame(
        {
            "category": ["A", "B", "C", "D", "E", "F", "G", "H"],
            "value": [52.0, 58.0, 55.0, 61.0, 49.0, 64.0, 57.0, 60.0],
        }
    )


def _multi_numeric_table():
    return pd.DataFrame(
        {
            "Year": [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022],
            "revenue": [10.0, 12.0, 9.0, 15.0, 18.0, 11.0, 20.0, 22.0],
            "cost": [800.0, 820.0, 790.0, 900.0, 950.0, 810.0, 1000.0, 1100.0],
        }
    )


# --------------------------------------------------------------------------- #
# Label-space alignment
# --------------------------------------------------------------------------- #


def test_type_names_match_classifier_head():
    # the pipeline computes TYPE_NAMES directly (torch-free); assert it stays
    # byte-identical to the v25cls head's label ordering.
    pytest.importorskip("torch", reason="classifier head needs torch")
    from src.agents.blue_agent.classifier_head import MisleaderClassifierHead

    assert TYPE_NAMES == list(MisleaderClassifierHead.TYPE_NAMES)


def test_label_vector_alignment_to_28_head():
    assert len(TYPE_NAMES) == 28
    vec = label_vector(["truncated_axis", "framing_bias"])
    assert len(vec) == 28
    assert vec[TYPE_NAMES.index("truncated_axis")] == 1.0
    assert vec[TYPE_NAMES.index("framing_bias")] == 1.0
    assert sum(vec) == 2.0


def test_label_vector_ignores_unknown_label():
    vec = label_vector(["not_a_real_type"])
    assert sum(vec) == 0.0


# --------------------------------------------------------------------------- #
# Single manipulator -> guaranteed-correct label
# --------------------------------------------------------------------------- #


def test_single_manipulator_label_is_chosen_type():
    df = _bar_table()
    base = build_baseline_chart(df, "bar")
    pipe = RedComboPipeline(use_oracle=False)
    res = pipe.generate(base, df, [(MisleaderType.TRUNCATED_AXIS, 0.8)])

    assert res.labels == ["truncated_axis"]
    assert len(res.applied) == 1
    assert res.applied[0].misleader_type == "truncated_axis"
    assert res.applied[0].success
    # the chart actually changed: y-axis no longer anchored at zero
    assert res.modified_config.y_axis.min_value is not None
    assert res.modified_config.y_axis.min_value > 0
    # label vector multi-hot consistent
    assert res.label_vector[TYPE_NAMES.index("truncated_axis")] == 1.0
    assert sum(res.label_vector) == 1.0


def test_string_and_spec_coercion():
    df = _bar_table()
    base = build_baseline_chart(df, "bar")
    pipe = RedComboPipeline(use_oracle=False)
    # accept str, tuple, ComboSpec interchangeably
    res = pipe.generate(
        base,
        df,
        ["truncated_axis", ComboSpec(MisleaderType.FRAMING_BIAS, 0.5)],
    )
    assert "truncated_axis" in res.labels
    assert "framing_bias" in res.labels


# --------------------------------------------------------------------------- #
# Combo -> multi-label
# --------------------------------------------------------------------------- #


def test_combo_produces_multilabel():
    df = _bar_table()
    base = build_baseline_chart(df, "bar")
    pipe = RedComboPipeline(use_oracle=False)
    res = pipe.generate(
        base,
        df,
        [(MisleaderType.TRUNCATED_AXIS, 0.8), (MisleaderType.FRAMING_BIAS, 0.6)],
    )
    assert set(res.labels) == {"truncated_axis", "framing_bias"}
    assert sum(res.label_vector) == 2.0
    assert len(res.applied) == 2
    assert res.skipped == []


def test_duplicate_type_deduped_in_labels():
    df = _bar_table()
    base = build_baseline_chart(df, "bar")
    pipe = RedComboPipeline(use_oracle=False)
    res = pipe.generate(
        base,
        df,
        [(MisleaderType.FRAMING_BIAS, 0.5), (MisleaderType.FRAMING_BIAS, 0.7)],
    )
    assert res.labels == ["framing_bias"]
    assert sum(res.label_vector) == 1.0


# --------------------------------------------------------------------------- #
# Applicability gate
# --------------------------------------------------------------------------- #


def test_pie_plus_truncated_is_blocked():
    df = _bar_table()
    base = build_baseline_chart(df, "pie")
    assert base.chart_type == "pie"
    pipe = RedComboPipeline(use_oracle=False)
    res = pipe.generate(base, df, [(MisleaderType.TRUNCATED_AXIS, 0.9)])

    assert res.labels == []  # not generated
    assert res.applied == []
    assert len(res.skipped) == 1
    assert res.skipped[0].misleader_type == "truncated_axis"
    assert res.skipped[0].reason == "not_applicable"


def test_truncated_blocked_on_negative_data():
    # truncated axis requires positive minimum; negative data -> not applicable
    df = pd.DataFrame(
        {"category": list("ABCDEF"), "value": [-3.0, 2.0, -1.0, 4.0, -5.0, 1.0]}
    )
    base = build_baseline_chart(df, "bar")
    pipe = RedComboPipeline(use_oracle=False)
    res = pipe.generate(base, df, [(MisleaderType.TRUNCATED_AXIS, 0.8)])
    assert res.labels == []
    assert res.skipped[0].reason == "not_applicable"


def test_gate_does_not_block_applicable_after_skip():
    # a blocked manipulator must not stop later applicable ones
    df = _bar_table()
    base = build_baseline_chart(df, "pie")
    pipe = RedComboPipeline(use_oracle=False)
    res = pipe.generate(
        base,
        df,
        [(MisleaderType.TRUNCATED_AXIS, 0.9), (MisleaderType.FRAMING_BIAS, 0.6)],
    )
    assert res.labels == ["framing_bias"]
    assert len(res.skipped) == 1


# --------------------------------------------------------------------------- #
# Data-layer mutation
# --------------------------------------------------------------------------- #


def test_data_layer_manipulator_mutates_data():
    df = _bar_table()  # 8 rows
    base = build_baseline_chart(df, "bar")
    pipe = RedComboPipeline(use_oracle=False)
    res = pipe.generate(base, df, [(MisleaderType.CHERRY_PICKING, 0.95)])
    assert res.labels == ["cherry_picking"]
    assert res.data_mutated is True
    assert len(res.modified_data) < len(df)
    # original frame untouched (no in-place mutation leak)
    assert len(df) == 8


def test_config_only_manipulator_does_not_mutate_data():
    df = _bar_table()
    base = build_baseline_chart(df, "bar")
    pipe = RedComboPipeline(use_oracle=False)
    res = pipe.generate(base, df, [(MisleaderType.FRAMING_BIAS, 0.6)])
    assert res.data_mutated is False


def test_noop_repeat_not_relabeled():
    # label-correctness guard: re-applying truncated_axis (idempotent on an
    # already-truncated axis) must NOT add a second applied entry — and the
    # repeat is recorded as a no_change skip, not a silent success.
    df = _bar_table()
    base = build_baseline_chart(df, "bar")
    pipe = RedComboPipeline(use_oracle=False)
    res = pipe.generate(
        base,
        df,
        [(MisleaderType.TRUNCATED_AXIS, 0.8), (MisleaderType.TRUNCATED_AXIS, 0.8)],
    )
    assert res.labels == ["truncated_axis"]
    assert len(res.applied) == 1
    assert any(s.reason == "no_change" for s in res.skipped)


def test_noop_inverted_axis_already_reversed():
    # applying inverted_axis to an already-inverted axis is a no-op -> no label
    df = _bar_table()
    base = build_baseline_chart(df, "bar")
    base.y_axis.reversed = True  # already inverted
    pipe = RedComboPipeline(use_oracle=False)
    res = pipe.generate(base, df, [(MisleaderType.INVERTED_AXIS, 0.5)])
    assert res.labels == []
    assert res.skipped and res.skipped[0].reason == "no_change"


# --------------------------------------------------------------------------- #
# Oracle cross-check
# --------------------------------------------------------------------------- #


def test_oracle_metadata_present_for_axis_attack():
    # narrow-range positive data so truncation is genuinely severe
    df = pd.DataFrame(
        {"category": list("ABCDE"), "value": [96.0, 97.0, 98.0, 99.0, 100.0]}
    )
    base = build_baseline_chart(df, "bar")
    pipe = RedComboPipeline(use_oracle=True)
    res = pipe.generate(base, df, [(MisleaderType.TRUNCATED_AXIS, 0.9)])
    assert res.oracle is not None
    assert "severity" in res.oracle


def test_oracle_mods_adapter_emits_axis_fields():
    df = pd.DataFrame(
        {"category": list("ABCDE"), "value": [96.0, 97.0, 98.0, 99.0, 100.0]}
    )
    base = build_baseline_chart(df, "bar")
    from src.agents.red_agent.manipulators.registry import get_manipulator

    m = get_manipulator(MisleaderType.TRUNCATED_AXIS)
    mod_cfg, mod_data, result = m.apply_with_data(base, df, 0.9)
    mods = oracle_mods_from_manipulation(
        base,
        mod_cfg,
        applied=[(MisleaderType.TRUNCATED_AXIS, result)],
        orig_data=df,
        final_data=mod_data,
    )
    fields = {m_["field"] for m_ in mods}
    assert "y_axis.min_value" in fields


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
