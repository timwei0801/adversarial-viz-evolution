"""Tests for the Misviz ``is_misleading`` label fix (2026-06-04).

`src/evaluation/benchmarks/misviz.py` used to hard-code ``is_misleading=True``
for every sample, so Misviz(-synth)'s ~30% normal charts were mislabelled as
positives and FPR / balanced accuracy became uncomputable. The fix derives the
label from the RAW ``misleader`` annotation list: a chart is misleading iff it
carries ≥ 1 annotation.

These tests confirm both directions on the real and synth loaders, and that a
misleading chart whose annotation happens to be unmapped is NOT relabelled
"normal" (the reason the fix uses the raw list, not the post-map list).
"""

from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.benchmarks.misviz import MisvizDataset


def _write_manifest(root: Path, use_synth: bool, items):
    sub = "misviz_synth" if use_synth else "misviz"
    fname = "misviz_synth.json" if use_synth else "misviz.json"
    d = root / "data" / sub
    d.mkdir(parents=True, exist_ok=True)
    (d / fname).write_text(json.dumps(items))
    return root


# canonical mix: 1 normal + 2 misleading (one single-, one multi-label)
_ITEMS = [
    {
        "split": "test",
        "misleader": [],
        "chart_type": ["bar chart"],
        "image_path": "img/normal.png",
    },
    {
        "split": "test",
        "misleader": ["truncated axis"],
        "chart_type": ["bar chart"],
        "image_path": "img/trunc.png",
    },
    {
        "split": "test",
        "misleader": ["3d", "misrepresentation"],
        "chart_type": ["pie chart"],
        "image_path": "img/multi.png",
    },
]


def test_real_empty_misleader_is_normal(tmp_path):
    root = _write_manifest(tmp_path, use_synth=False, items=_ITEMS)
    samples = MisvizDataset(str(root), split="test", use_synth=False).load()._samples
    assert len(samples) == 3
    assert samples[0].is_misleading is False  # empty misleader -> normal
    assert samples[1].is_misleading is True  # one annotation -> misleading
    assert samples[2].is_misleading is True  # multi annotation -> misleading
    # mapped types still populated for the positives
    assert len(samples[1].misleader_types) == 1
    assert len(samples[2].misleader_types) == 2


def test_synth_empty_misleader_is_normal(tmp_path):
    """The fix corrects the synth loader too — synth test has ~850 normal
    charts that must be labelled False to compute FPR/BalAcc."""
    root = _write_manifest(tmp_path, use_synth=True, items=_ITEMS)
    samples = MisvizDataset(str(root), split="test", use_synth=True).load()._samples
    assert [s.is_misleading for s in samples] == [False, True, True]


def test_misleading_chart_with_unmapped_type_stays_positive(tmp_path):
    """A chart annotated with an UNMAPPED misleader is still misleading.

    The fix keys on the raw annotation list, so misleader_types may be empty
    (nothing mapped) while is_misleading stays True — preventing a false
    'normal' label that the literal len(misleader_types)>0 form would produce."""
    items = [
        {
            "split": "test",
            "misleader": ["some_future_unmapped_misleader"],
            "chart_type": ["bar chart"],
            "image_path": "img/x.png",
        },
    ]
    root = _write_manifest(tmp_path, use_synth=False, items=items)
    s = MisvizDataset(str(root), split="test", use_synth=False).load()._samples[0]
    assert s.is_misleading is True  # raw annotation present -> misleading
    assert s.misleader_types == []  # but nothing mapped


def test_get_normal_and_misleading_partition(tmp_path):
    """Downstream helpers that read is_misleading partition correctly."""
    root = _write_manifest(tmp_path, use_synth=False, items=_ITEMS)
    ds = MisvizDataset(str(root), split="test", use_synth=False).load()
    assert len(ds.get_normal_samples()) == 1
    assert len(ds.get_misleading_samples()) == 2
    stats = ds.get_stats()
    assert stats["n_misleading"] == 2
    assert stats["n_normal"] == 1
