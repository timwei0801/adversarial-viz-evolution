"""Tests for the explainable 28-dim per-type evidence exposed in /critique.

Covers TASK A (2026-06-03): ``blue_inference_server_head._build_head_evidence``
exposes the head's full 28-dim per-type probabilities (``per_type``) and a
top-5 ranking (``top_k``) WITHOUT changing the existing
``confidence`` / ``detected`` / ``top_type`` values.

GATE A is encoded directly:
  * test_per_type_and_top_k_shape       — per_type has 28 keys, top_k has ≤ 5
  * test_confidence_equals_max_per_type — confidence == max(per_type.values())
  * test_top_type_equals_top_k_first    — top_type == top_k[0][0]
  * test_byte_identical_to_legacy_argmax — confidence/detected/top_type are
        bit-for-bit identical to the old inline probs.argmax() logic
  * test_pure_helper_on_plain_list      — helper needs no torch (purity)
  * test_top_k_clamped_to_n             — top_k clamps to N_TYPES
  * test_fallback_branches_expose_empty_evidence — fallback dicts carry
        per_type={}/top_k=[] and keep fallback=True

All tests are pure-Python, CPU-only — the head MLP runs on CPU and the
7B vision encoder is never loaded.
"""

from __future__ import annotations

import inspect

import pytest

torch = pytest.importorskip("torch")

from src.agents.blue_agent.classifier_head import MisleaderClassifierHead  # noqa: E402
from src.training.blue_inference_server_head import (  # noqa: E402
    HeadInferenceServer,
    _build_head_evidence,
)


def _head_probs(seed: int = 0):
    """Run the real (tiny) classifier head on a random feature, CPU-only.

    Returns ``(probs_1d_tensor, head)``. Forward runs under ``no_grad`` to
    mirror the server's inference path exactly (and to silence the grad-on-
    float() warning)."""
    torch.manual_seed(seed)
    head = MisleaderClassifierHead(hidden_dim=64, mlp_dim=16)
    head.eval()
    feat = torch.randn(1, 64)
    with torch.no_grad():
        probs = head.forward(feat).squeeze(0)
    return probs, head


# --------------------------------------------------------------------------- #
# shape / contract
# --------------------------------------------------------------------------- #
def test_per_type_and_top_k_shape():
    """per_type has all 28 head types; top_k is a descending list of ≤ 5."""
    probs, head = _head_probs(seed=1)
    ev = _build_head_evidence(probs, head.type_names, threshold=0.5)

    assert set(ev["per_type"].keys()) == set(head.type_names)
    assert len(ev["per_type"]) == MisleaderClassifierHead.N_TYPES == 28
    assert all(isinstance(v, float) for v in ev["per_type"].values())

    assert isinstance(ev["top_k"], list)
    assert 0 < len(ev["top_k"]) <= 5
    # each entry is [type_name, prob]; descending by prob
    for name, prob in ev["top_k"]:
        assert name in head.type_names
        assert isinstance(prob, float)
    probs_in_order = [p for _, p in ev["top_k"]]
    assert probs_in_order == sorted(probs_in_order, reverse=True)


def test_confidence_equals_max_per_type():
    """confidence is exactly the max over the 28 sigmoids — exposure only,
    no recomputation."""
    probs, head = _head_probs(seed=2)
    ev = _build_head_evidence(probs, head.type_names, threshold=0.5)
    assert ev["confidence"] == max(ev["per_type"].values())


def test_top_type_equals_top_k_first():
    """top_type is the highest-probability type == top_k[0]."""
    probs, head = _head_probs(seed=3)
    ev = _build_head_evidence(probs, head.type_names, threshold=0.5)
    assert ev["top_type"] == ev["top_k"][0][0]
    assert ev["per_type"][ev["top_type"]] == ev["confidence"]


@pytest.mark.parametrize("seed", [0, 1, 2, 7, 42, 123])
@pytest.mark.parametrize("threshold", [0.3, 0.4, 0.5, 0.8])
def test_byte_identical_to_legacy_argmax(seed, threshold):
    """confidence/detected/top_type must be BIT-FOR-BIT identical to the
    legacy inline ``probs.argmax()`` logic that existed before per_type/top_k
    were added. This is the core GATE A guarantee: pure exposure, no score
    change."""
    probs, head = _head_probs(seed=seed)

    # --- legacy inline computation (verbatim from the pre-change code) ---
    legacy_max_idx = int(probs.argmax().item())
    legacy_conf = float(probs[legacy_max_idx].item())
    legacy_top_type = head.type_names[legacy_max_idx]
    legacy_detected = legacy_conf >= threshold

    ev = _build_head_evidence(probs, head.type_names, threshold=threshold)

    assert ev["confidence"] == legacy_conf
    assert ev["detected"] == legacy_detected
    assert ev["top_type"] == legacy_top_type
    # type_scores retained for the label-aware reward consumer, == per_type
    assert ev["type_scores"] == ev["per_type"]
    assert ev["type_scores"][legacy_top_type] == legacy_conf


def test_pure_helper_on_plain_list():
    """Helper is pure (no torch needed): a deterministic one-hot-ish vector
    resolves to the expected argmax/top_k. Also proves first-max tie-breaking
    matches the type_names ordering."""
    names = [f"t{i}" for i in range(28)]
    probs = [0.1] * 28
    probs[3] = 0.97  # unique max at index 3
    probs[10] = 0.5  # second highest
    ev = _build_head_evidence(probs, names, threshold=0.5, top_k=5)

    assert ev["top_type"] == "t3"
    assert ev["confidence"] == 0.97
    assert ev["detected"] is True
    assert ev["per_type"]["t3"] == 0.97
    assert ev["top_k"][0] == ["t3", 0.97]
    assert ev["top_k"][1] == ["t10", 0.5]
    assert len(ev["per_type"]) == 28

    # tie at the max → first index wins (matches torch.argmax + stable sort)
    tied = [0.9, 0.9, 0.1]
    ev2 = _build_head_evidence(tied, ["a", "b", "c"], threshold=0.5)
    assert ev2["top_type"] == "a"
    assert ev2["top_k"][0][0] == "a"


def test_top_k_clamped_to_n():
    """top_k larger than N_TYPES is clamped; a smaller top_k is honoured."""
    probs, head = _head_probs(seed=5)
    ev_big = _build_head_evidence(probs, head.type_names, threshold=0.5, top_k=99)
    assert len(ev_big["top_k"]) == MisleaderClassifierHead.N_TYPES
    ev_small = _build_head_evidence(probs, head.type_names, threshold=0.5, top_k=3)
    assert len(ev_small["top_k"]) == 3


def test_fallback_branches_expose_empty_evidence():
    """Both keyword-fallback return paths (no-image and head-raised) must
    carry per_type={} / top_k=[] and keep fallback=True so downstream can tell
    a heuristic apart from a real head judgement."""
    src = inspect.getsource(HeadInferenceServer._score_callable)
    # two fallback branches, each adding the empty-evidence keys
    assert src.count('"per_type": {}') == 2
    assert src.count('"top_k": []') == 2
    # the fallback flag is still set on those branches
    assert src.count('"fallback": True') == 2
    # the success path exposes the populated evidence keys
    assert '"per_type": evidence["per_type"]' in src
    assert '"top_k": evidence["top_k"]' in src
