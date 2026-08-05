"""Unit tests for src/agents/blue_agent/classifier_head.py."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="server-side training dep")
import torch.nn as nn  # noqa: E402

from src.agents.blue_agent.classifier_head import MisleaderClassifierHead


class TestForwardShape:
    def test_forward_shape_default(self):
        head = MisleaderClassifierHead(hidden_dim=3584)
        x = torch.randn(4, 3584)
        out = head(x)
        assert out.shape == (4, head.N_TYPES)

    def test_forward_logits_shape(self):
        head = MisleaderClassifierHead(hidden_dim=3584)
        x = torch.randn(2, 3584)
        logits = head.forward_logits(x)
        assert logits.shape == (2, head.N_TYPES)

    def test_custom_hidden_dim(self):
        head = MisleaderClassifierHead(hidden_dim=1536)
        x = torch.randn(3, 1536)
        out = head(x)
        assert out.shape == (3, head.N_TYPES)

    def test_n_types_matches_enum(self):
        head = MisleaderClassifierHead(hidden_dim=3584)
        from src.data.misleader_types import MisleaderType

        assert head.N_TYPES == len(MisleaderType)
        assert len(head.type_names) == head.N_TYPES
        assert head.type_names[0] == "truncated_axis"


class TestSigmoidRange:
    def test_output_in_unit_interval(self):
        head = MisleaderClassifierHead(hidden_dim=3584)
        # Use extreme inputs to test boundary behavior
        x = torch.randn(16, 3584) * 100
        out = head(x)
        assert torch.all(out >= 0.0), f"min: {out.min()}"
        assert torch.all(out <= 1.0), f"max: {out.max()}"

    def test_logits_are_unbounded(self):
        head = MisleaderClassifierHead(hidden_dim=3584)
        x = torch.randn(16, 3584) * 100
        logits = head.forward_logits(x)
        # Logits should NOT be bounded
        assert float(logits.max()) > 5.0 or float(logits.min()) < -5.0

    def test_forward_equals_sigmoid_of_logits(self):
        head = MisleaderClassifierHead(hidden_dim=3584)
        x = torch.randn(2, 3584)
        head.eval()  # disable dropout
        with torch.no_grad():
            logits = head.forward_logits(x)
            probs_direct = head(x)
        probs_via_sigmoid = torch.sigmoid(logits)
        assert torch.allclose(probs_direct, probs_via_sigmoid, atol=1e-6)


class TestLoss:
    def test_bce_with_logits_loss(self):
        head = MisleaderClassifierHead(hidden_dim=3584)
        head.eval()
        x = torch.randn(4, 3584)
        logits = head.forward_logits(x)
        targets = torch.tensor(
            [
                [1.0] + [0.0] * (head.N_TYPES - 1),  # one positive
                [0.0] * head.N_TYPES,  # all clean
                [1.0, 1.0] + [0.0] * (head.N_TYPES - 2),  # two positive
                [0.0] * head.N_TYPES,
            ]
        )
        loss_fn = nn.BCEWithLogitsLoss()
        loss = loss_fn(logits, targets)
        assert torch.isfinite(loss)
        # untrained, should be close to ln(2) but not exactly
        assert 0.1 < float(loss) < 5.0, f"loss = {float(loss)}"

    def test_gradient_flows(self):
        head = MisleaderClassifierHead(hidden_dim=3584)
        head.train()
        x = torch.randn(4, 3584)
        logits = head.forward_logits(x)
        targets = torch.zeros_like(logits)
        targets[0, 0] = 1.0
        loss = nn.BCEWithLogitsLoss()(logits, targets)
        loss.backward()
        assert head.fc2.weight.grad is not None
        assert float(head.fc2.weight.grad.abs().sum()) > 0
        assert head.fc1.weight.grad is not None
        assert float(head.fc1.weight.grad.abs().sum()) > 0


class TestPredict:
    def test_predict_returns_list_of_dicts(self):
        head = MisleaderClassifierHead(hidden_dim=3584)
        x = torch.randn(3, 3584)
        preds = head.predict(x)
        assert isinstance(preds, list)
        assert len(preds) == 3
        for d in preds:
            assert isinstance(d, dict)
            assert len(d) == head.N_TYPES
            assert all(0.0 <= v <= 1.0 for v in d.values())

    def test_predict_keys_match_type_names(self):
        head = MisleaderClassifierHead(hidden_dim=3584)
        x = torch.randn(1, 3584)
        preds = head.predict(x)
        assert set(preds[0].keys()) == set(head.type_names)


class TestBuildTargets:
    def test_empty_batch(self):
        targets = MisleaderClassifierHead.build_targets([[], [], []])
        assert targets.shape == (3, MisleaderClassifierHead.N_TYPES)
        assert float(targets.sum()) == 0.0

    def test_single_positive(self):
        targets = MisleaderClassifierHead.build_targets([["truncated_axis"]])
        assert targets.shape == (1, MisleaderClassifierHead.N_TYPES)
        assert float(targets.sum()) == 1.0
        assert float(targets[0, 0]) == 1.0  # truncated_axis is first

    def test_multi_label(self):
        targets = MisleaderClassifierHead.build_targets(
            [["truncated_axis", "inverted_axis"]]
        )
        assert float(targets.sum()) == 2.0
        assert float(targets[0, 0]) == 1.0  # truncated_axis
        assert float(targets[0, 1]) == 1.0  # inverted_axis

    def test_unknown_type_ignored(self):
        targets = MisleaderClassifierHead.build_targets(
            [["truncated_axis", "not_a_real_type"]]
        )
        assert float(targets.sum()) == 1.0

    def test_device_argument(self):
        targets = MisleaderClassifierHead.build_targets(
            [["truncated_axis"]], device="cpu"
        )
        assert targets.device.type == "cpu"


class TestTypeIndex:
    def test_type_to_index_round_trip(self):
        head = MisleaderClassifierHead(hidden_dim=3584)
        for name in head.type_names:
            idx = head.type_to_index[name]
            assert head.type_names[idx] == name

    def test_n_types_is_28(self):
        # Sanity: per project state 2026-05-28
        assert MisleaderClassifierHead.N_TYPES == 28
