"""V25-B2 classifier head — frozen-encoder + sigmoid head.

Replaces the generative-JSON Blue with a deterministic multi-label classifier
on top of a frozen Qwen2.5-VL-7B vision encoder. Each of the 28 MisleaderType
values gets one independent sigmoid output.

Architecture (per ``docs/research/2026-05-28-literature-scan.md`` TL;DR #1
and user spec):
  vision_features (B, hidden_dim)  — frozen encoder mean-pooled
    → Linear(hidden_dim → mlp_dim)
    → ReLU
    → Dropout(p_dropout)
    → Linear(mlp_dim → N_TYPES)
    → Sigmoid (per-class independent)

Why this exists: the v17-v25f generative pipeline collapsed Blue's
confidence into a bimodal {low-mode, high-mode} distribution because the
SFT data hard-coded near-extreme values. v25f re-confirmed this with a
new tighter collapse ({0.093, 0.7}). A classifier head trained with
straight BCE on Misviz ground-truth labels avoids the LM's token-output
prior altogether — every score is a continuous probability by
construction.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from src.data.misleader_types import MisleaderType


class MisleaderClassifierHead(nn.Module):
    """MLP + sigmoid head over frozen vision features.

    Attributes:
        N_TYPES: number of misleader types (= len(MisleaderType))
        type_names: stable ordering of MisleaderType values
    """

    # Class-level constant; instances share the same MisleaderType vocabulary
    N_TYPES: int = len(MisleaderType)
    TYPE_NAMES: List[str] = [t.value for t in MisleaderType]

    def __init__(
        self,
        hidden_dim: int = 3584,
        mlp_dim: int = 1024,
        p_dropout: float = 0.1,
    ) -> None:
        """
        Args:
            hidden_dim: vision encoder output width. Qwen2.5-VL-7B uses
                3584 by default. Override after probing actual model output.
            mlp_dim: hidden width of the MLP intermediate layer
                (Misviz paper Appendix M uses 1024).
            p_dropout: dropout probability on the intermediate activation.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mlp_dim = mlp_dim
        # Pre-sigmoid logits layer kept separate so we can return raw logits
        # for BCEWithLogitsLoss (numerically more stable than BCELoss).
        self.fc1 = nn.Linear(hidden_dim, mlp_dim)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(p_dropout)
        self.fc2 = nn.Linear(mlp_dim, self.N_TYPES)
        self.type_names = list(self.TYPE_NAMES)

    @property
    def type_to_index(self) -> Dict[str, int]:
        """Map type name → output index."""
        return {name: i for i, name in enumerate(self.type_names)}

    def forward_logits(self, vision_features: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits (pre-sigmoid).

        Use with ``nn.BCEWithLogitsLoss`` for numerical stability during
        training.

        Args:
            vision_features: ``(B, hidden_dim)`` tensor.
        Returns:
            ``(B, N_TYPES)`` logits.
        """
        x = self.fc1(vision_features)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """Forward pass returning sigmoid probabilities (post-sigmoid).

        Args:
            vision_features: ``(B, hidden_dim)`` tensor.
        Returns:
            ``(B, N_TYPES)`` tensor with each value in [0, 1].
        """
        return torch.sigmoid(self.forward_logits(vision_features))

    def predict(
        self,
        vision_features: torch.Tensor,
        threshold: float = 0.5,
    ) -> List[Dict[str, float]]:
        """Convenience: per-sample dict of {type_name: score}.

        Args:
            vision_features: ``(B, hidden_dim)`` tensor.
            threshold: kept for API symmetry; consumer applies threshold.

        Returns:
            List of length ``B``, each entry a ``{type_name: float}`` dict
            with all N_TYPES keys populated.
        """
        self.eval()
        with torch.no_grad():
            scores = self.forward(vision_features)
        scores_cpu = scores.detach().cpu()
        out: List[Dict[str, float]] = []
        for i in range(scores_cpu.shape[0]):
            row = {
                self.type_names[j]: float(scores_cpu[i, j]) for j in range(self.N_TYPES)
            }
            out.append(row)
        return out

    @staticmethod
    def build_targets(
        gt_types_batch: List[List[str]],
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Build a (B, N_TYPES) target tensor from a batch of GT type lists.

        Args:
            gt_types_batch: list of length B, each entry a list of
                misleader type-value strings (must be in ``TYPE_NAMES``).
            device: target device.

        Returns:
            ``(B, N_TYPES)`` float tensor of {0, 1}.
        """
        b = len(gt_types_batch)
        type_to_idx = {
            name: i for i, name in enumerate(MisleaderClassifierHead.TYPE_NAMES)
        }
        t = torch.zeros((b, MisleaderClassifierHead.N_TYPES), dtype=torch.float32)
        for i, gts in enumerate(gt_types_batch):
            for g in gts:
                idx = type_to_idx.get(g)
                if idx is not None:
                    t[i, idx] = 1.0
        return t.to(device)


__all__ = ["MisleaderClassifierHead"]
