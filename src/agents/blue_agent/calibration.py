"""Q3 (2026-05-24) — calibrated probability extraction for Blue.

Background
----------
Our VLM-based Blue outputs ``confidence: 0.XX`` as a GENERATED text token.
That value is not a real probability — it's the most-frequent token the
model has learned to emit in similar contexts. Empirically (W1 Misviz eval
on 2343 samples): 46% of all confidence outputs are exactly 0.85, 10% are
0.0, and the middle band is nearly empty (U-shape).

Recommended fix (literature: Giovannotti & Gammerman 2024 arXiv:2407.01122):
1. Make Blue's response START with "Yes" or "No"
2. Read the top-K logprobs at that first token position
3. Marginalise over the {yes, YES, " yes", " Yes", "True", "true", ...} and
   {no, NO, " no", " No", "False", "false", ...} synonyms
4. Compute ``P(misleading) = softmax([logp_no, logp_yes])[1]``
5. Optional: fit a post-hoc TemperatureScaling / IsotonicRegression on a
   held-out labelled set to reduce ECE.

This module owns the marginalisation logic and the post-hoc calibrator.
``extract_calibrated_prob(first_token_logprobs)`` is the hot-path call
used in ``LLMReasoner.reason()``.

References
----------
- Giovannotti & Gammerman 2024, arXiv:2407.01122 (yes/no logit + Venn-Abers
  beats temp-scaling on BoolQ)
- Shih et al. 2024, arXiv:2409.19817 (Adaptive Temperature Scaling)
- vLLM SamplingParams.logprobs API
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

# Marginalise across common tokenizer variants (leading-space, casing).
# Verified empirically against Qwen2.5 tokenizer.
YES_TOKEN_STRINGS = {
    "Yes",
    "yes",
    " Yes",
    " yes",
    "YES",
    " YES",
    "True",
    "true",
    " True",
    " true",
    "TRUE",
    " TRUE",
}
NO_TOKEN_STRINGS = {
    "No",
    "no",
    " No",
    " no",
    "NO",
    " NO",
    "False",
    "false",
    " False",
    " false",
    "FALSE",
    " FALSE",
}


def _logsumexp(values: list[float]) -> float:
    """Numerically-stable log-sum-exp."""
    if not values:
        return float("-inf")
    m = max(values)
    if m == float("-inf"):
        return float("-inf")
    return m + math.log(sum(math.exp(v - m) for v in values))


def extract_calibrated_prob(
    first_token_logprobs: Optional[Dict[str, float]],
    *,
    temperature: float = 1.0,
) -> Optional[float]:
    """Compute P(misleading) from yes/no marginal logits at position 0.

    Args:
        first_token_logprobs: ``{token_str: logprob}`` dict, populated by
            vllm_client.generate(*, logprobs=True). Token strings match
            the Qwen tokenizer's surface form (incl. leading space).
        temperature: post-hoc temperature scaling parameter T. Probability
            is ``softmax([logp_no, logp_yes] / T)``. Fit on held-out
            via TemperatureCalibrator.fit() then pass T to this call.

    Returns:
        Float P(misleading) in [0, 1], or None when neither family of
        tokens appears in the top-K (Blue's first token wasn't yes/no).
    """
    if not first_token_logprobs:
        return None

    yes_logps = [
        lp for tok, lp in first_token_logprobs.items() if tok in YES_TOKEN_STRINGS
    ]
    no_logps = [
        lp for tok, lp in first_token_logprobs.items() if tok in NO_TOKEN_STRINGS
    ]

    if not yes_logps and not no_logps:
        return None

    # Use log-sum-exp to marginalise across synonyms (correct way to
    # combine alternative token spellings of the same answer).
    yes_marginal = _logsumexp(yes_logps) if yes_logps else float("-inf")
    no_marginal = _logsumexp(no_logps) if no_logps else float("-inf")

    # Two-class softmax with temperature.
    if temperature <= 0:
        temperature = 1.0
    a = yes_marginal / temperature
    b = no_marginal / temperature
    m = max(a, b)
    exp_a = math.exp(a - m)
    exp_b = math.exp(b - m)
    p_yes = exp_a / (exp_a + exp_b)
    return float(p_yes)


class TemperatureCalibrator:
    """Single-scalar temperature scaling post-hoc calibrator.

    Fits T to minimise NLL on held-out (raw_logits, label) pairs. Use:
        cal = TemperatureCalibrator.fit(raw_logits, labels)
        # then at inference:
        p = extract_calibrated_prob(lp, temperature=cal.temperature)
    """

    def __init__(self, temperature: float = 1.0):
        self.temperature = float(temperature)

    @classmethod
    def fit(
        cls,
        yes_no_logit_diff: list[float],
        labels: list[int],
        *,
        n_iter: int = 200,
        lr: float = 0.05,
    ) -> "TemperatureCalibrator":
        """Fit T via gradient descent on NLL of held-out labels.

        Args:
            yes_no_logit_diff: list of ``(yes_marginal - no_marginal)``
                values from held-out predictions.
            labels: list of 0/1 ground-truth (1 = misleading).
        """
        import torch

        z = torch.tensor(yes_no_logit_diff, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.float32)
        log_T = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_T], lr=lr, max_iter=n_iter)

        def closure():
            opt.zero_grad()
            T = log_T.exp()
            logits = z / T
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            return loss

        opt.step(closure)
        T_val = float(log_T.exp().item())
        return cls(temperature=T_val)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"temperature": self.temperature}))

    @classmethod
    def load(cls, path: Path) -> "TemperatureCalibrator":
        d = json.loads(Path(path).read_text())
        return cls(temperature=float(d.get("temperature", 1.0)))


def calibration_report(probs: list[float], labels: list[int], n_bins: int = 15) -> dict:
    """Compute Brier score, ECE, and reliability table.

    Returns dict with:
        brier: float
        ece:   float (Expected Calibration Error, equal-width binning)
        bins:  list of {bin_lo, bin_hi, n, avg_pred, avg_actual, gap}
    """
    n = len(probs)
    if n == 0:
        return {"brier": 0.0, "ece": 0.0, "bins": []}
    if n != len(labels):
        raise ValueError(f"probs/labels length mismatch: {n} vs {len(labels)}")

    # Brier
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n

    # ECE (equal-width bins on [0, 1])
    bins = []
    ece = 0.0
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        if i == n_bins - 1:
            inb = [(p, y) for p, y in zip(probs, labels) if lo <= p <= hi]
        else:
            inb = [(p, y) for p, y in zip(probs, labels) if lo <= p < hi]
        if not inb:
            bins.append(
                {
                    "bin_lo": lo,
                    "bin_hi": hi,
                    "n": 0,
                    "avg_pred": 0.0,
                    "avg_actual": 0.0,
                    "gap": 0.0,
                }
            )
            continue
        avg_pred = sum(p for p, _ in inb) / len(inb)
        avg_actual = sum(y for _, y in inb) / len(inb)
        gap = abs(avg_pred - avg_actual)
        ece += (len(inb) / n) * gap
        bins.append(
            {
                "bin_lo": lo,
                "bin_hi": hi,
                "n": len(inb),
                "avg_pred": round(avg_pred, 4),
                "avg_actual": round(avg_actual, 4),
                "gap": round(gap, 4),
            }
        )
    return {"brier": round(brier, 4), "ece": round(ece, 4), "bins": bins}
