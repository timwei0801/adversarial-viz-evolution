# Task A — Expose Blue's 28-dim per-type evidence in `/critique`

**Date:** 2026-06-03
**Branch:** `feature/v25-oracle-input-relative-severity`
**Scope:** zero-risk, additive-only. **No model weights, no retraining, no inference-score change.**

## Goal

`HeadInferenceServer`'s `/critique` endpoint returned only `(confidence, detected,
top_type)` (plus `type_scores`, added in a prior commit). The head already computes
the full 28-dim per-type sigmoid vector, so every judgement *can* be made
explainable at zero cost. This task exposes that evidence — `per_type` (all 28
name→prob) and `top_k` (top-5 descending) — **without touching the algorithm** for
`confidence` / `detected` / `top_type`.

## What changed

`src/training/blue_inference_server_head.py` only:

1. **New pure helper `_build_head_evidence(probs, type_names, threshold, *, top_k=5)`**
   (module-level, deterministic, no model/IO → unit-testable on CPU). It reproduces
   the legacy `probs.argmax()` logic bit-for-bit and *adds* `per_type` + `top_k`.
   - `confidence = max` over the 28 sigmoids (unchanged).
   - `detected = confidence >= threshold` (unchanged).
   - `top_type` = argmax type, **first-max tie-break** — identical to `torch.argmax`
     *and* to a stable descending sort, so `top_type == top_k[0][0]` always holds.
   - `per_type` = `{type_name: float(prob)}` for all 28 types.
   - `top_k` = descending `[[type_name, prob], ...]`, clamped to `len(type_names)`.
   - `type_scores` retained (== `per_type`) — see "callsite audit" below.

2. **Success path** now delegates to the helper and returns the two extra keys
   (`per_type`, `top_k`) alongside the unchanged ones. The `probs.argmax()` /
   `float(probs[idx].item())` math is now inside the helper, byte-identical.

3. **Both keyword-fallback paths** (no-image render fail; head forward raised) now
   return `"per_type": {}` and `"top_k": []`, and still set `"fallback": True` so
   downstream can distinguish a heuristic from a real head judgement.

## Callsite audit (will extra keys break any reader?)

The endpoint contract is validated in exactly one place
([lora_subprocess_worker_grpo_red.py:726-728](../../src/training/lora_subprocess_worker_grpo_red.py#L726-L728)):

```python
result = json.loads(resp.read().decode("utf-8"))
if not isinstance(result, dict) or "confidence" not in result:
    raise ValueError(f"Unexpected server response: {result!r}")
return result
```

→ accepts **any** additional keys; the only requirement is a dict containing
`confidence`. Every reader of the response uses defensive access:

| File:line | Reads | Pattern |
|---|---|---|
| `lora_subprocess_worker_grpo_red.py:867` | `type_scores` | `.get("type_scores")` + `isinstance` |
| `lora_subprocess_worker_grpo_red.py:874,1030,1298` | `confidence` | `.get` / `"confidence" in result` then `[...]` |
| `lora_subprocess_worker_grpo_red.py:1027,1295,1772,1804` | `fallback` | `.get("fallback", True)` |
| `blue_reward.py:150` | `confidence` | `.get("confidence", 0.5)` |
| `agents/blue_agent/reasoner.py:271,376` | `confidence` | `.get("confidence", 0.5)` |
| `lora_subprocess_worker_grpo_blue.py:155` | `confidence` | `.get("confidence")` |

No pydantic model, jsonschema, dataclass `__init__`, `.keys()` assertion, or
`result.update(...)` re-validation anywhere. **Verdict: adding `per_type`/`top_k`
is backward-compatible — zero KeyError / schema-rejection risk.**

`type_scores` is a *live consumer* (label-aware learnability reward,
`lora_subprocess_worker_grpo_red.py:867-871` indexes `type_scores[true_label]`), so
it is **kept** (now sourced from the same helper, content-identical).

## GATE A — verdict: **PASS**

| Criterion | Result |
|---|---|
| Existing tests green (no regression) | **PASS** — my edit adds 0 new failures. `tests/training/test_red_combo_mode.py` (15, the `type_scores` consumer) all green; `tests/test_v14_real_blue.py` is 7 pass / 2 fail **both with and without my edit** (verified by stashing) — the 2 failures are a pre-existing `_make_reward_fn` arity drift, unrelated to this task. |
| New tests prove `confidence`/`detected`/`top_type` byte-identical | **PASS** — `test_byte_identical_to_legacy_argmax` (24 parametrized cases over 6 seeds × 4 thresholds) asserts helper output `==` verbatim legacy `probs.argmax()` computation. |
| `per_type` 28-dim, `top_k` ≤ 5 output normally | **PASS** — `test_per_type_and_top_k_shape`, `test_confidence_equals_max_per_type`, `test_top_type_equals_top_k_first`, plus clamp/purity/fallback-contract tests. |

New test file `tests/test_blue_evidence_head.py`: **30 passed** (CPU-only — the
tiny classifier-head MLP runs without the 7B encoder; no GPU).

## Net effect

Pure observability gain. Same images → same `confidence`/`detected`/`top_type`;
the reward gradient is untouched. Downstream tooling (and any future
explainability/eval consumer) can now read the head's full per-type belief and a
ranked short-list straight off `/critique`.
