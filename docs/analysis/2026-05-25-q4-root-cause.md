# Q4 root-cause analysis

**Date**: 2026-05-25 post-correction follow-up
**Question**: Why did Red emit 0 of the 6 new ChartConfig fields across 80 attacks in v24a's 10-epoch training, despite SFT v6 containing 1200 demonstrations of them?
**Answer**: Three independent bugs in the Red training pipeline. **None of them is model-scale.** A 7B Red would fail the same way unless these are fixed.

---

## Bug A — GRPO worker uses a hardcoded SFT-v5 system prompt that directs Red AWAY from the Q4 fields (CRITICAL)

**Location**: `src/training/lora_subprocess_worker_grpo_red.py:77-91`

The Red GRPO worker hardcodes this system prompt (verified byte-identical to SFT v5):

```
You are a visualization deception expert generating training examples for an adversarial AI system.

CRITICAL CONSTRAINTS for v5 generation:
1. DO NOT use y_axis.min_value (this is the attractor anchor we are trying to escape)
2. DO NOT use the combo `baseline + color + truncated_axis` together
3. PRIORITIZE data-layer manipulations: data.cherry_pick_keep_ratio, data.outlier_iqr_multiplier
4. Each modification must include a clear "reason" explaining why it deceives

Output format: STRICT JSON ARRAY of complete attack examples, no prose around it.
```

**The system prompt mentions exactly two dot-notation fields by name**:
- `data.cherry_pick_keep_ratio`
- `data.outlier_iqr_multiplier`

These are precisely the two non-trivial allowed-fields Red successfully emits at GRPO time:

| Field Red successfully emitted | v23a count | v24a count |
|---|---:|---:|
| `data.cherry_pick_keep_ratio` | 5 | 6 |
| `data.outlier_iqr_multiplier` | 3 | 3 |

Red is following the prompt's lead. It never had a chance to emit `scale_warp_threshold`, `binning_intervals`, etc. — the prompt never mentioned them.

**SFT v6 dataset does have a v6 system prompt** (records 360-559, the augmented Q4 demos):

```
You are a visualization deception expert generating training examples for an adversarial AI system.

Q4 (2026-05-24): four NEW field types are now part of the schema (Misviz parity):
1. y_axis.scale_warp_threshold / scale_warp_multiplier — piecewise visual axis warp (misrepresentation)
2. color.discretize_continuous / discretize_n_bins — collapse continuous color to few bins
3. data_sort_order — re-order rows ("desc", "asc", "value_max_first")
4. binning_intervals — explicit uneven histogram bin edges

PRIORITIZE these new fields in examples since they were missing from prior training data.
[...]
```

But the GRPO worker never reads from the SFT JSONL — it hardcodes the v5 prompt. So Red is trained on dual-prompt SFT data and then **deployed under only the v5 prompt** during GRPO.

**Severity**: CRITICAL. This is a 1-line fix in worker source. Without it, no SFT augmentation will ever transfer.

---

## Bug B — SFT v6 cold-start is woefully under-trained (HIGH)

Configured in `exp24a_q4_schema_pilot.yaml`:

```yaml
red_lora:
  lora_r: 4              # extremely narrow
  lora_alpha: 8          # alpha/r = 2, low scaling
  learning_rate: 0.00005 # cautious
  num_train_epochs: 1    # one pass
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 8
```

**Math**: 560 records / (2 × 8) = 35 gradient steps total. At LR 5e-5 with rank-4 LoRA on a 3B base, this is far short of what's needed to write 6 new field names into the model's vocabulary-emission distribution. Typical SFT for adding new structured-output behaviour needs 200-1000 steps.

**Direct evidence**: at **epoch 0 of GRPO** — immediately after SFT finished, before any GRPO updates — Red's first attack emits 5/5 invalid fields (`y_axis`, `color`, `data_layer`, `outlier`, `axis_truncation`). The cold-start SFT never put dot-notation into Red's output distribution at all. This rules out "GRPO catastrophic forgetting" — there was nothing to forget.

Reported SFT loss: **3.06** (final). For comparison, well-converged SFT on JSON-output tasks should land below 1.0.

**Severity**: HIGH. Fixable by bumping `num_train_epochs: 1 → 3-5` and `lora_r: 4 → 16` (still cheap).

---

## Bug C — Reward function has no signal for valid-field emission (MEDIUM)

Looking at the Red reward components (`reward.weights` + `red_diversity_bonus`/`red_subtlety_bonus`/`red_mod_count_weight`/etc.):

- `r_validity` — JSON-parseable + has `config_modifications` key (binary)
- `r_learnability` — Blue's confusion / detection probability
- `r_diversity` — DIVER Jaccard against group
- `r_mod_count` — penalises empty mods (0/0.5/1.0 for 0/1/2+ mods)
- `r_empirical_success` — track-record across episodes
- `r_input_aware` — chart-type baselined advantage

**None of these reward `n_valid_fields_in_attack / n_total_fields_in_attack`**. So a Red completion with `"field": "y_axis"` (rejected) and `"action": "lower"` gets the same r_validity as a completion with `"field": "y_axis.min_value"` and `"action": "set"`. The 84% field-rejection rate has zero gradient pressure.

**Severity**: MEDIUM. Adding a single new reward component `r_field_validity = accepted_fields / max(1, total_fields)` would create direct pressure to use dot-notation. Easy to add — needs ~15 LoC.

---

## Bug D (pre-existing) — Anti-empty penalty is too dilute (LOW)

`red_mod_count_weight: 0.15` paired with empty=0.0/single=0.5/multi=1.0:
- Penalty for emitting empty mods: -0.15 × (1.0 - 0.0) = -0.15 reward
- Reward range from other components: roughly ±1.3 each
- Net: empty-modification penalty is ~10% of effective reward magnitude

This explains the chronic **80% empty-combo rate** across v22d/v23a/v24a — Red has learned that emitting nothing is statistically safer than risking parser rejection or Blue catching its attempt.

**Severity**: LOW (won't fix Q4 by itself, but compounds with A/B/C). Bumping to 0.30-0.50 would help.

---

## Bug E (pre-existing since v15) — Red has been blind to schema since day 1

Audit across all three pilots:

| Pilot | Total field-mentions | In ALLOWED | Rejected | Rejection rate |
|---|---:|---:|---:|---:|
| v22d (no Q4) | 333 | 52 | 281 | **84%** |
| v23a (Q1, SFT v5) | 340 | 60 | 280 | **82%** |
| v24a (Q1+Q4, SFT v6) | 334 | 55 | 279 | **84%** |

Most-emitted field names across all three: `y_axis` (80-85×), `x_axis` (50-59×), `color` (50-58×), `data` (24-27×) — **all bare parent-only names that the parser rejects**. Red has been doing this since v15 and no intervention has addressed it.

This is the root of the chronic high-empty-combo problem. **Q4 was built on top of a Red pipeline that was already only 16% functional.**

**Severity**: STRUCTURAL. Bugs A/B/C/D all need to be fixed before any future Red-side intervention (Q5? larger SFT? 7B Red?) will be measurable.

---

## Does scaling Red to 7B fix this?

**No** — none of the five bugs above is a model-capacity issue. A 7B Red on this exact pipeline would:

- Still receive the hardcoded v5 system prompt → still emit `data.cherry_pick_keep_ratio` and ignore the 6 new fields
- Get the same 35-step SFT → still under-trained
- Get the same reward function → still no pressure to use dot-notation
- Get the same empty-mod penalty weight → still default to empty 80% of the time

A 7B model **might** marginally improve instruction-following discipline (more reliably reproducing SFT examples verbatim). But this is at best a 5-10pp lift on field-acceptance rate; the structural rejection from the v5 prompt + under-trained SFT remains.

The honest answer: **scaling Red to 7B is the wrong fix for Q4 failure.** The right fixes are pipeline corrections.

If you wanted to scale Red anyway for other reasons (e.g. higher attack severity, better reasoning quality), that's a separate question. But it should not be sold as "Q4's fix".

---

## Remediation plan (ranked by cost/value)

### Tier 1 — Free, fixes Q4 immediately (recommended)

**A1. Update GRPO worker system prompt** (~10 lines, 5 min):
- Change `SFT_SYSTEM_PROMPT` in `lora_subprocess_worker_grpo_red.py` to a v6-aware variant that lists ALL relevant fields (the v6 augmented prompt is a good template).
- This is the highest-ROI single change. Q4 cannot work without it.

**A2. Bump SFT v6 training depth** (config change, +2 min training cost):
- `lora_r: 4 → 16`, `num_train_epochs: 1 → 3-5`, optionally `learning_rate: 5e-5 → 1e-4`.
- Brings effective steps from 35 → 105-175 with 4× capacity. Loss should drop to <1.5.

### Tier 2 — Cheap reward shaping (15 min code, +0 GPU)

**B1. Add `r_field_validity` reward component**:
- New term: `r_field_valid = n_accepted_fields / max(1, n_total_fields)`
- Wire into per-completion reward computation in `lora_subprocess_worker_grpo_red.py`.
- Weight: start at 0.2; tune in pilot.

**B2. Bump `red_mod_count_weight: 0.15 → 0.35`** in yaml.
- Increases penalty for empty-mod default.

### Tier 3 — Structural (only if Tier 1+2 still leaves Q4 negative)

**C1. Constrained decoding**:
- Use vLLM's guided JSON mode with `ALLOWED_FIELDS` enum. Deterministically forces every emitted field to be valid.
- This is the nuclear option — zero training needed, but reduces Red's expressive freedom.

**C2. Larger SFT corpus**:
- v6 has 200 augmented records per field family. If Tier 1+2 reaches ~50% new-field emission rate but Q4 still doesn't pass, expand SFT v7 to 500-1000 records per family.

---

## Recommended test sequence

1. **Implement Tier 1 (A1 + A2)** — 10 min total.
2. **Re-train v24b** (10 ep, ~30-40 min) with the fixed system prompt + bumped SFT depth.
3. **Audit Red's epoch-0 emissions** — same script as this memo. Decision point:
   - If `>30% of fields are NEW Q4 fields` → Q4 finally testable, proceed to step 4.
   - If `<10%` → SFT is the real blocker, try Tier 2 / Tier 3 before any Misviz eval.
4. **Eval v24b on Misviz** (~3.5h). Decision point:
   - If `per-type F1 on binning_manipulation / misrepresentation / inconsistent_intervals > 0` → Q4 hypothesis confirmed at small scale; consider full 30-ep + 3-seed.
   - If still 0 → ceiling is genuinely Blue capacity; Q4 ruled out.

Total cost of a clean Q4 re-test: **~4-5h GPU + 15 min coding**. Cheaper than the v24a re-run we already did, and much more informative.

---

## What this means for the thesis

- The structural-ceiling thesis still holds, but Q4 is not (yet) one of its supporting legs. The supporting evidence is v22 + W1+W2 + the cross-adapter Blue-side per-type F1=0 finding.
- The Bug A / B finding is itself thesis-grade material: a documented case of cold-start SFT failing to transfer under-trained behaviour into RL deployment because the inference-time system prompt diverged from the training-time system prompt. This is a real, citable lesson about the cold-start → RL handoff.
- If we run the Tier 1 fix and v24b PASSES → strong positive result that recovers the original optimization goal. If v24b STILL FAILS → that's the cleanest ceiling-confirmation Q4 could produce.

Either outcome is a thesis-grade finding. Both are cheaper to obtain than the original v24a we ran.
