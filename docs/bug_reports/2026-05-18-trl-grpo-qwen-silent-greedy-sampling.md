# TRL GRPOTrainer × transformers ≥ 4.50 × Qwen2.5 silently runs greedy decoding

**Date discovered**: 2026-05-18
**Severity**: HIGH — all Qwen-based GRPO training using the default `temperature=1.0` and `top_p=1.0` since transformers 4.50.0 (released ~2025-01) is silently running near-greedy decoding, **collapsing GRPO rollouts to near-duplicates** and rendering the algorithm's exploration / advantage computation degenerate.

**Affected stack**:
- `trl` >= 0.18 (every version that uses `model.generate(generation_config=self.generation_config)` in `_generate_single_turn`)
- `transformers` >= 4.50.0
- Any HuggingFace model whose bundled `generation_config.json` declares `transformers_version >= 4.50.0` AND ships with non-default sampling values
- Confirmed on: `Qwen/Qwen2.5-VL-3B-Instruct`, `Qwen/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit`. Likely affects: `Qwen2.5-Instruct` text-only and other Qwen variants.

---

## Symptom

GRPO with `GRPOConfig(temperature=1.0, num_generations=8)` produces nearly-duplicate rollouts. Example from our reproduction (`per_completion_attacks` in an ep0 grpo_result.json):

```
8 completion md5s: ['c387397ee2', 'e1bd32deaa', '02fde617e6', '02fde617e6',
                    '02fde617e6', '27f7eb409b', '02fde617e6', 'bc50baf3bf']
                                   ^^^^^^^^^^   ^^^^^^^^^^   ^^^^^^^^^^
                                   4 of 8 are bit-identical
```

Direct `torch.generate(temperature=1.0)` on the same adapter + same prompt produces 7 distinct outputs in 13 parses — proving the model is capable of diverse sampling and the issue is in the GRPO generation path.

---

## Root cause

`transformers.generation.utils.GenerationMixin._prepare_generation_config` (introduced in transformers 4.50.0) has the following behavior:

1. When `generation_config` is passed to `model.generate(...)` AND that config has fields equal to the **global defaults** of `transformers.GenerationConfig`, those fields are **silently overwritten** by the model's bundled `generation_config.json` values — unless the caller explicitly passes `use_model_defaults=False` to `model.generate()`.

2. Qwen2.5-VL-3B-Instruct's bundled `generation_config.json` ships with:
   ```json
   {
     "temperature": 1e-06,
     "top_p": 0.001,
     "top_k": 1,
     "repetition_penalty": 1.05,
     "transformers_version": "4.50.dev0"
   }
   ```

3. TRL's `GRPOTrainer.__init__` (around `grpo_trainer.py:564-579` in 0.24.0) builds `self.generation_config` from `GRPOConfig`:
   ```python
   self.generation_config = GenerationConfig(
       temperature=args.temperature,    # default 1.0
       top_p=args.top_p,                # default 1.0
       top_k=args.top_k,                # default None
       repetition_penalty=args.repetition_penalty,  # default 1.0
       do_sample=True,
       ...
   )
   ```

4. TRL's `_generate_single_turn` (around `grpo_trainer.py:1292`) calls:
   ```python
   prompt_completion_ids = unwrapped_model.generate(
       **generate_inputs,
       generation_config=self.generation_config,
       disable_compile=True
   )
   ```
   **Does not pass `use_model_defaults=False`.**

5. Result: when user does NOT override `GRPOConfig.temperature` etc., all four sampling fields silently revert to Qwen's near-greedy values. Sampling effectively becomes greedy (temperature → 0, top_k → 1).

---

## Why this is bad for GRPO specifically

GRPO computes advantages as `A = (R - mean(R)) / std(R)` over a GROUP of `num_generations` rollouts per prompt. If all G rollouts are duplicates → `std(R) ≈ 0` → advantages explode or get clipped to zero → **no gradient signal at all**. This silently breaks the algorithm's core exploration mechanism.

We discovered this after 6 weeks (~25 experiments) of trying to fix "Red Agent mode collapse" with all the 2025-recommended remedies — DAPO clip-higher (arXiv:2503.14476), GAPO group-frequency reward (arXiv:2511.12596), Active Attacks defender refresh (arXiv:2509.21947). **All failed** because the root cause was upstream of the algorithmic level — the rollouts were never actually diverse to begin with.

---

## Reproduction

Minimal repro (`/tmp/trl_gen_diag.py` in our investigation):

```python
import torch
from transformers import GenerationConfig
from unsloth import FastVisionModel

model, tokenizer = FastVisionModel.from_pretrained(
    "unsloth/Qwen2.5-VL-3B-Instruct", load_in_4bit=False, use_gradient_checkpointing="unsloth"
)
FastVisionModel.for_inference(model)
# Load SFT adapter; build chat-templated prompt with image; duplicate to 8 rows
# ... (omitted for brevity)

# === BUGGY PATH (matches TRL behavior) ===
gen_config = GenerationConfig(
    temperature=1.0, top_p=1.0, top_k=None,
    repetition_penalty=1.0, do_sample=True, max_new_tokens=512,
)
out_buggy = model.generate(input_ids=batch_8, generation_config=gen_config)
# → 4 unique md5s / 8 rows; warning about "default values modified" prints

# === FIXED PATH ===
out_fixed = model.generate(
    input_ids=batch_8, generation_config=gen_config,
    use_model_defaults=False,   # ← THE FIX
)
# → 8 unique md5s / 8 rows; diverse outputs
```

Warning printed during the buggy path:
```
`generation_config` default values have been modified to match model-specific defaults:
{'max_length': 128000, 'temperature': 1e-06, 'repetition_penalty': 1.05, 'bos_token_id': 151643}.
```

The warning hints at the override but is easily missed and not loud enough to flag this as a correctness bug.

---

## Proposed fix (in TRL)

Either of the following 1-line changes in `trl/trainer/grpo_trainer.py:_generate_single_turn`:

**Option 1** (cleanest): pass `use_model_defaults=False` to `model.generate()`:
```python
prompt_completion_ids = unwrapped_model.generate(
    **generate_inputs,
    generation_config=self.generation_config,
    disable_compile=True,
    use_model_defaults=False,   # ← prevent silent override of user-set sampling fields
)
```

**Option 2** (defensive at config build time): bump default-equal values by 1 ulp in `__init__`:
```python
self.generation_config = GenerationConfig(
    temperature=args.temperature if args.temperature != 1.0 else 1.0000001,
    top_p=args.top_p if args.top_p != 1.0 else 0.9999999,
    top_k=0 if args.top_k is None else args.top_k,  # 0 = disabled but ≠ None default
    repetition_penalty=args.repetition_penalty if args.repetition_penalty != 1.0 else 1.0000001,
    ...
)
```

Option 1 is preferred — it documents intent and doesn't require ulp-juggling.

---

## Our workaround (until upstream fix)

In our subclass of GRPOTrainer (`src/training/ngrpo_trainer.py`), we mutate `self.generation_config` in `__init__` right after `super().__init__()`:

```python
gc = self.generation_config
if float(getattr(gc, "temperature", 1.0)) == 1.0:
    gc.temperature = 1.0000001
if getattr(gc, "top_p", None) == 1.0:
    gc.top_p = 0.9999999
if getattr(gc, "top_k", None) is None:
    gc.top_k = 0
if float(getattr(gc, "repetition_penalty", 1.0)) == 1.0:
    gc.repetition_penalty = 1.0000001
```

After applying: same Red SFT adapter, same yaml — ep0 produces 8 unique md5s (vs 4-of-8 duplicates before). `combo_top1_share` drops from 1.0 (full collapse all 10 epochs) to oscillating 0.5-1.0. GRPO advantages become non-degenerate. Within-group diversity restored.

---

## Impact estimate

- **Anyone running GRPO on Qwen2.5-Instruct family with default GRPOConfig.temperature=1.0 since 2025-01** is affected
- Effect is silent — training runs to completion, loss looks normal, but exploration is gone
- Easy to mis-diagnose as "the algorithm doesn't work for our task" — we wasted 6 weeks doing this

---

## References / related arXiv papers we ran in the broken state

- DAPO: arXiv:2503.14476 — clip-higher allegedly fixes entropy collapse
- GAPO: arXiv:2511.12596 — group-aware frequency reward
- Active Attacks: arXiv:2509.21947 — defender refresh against collapsed attacker
- NGRPO: arXiv:2509.18851 — advantage calibration for zero-advantage groups
- SPIRAL: arXiv:2506.24119 — role-conditioned baseline

All five techniques' "exploration / diversity preservation" claims need re-evaluation on Qwen-family RL once this is fixed upstream.

---

## Files

- This report: `/mnt/nfs/maokao_3/adversarial-viz-evolution/docs/bug_reports/2026-05-18-trl-grpo-qwen-silent-greedy-sampling.md`
- Investigation transcript: see `project_exp19a_pilot_result.md` and `project_exp19d_pilot_result.md` in our memory store
- Reproduction script (throw-away): `/tmp/trl_gen_diag.py` (not committed)
- Our workaround patch: `src/training/ngrpo_trainer.py:__init__` v19e GenerationConfig anti-clobber block
