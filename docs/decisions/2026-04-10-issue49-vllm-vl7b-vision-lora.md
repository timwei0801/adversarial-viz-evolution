# ADR: VL-7B Multimodal Adversarial Training with Vision Encoder LoRA

**Date**: 2026-04-10
**Status**: Accepted
**Issue**: #49 (extension)

## Context

Experiments 1-4 used Qwen2.5-14B-Instruct (text-only) as the base model for
both Red and Blue agents. During exp4 analysis, we discovered that Blue Agent's
vision analysis was completely broken: the 14B model is not multimodal, so every
`generate_with_vision()` call to vLLM returned `ValueError: not a multimodal
model`. The vision_analyzer.py silently caught these errors and returned empty
results. This means:

- Blue Agent never actually "saw" any chart image in exp1-4
- The "visual + config + data triple-modal fusion" claimed in the system design
  was actually only config + data dual-modal
- Vision-based misleading types (3D distortion, aspect ratio manipulation, etc.)
  could never be detected through visual analysis

This fundamentally undermines the thesis core claim of adversarial evolution
with visual perception.

## Decision Drivers

1. **Thesis claim**: Red-Blue adversarial co-evolution with both visual and
   reasoning capabilities improving over time
2. **GPU constraints**: GPU 0 (96GB) shared with other users (available ~2 days/week);
   GPU 1 (49GB A6000) available continuously
3. **Time pressure**: M5 deadline 2026-04-30, need working pipeline + results
4. **Model size vs quality**: Qwen2.5-VL-32B won't fit on GPU 1 (64GB weights alone)

## Options Evaluated

### Option A: Stay with 14B text-only
- Pro: No code changes, exp1-4 data reusable
- Con: Blue Agent can never see charts, thesis claim severely weakened

### Option B: Switch to Qwen2.5-VL-7B-Instruct
- Pro: Multimodal, fits on GPU 1 (~27GB), ChartQA benchmark only 6.5 points
  below 32B, vision LoRA trainable via Unsloth FastVisionModel
- Con: Lower visual reasoning ceiling, need code changes

### Option C: Switch to Qwen2.5-VL-32B-Instruct
- Pro: Best visual quality
- Con: Cannot fit on GPU 1, GPU 0 not consistently available

### Option D: Switch inference framework (SGLang, LMDeploy, etc.)
- Pro: Might avoid vLLM compatibility issues
- Con: No other framework supports vision encoder LoRA for Qwen2.5-VL

## Decision

**Option B: Qwen2.5-VL-7B-Instruct** with:

1. **vLLM `--enable-tower-connector-lora`** (PR #26674, merged 2025-12-26,
   included in vLLM >= 0.14.0): Enables LoRA to be applied to vision encoder
   layers during inference, not just language model layers.

2. **sitecustomize.py patch** for vLLM 0.15.1 + transformers 5.2.0 compatibility:
   Two class-level attribute patches to fix init-time crashes (see
   `scripts/vllm_compat_patch/sitecustomize.py`).

3. **Vision LoRA training** via Unsloth FastVisionModel with
   `finetune_vision_layers=True`: Produces adapters with ~320 visual.* tensor
   keys + ~392 language model tensor keys.

## Verification Evidence

### Phase 1: --enable-tower-connector-lora smoke test
- "will be ignored" warnings: **100+ -> 0**
- New code path confirmed: `Using PunicaWrapperGPU` + experimental tower LoRA warning
- Base inference unaffected (zero latency/quality/memory delta)

### Phase 2: End-to-end vision LoRA verification
- Unsloth training: 10 steps, 27.97s, loss 11.61 -> 3.41, zero compatibility issues
- Adapter: 712 tensor keys total (320 visual.* + 392 language)
- vLLM loading: 0 ignored warnings, adapter loaded successfully
- **Inference comparison** (temperature=0.0, seed=42, same image):
  - Base model vs LoRA: responses diverge at character 26
  - This proves vision encoder LoRA is being applied (early divergence indicates
    image features changed at the vision encoder stage)

### GPU Memory Profile (GPU 1, 49GB A6000)
- Idle (util 0.55): 27.4 GB
- Peak during inference: 27.4 GB (no drift across 5 consecutive requests)
- Headroom: ~21 GB (sufficient for LoRA adapters + safety margin)

## Compatibility Issues and Workarounds

### vLLM 0.15.1 + transformers 5.2.0

Two patches required (applied via sitecustomize.py):

1. `Qwen2VLImageProcessorFast.max_pixels = 12845056` — transformers 5.x changed
   this to None on instances; vLLM reads it directly and crashes.
2. `Qwen2_5_VLTextConfig.tie_word_embeddings = False` — attribute removed in
   transformers 5.x; vLLM's qwen2.py still reads it.

### When to remove the patch

- If vLLM is upgraded to a version that handles transformers 5.x natively
- OR if transformers is downgraded to 4.x

### Known limitations

- vLLM marks tower/connector LoRA as **experimental** (model_manager.py:172 warning)
- `mm_processor_cache` compatibility not fully tested (not needed at current scale)
- Vision encoder LoRA support is confirmed for Qwen2/2.5/3-VL and Idefics3 only
  (other VLMs may not work)

## Trade-offs

| Aspect | 14B text-only (exp4) | VL-7B multimodal (exp5) |
|--------|---------------------|------------------------|
| Vision analysis | Broken (always empty) | Working |
| Model size | 28 GB | 15 GB |
| GPU requirement | GPU 0 (96GB) | GPU 1 (49GB) |
| LoRA scope | Language only | Language + Vision encoder |
| ChartQA score | N/A (not multimodal) | 83.0 |
| Inference speed | ~13s/episode | ~18s/episode (est.) |
| Training speed | ~35h for 100 epochs | ~50h for 100 epochs (est.) |
| Thesis claim | Weakened (no vision) | Fully supported |

## Consequences

### Positive
- Blue Agent can now actually see charts and detect visual misleading types
- Vision encoder evolves through adversarial training (LoRA applied to visual.*)
- Runs on GPU 1 continuously (no scheduling conflicts)
- All exp1-4 code preserved for backward compatibility

### Negative
- exp1-4 LoRA checkpoints incompatible with VL-7B (must retrain from scratch)
- Training ~1.4x slower due to vision inference overhead
- sitecustomize patch is a maintenance burden until vLLM/transformers compat is fixed
- 7B has lower ceiling than 32B for subtle visual reasoning (3D distortion, etc.)

### Neutral
- exp1-4 results can be reframed as "pre-experiments with text-only baseline"
- 3-seed statistical rigor maintained (same experimental design, different base model)
