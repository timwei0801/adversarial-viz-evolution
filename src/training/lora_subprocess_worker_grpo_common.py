#!/usr/bin/env python3
"""Shared utilities for GRPO subprocess workers (Red + Blue, v15+).

This module factors out model loading, adapter save, LoRA delta sampling,
GRPOConfig assembly and GRPOTrainer init that previously lived (and largely
still live) inline in ``lora_subprocess_worker_grpo_red.py``.  The new
v15 Phase 2 Blue worker imports these helpers to stay below the master spec's
~500-line budget while preserving byte-identical semantics with the Red side.

Design notes:
    * The Red worker is NOT refactored to call these helpers in Phase 2 —
      that would change its behaviour and risk regressing v14b runs.  The
      utilities here are framework-agnostic but their primary client is the
      Blue worker.  A future Phase (post-v15) may DRY the Red worker.
    * No I/O at module import.  ``import torch`` / ``from unsloth import ...``
      happen inside the helpers so this module remains importable in unit
      tests that don't have a CUDA/unsloth stack.
    * Helpers raise on failure rather than returning fallbacks — the worker
      catches and writes a ``success=False`` ``GRPOWorkerResult`` to disk.

Public API:
    setup_project_root_sys_path(__file__)        — sys.path bump for subprocess
    log_cuda_devices()                           — prints CUDA visibility info
    load_vision_model_with_lora(...)             — unsloth + optional PeftModel
    snapshot_lora_params(model)                  — for lora_delta calc
    compute_lora_delta(before, after)            — abs-mean of param diffs
    build_grpo_config(output_dir, params, ...)   — GRPOConfig from params dict
    init_grpo_trainer(model, args, ...)          — GRPOTrainer with TRL-version
                                                    fallback kwarg
    save_adapter(model, tokenizer, output_dir)   — write LoRA + tokenizer
    measure_vram_peak_gb()                       — torch.cuda.max_memory_allocated
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# sys.path / environment setup
# ---------------------------------------------------------------------------


def setup_project_root_sys_path(worker_file: str) -> str:
    """Insert the project root onto ``sys.path`` so ``from src.X import Y`` works.

    Worker scripts live at ``<root>/src/training/lora_subprocess_worker_grpo_*.py``;
    the subprocess's ``sys.path[0]`` is the script's directory, not the project
    root.  Without this bump, importing ``src.training.grpo_result_schema``
    inside the worker fails.
    """
    project_root = str(Path(worker_file).resolve().parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    return project_root


def log_cuda_devices() -> None:
    """Print CUDA visibility info — replicates the Red worker boilerplate.

    Raises ``RuntimeError`` if no CUDA devices are visible (matches Red
    behaviour: the subprocess must have a GPU).
    """
    import torch  # local import — module is importable without torch

    n = torch.cuda.device_count()
    print(f"CUDA devices visible: {n}")
    if n > 0:
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"GPU memory: {props.total_memory / 1e9:.1f} GB")
    else:
        raise RuntimeError("No CUDA devices visible in GRPO worker subprocess")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_vision_model_with_lora(
    base_model: str,
    *,
    load_in_4bit: bool = False,
    bf16: bool = True,
    max_seq_length: int = 2048,
    prior_adapter_path: Optional[str] = None,
    lora_r: int = 4,
    lora_alpha: int = 8,
    lora_dropout: float = 0.0,
    seed: int = 42,
    finetune_vision_layers: bool = False,
    finetune_language_layers: bool = True,
    finetune_attention_modules: bool = True,
    finetune_mlp_modules: bool = True,
) -> Tuple[Any, Any, str]:
    """Load a Vision-Language base model with either prior LoRA or fresh LoRA.

    Mirrors the Red worker's Step 1, parametrised for Blue:
      * ``base_model`` may be either an unsloth-prefixed name or canonical HF;
        both candidates are tried, the first that loads wins.
      * If ``prior_adapter_path`` points at a real directory, the LoRA is
        loaded via ``peft.PeftModel.from_pretrained(..., is_trainable=True)``.
        On load failure, falls through to fresh LoRA (matches v14 Bug D fix).
      * Otherwise a fresh LoRA is grafted via ``FastVisionModel.get_peft_model``.

    Args:
        base_model: HF model name (e.g. ``"unsloth/Qwen2.5-VL-7B-Instruct"``).
        load_in_4bit / bf16 / max_seq_length: passed to FastVisionModel.
        prior_adapter_path: LoRA adapter dir from a previous epoch.  If None
            or non-existent, fresh LoRA is grafted.
        lora_r / lora_alpha / lora_dropout / seed: fresh-LoRA hyperparams.
        finetune_vision_layers: Red sets False (text-only output).  Blue
            looks at images so True is appropriate (but caller decides —
            this helper does not impose a policy).
        finetune_{language,attention,mlp}_modules: standard LoRA target choices.

    Returns:
        (model, tokenizer, model_name_used).  Caller may save / continue
        training as usual.

    Raises:
        RuntimeError if every model candidate fails to load.
    """
    import torch
    from unsloth import FastVisionModel

    # Try unsloth-prefixed name first, then canonical HF name.
    model_candidates = [base_model]
    if base_model.startswith("unsloth/"):
        model_candidates.append(base_model.replace("unsloth/", "Qwen/", 1))

    model = None
    tokenizer = None
    model_name_used = base_model
    for candidate in model_candidates:
        try:
            print(f"  Trying base model: {candidate}")
            model, tokenizer = FastVisionModel.from_pretrained(
                candidate,
                load_in_4bit=load_in_4bit,
                dtype=torch.bfloat16 if bf16 else None,
                max_seq_length=max_seq_length,
            )
            model_name_used = candidate
            print(f"  Loaded: {candidate}")
            break
        except Exception as exc:  # noqa: BLE001 — print and continue
            print(f"  Failed {candidate}: {exc}")

    if model is None:
        raise RuntimeError(f"All model candidates failed: {model_candidates}")

    # --- LoRA: prior adapter (chained training) or fresh injection ---
    prior_loaded = False
    if prior_adapter_path and os.path.isdir(prior_adapter_path):
        print(f"Loading prior LoRA adapter: {prior_adapter_path}")
        try:
            from peft import PeftModel

            model = PeftModel.from_pretrained(
                model,
                prior_adapter_path,
                is_trainable=True,
            )
            print("  Prior adapter loaded (trainable=True). Chained training.")
            prior_loaded = True
        except Exception as load_err:  # noqa: BLE001
            print(
                f"  WARNING: Failed to load prior adapter ({load_err!r}), "
                f"falling back to fresh LoRA."
            )

    if not prior_loaded:
        print(
            f"Applying fresh LoRA: r={lora_r}, alpha={lora_alpha}, "
            f"vision_frozen={not finetune_vision_layers}"
        )
        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=finetune_vision_layers,
            finetune_language_layers=finetune_language_layers,
            finetune_attention_modules=finetune_attention_modules,
            finetune_mlp_modules=finetune_mlp_modules,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            random_state=seed,
            use_rslora=False,
        )

    # Print trainable param count — matches Red worker diagnostic.
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    if total_params > 0:
        print(
            f"Trainable params: {trainable_params/1e6:.1f}M / "
            f"{total_params/1e9:.2f}B "
            f"({trainable_params/total_params*100:.2f}%)"
        )

    return model, tokenizer, model_name_used


# ---------------------------------------------------------------------------
# LoRA delta sampling
# ---------------------------------------------------------------------------


def snapshot_lora_params(model: Any) -> Dict[str, Any]:
    """Clone all LoRA params to CPU for a before/after delta computation.

    Returns a dict ``{param_name: tensor}`` (detached, CPU-resident).
    """
    return {
        n: p.detach().clone().cpu()
        for n, p in model.named_parameters()
        if "lora" in n.lower() and p.requires_grad
    }


def compute_lora_delta(
    before: Dict[str, Any],
    after: Dict[str, Any],
) -> float:
    """Abs-mean of per-param diffs between two snapshots.

    Returns 0.0 if either snapshot is empty or there is no name overlap.
    Used to verify gradient flow during a GRPO step (v14 Bug I diagnostic).
    """
    if not before or not after:
        return 0.0
    deltas: List[float] = []
    for n, p_before in before.items():
        p_after = after.get(n)
        if p_after is None:
            continue
        d = (p_after.float() - p_before.float()).abs().mean().item()
        deltas.append(d)
    return sum(deltas) / len(deltas) if deltas else 0.0


# ---------------------------------------------------------------------------
# GRPOConfig + GRPOTrainer
# ---------------------------------------------------------------------------


def build_grpo_config(
    output_dir: str,
    *,
    max_steps: int,
    num_generations: int,
    per_device_train_batch_size: int = 1,
    gradient_accumulation_steps: int = 1,
    bf16: bool = True,
    max_completion_length: int = 256,
    temperature: float = 1.0,
    beta: float = 0.04,
    learning_rate: float = 5e-5,
    warmup_ratio: float = 0.0,
    seed: int = 42,
    epsilon: Optional[float] = None,
    epsilon_high: Optional[float] = None,
) -> Any:
    """Construct a TRL ``GRPOConfig`` with v14 Red worker's tuned defaults.

    Notes:
        * ``learning_rate=5e-5`` + ``warmup_ratio=0.0`` reproduces the Bug I
          fix (TRL's near-zero LR + warmup left lora_delta=0 with max_steps=1).
        * ``use_vllm=False`` is set on the returned object — smoke S4 confirmed
          vLLM rollout FAIL.  Older TRL versions without the attribute are
          tolerated (AttributeError swallowed).
        * ``epsilon`` / ``epsilon_high`` (v19a DAPO Clip-Higher): when None
          the kwarg is omitted entirely so TRL applies its own defaults
          (symmetric clip eps=0.2) — bit-identical to pre-v19a behaviour.
    """
    from trl import GRPOConfig

    _dapo_extras: Dict[str, float] = {}
    if epsilon is not None:
        _dapo_extras["epsilon"] = float(epsilon)
    if epsilon_high is not None:
        _dapo_extras["epsilon_high"] = float(epsilon_high)

    cfg = GRPOConfig(
        output_dir=output_dir,
        max_steps=max_steps,
        num_generations=num_generations,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=True,
        bf16=bf16,
        fp16=False,
        max_completion_length=max_completion_length,
        temperature=temperature,
        beta=beta,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        report_to="none",
        logging_steps=1,
        save_strategy="no",
        remove_unused_columns=False,
        seed=seed,
        **_dapo_extras,
    )
    try:
        cfg.use_vllm = False
    except AttributeError:
        pass
    return cfg


def init_grpo_trainer(
    model: Any,
    args: Any,
    reward_funcs: List[Callable],
    train_dataset: Any,
    tokenizer: Any,
) -> Any:
    """Instantiate ``GRPOTrainer`` with the TRL-version-compatible kwarg.

    TRL 0.24+ uses ``processing_class``; older versions used ``tokenizer``.
    Tries both and returns the first that succeeds.

    Raises:
        RuntimeError if neither signature works.
    """
    from trl import GRPOTrainer

    trainer = None
    last_err: Optional[Exception] = None
    for init_kwargs in [
        {"processing_class": tokenizer},
        {"tokenizer": tokenizer},
    ]:
        try:
            trainer = GRPOTrainer(
                model=model,
                args=args,
                reward_funcs=reward_funcs,
                train_dataset=train_dataset,
                **init_kwargs,
            )
            print(f"GRPOTrainer initialised (param={list(init_kwargs.keys())[0]})")
            return trainer
        except TypeError as e:
            last_err = e
            print(
                f"GRPOTrainer init failed with "
                f"{list(init_kwargs.keys())[0]}: {e}"
            )
    raise RuntimeError(
        f"GRPOTrainer init failed with all parameter combinations: {last_err}"
    )


# ---------------------------------------------------------------------------
# v18.1 NGRPO + RAE diagnostics extractor
# ---------------------------------------------------------------------------


def extract_v18_diagnostics(trainer: Any, *, role: str) -> Dict[str, Any]:
    """Pull NGRPOTrainer.get_v18_diagnostics() into the schema field shape.

    Returns a kwargs dict ready to splat into ``GRPOWorkerResult(...)``.
    When ``trainer`` is a vanilla GRPOTrainer (no ``get_v18_diagnostics``
    method) returns an empty dict — schema defaults stand.

    Args:
        trainer: trainer instance returned by init_grpo_trainer or
            init_ngrpo_trainer.
        role: "red" | "blue".  Used to set rae_role_id when RAE was active.

    Returns:
        Dict with v18 schema field keys, or {} for vanilla trainers.
    """
    getter = getattr(trainer, "get_v18_diagnostics", None)
    if getter is None or not callable(getter):
        return {}
    try:
        diag = getter()
    except Exception:
        return {}
    # Strict dict check — guards against test mocks (e.g. MagicMock) that
    # auto-vivify attributes and return non-dict sentinels.  Without this
    # the worker would write MagicMock objects into result.json and crash
    # at json.dump.
    if not isinstance(diag, dict):
        return {}
    return {
        "use_ngrpo": bool(diag.get("use_ngrpo", False)),
        "use_spiral_rae": bool(diag.get("use_spiral_rae", False)),
        "ngrpo_r_max": float(diag.get("ngrpo_r_max", 1.0)),
        "rae_alpha": float(diag.get("rae_alpha", 0.9)),
        "rae_role_id": role if diag.get("use_spiral_rae") else None,
        "rae_baseline_initial": float(diag.get("rae_baseline_initial", 0.0)),
        "rae_baseline_final": float(diag.get("rae_baseline_final", 0.0)),
        "rae_n_updates": int(diag.get("rae_n_updates", 0)),
        "ngrpo_n_advantage_recomputes": int(
            diag.get("n_advantage_recomputes", 0)
        ),
        "ngrpo_advantage_sum_negative_groups": int(
            diag.get("advantage_sum_negative_groups", 0)
        ),
        "ngrpo_last_advantage_mode": diag.get("last_mode"),
        "ngrpo_last_advantage_sum": diag.get("last_advantage_sum"),
        "ngrpo_last_advantage_std": diag.get("last_advantage_std"),
    }


# ---------------------------------------------------------------------------
# Output / metrics
# ---------------------------------------------------------------------------


def save_adapter(
    model: Any,
    tokenizer: Any,
    output_dir: str,
    *,
    adapter_subdir: str = "lora_adapter",
) -> str:
    """Save LoRA adapter + tokenizer to ``{output_dir}/{adapter_subdir}``.

    Returns the absolute adapter path string.
    """
    adapter_path = Path(output_dir) / adapter_subdir
    adapter_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    print(f"LoRA adapter saved: {adapter_path}")
    return str(adapter_path)


def measure_vram_peak_gb() -> float:
    """Return ``torch.cuda.max_memory_allocated`` in GB, or 0.0 if no CUDA."""
    try:
        import torch
    except ImportError:
        return 0.0
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1e9
