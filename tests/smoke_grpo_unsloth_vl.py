"""
Smoke Test: GRPO + Unsloth FastVisionModel + Qwen2.5-VL-3B-Instruct + TRL GRPOTrainer + vLLM rollout

Purpose:
    Validate the full TRL GRPOTrainer + Unsloth FastVisionModel + Qwen2.5-VL-3B-Instruct +
    vLLM rollout integration chain before committing ~10 days of trainer.py refactor (v13 plan).

    This is a STANDALONE script — deliberately does NOT import anything from src/training/.
    All required data/prompts are self-contained.

Phases:
    S1: Model load (Unsloth FastVisionModel + LoRA injection)
    S2: GRPOTrainer initialization (TRL interface + reward_funcs)
    S3: One GRPO step with HF generate rollout (baseline validation)
    S4: One GRPO step with vLLM rollout (critical risk point)

Usage:
    python tests/smoke_grpo_unsloth_vl.py --dry-run          # import check only, no GPU
    python tests/smoke_grpo_unsloth_vl.py --phase=S1         # load model only
    python tests/smoke_grpo_unsloth_vl.py --phase=S2         # trainer init only
    python tests/smoke_grpo_unsloth_vl.py --phase=S3         # one HF generate step
    python tests/smoke_grpo_unsloth_vl.py --phase=S4         # one vLLM rollout step
    python tests/smoke_grpo_unsloth_vl.py --phase=all        # run all phases

    S4 requires a running vLLM server (see --help for instructions).

Environment:
    conda activate adviz-grpo
    python tests/smoke_grpo_unsloth_vl.py --phase=all

Author: Backend Engineer (v13 GRPO validation)
Date: 2026-05-14
"""

import argparse
import random
import socket
import sys
import time
import traceback
from typing import Any

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GRPO + Unsloth VL-3B + TRL + vLLM smoke test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Phase descriptions:
  S1  Model load     — Unsloth FastVisionModel + LoRA injection, VRAM check
  S2  Trainer init   — TRL GRPOTrainer initialization, no training
  S3  One step       — Single GRPO train step via HF generate (no vLLM)
  S4  vLLM rollout   — Single GRPO train step via vLLM server (critical risk)

For S4, start a vLLM server FIRST:
  CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \\
    --model Qwen/Qwen2.5-VL-3B-Instruct \\
    --dtype bfloat16 \\
    --port 8001 \\
    --gpu-memory-utilization 0.35 \\
    --max-model-len 2048
        """,
    )
    parser.add_argument(
        "--phase",
        choices=["S1", "S2", "S3", "S4", "all"],
        default="all",
        help="Which phase to run (default: all)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Import check only — no GPU, no model loading",
    )
    parser.add_argument(
        "--model-name",
        default="unsloth/Qwen2.5-VL-3B-Instruct",
        help="Model name (default: unsloth/Qwen2.5-VL-3B-Instruct; fallback: Qwen/Qwen2.5-VL-3B-Instruct)",
    )
    parser.add_argument(
        "--vllm-host",
        default="127.0.0.1",
        help="vLLM server host for S4 (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--vllm-port",
        type=int,
        default=8001,
        help="vLLM server port for S4 (default: 8001, avoids conflict with v12 default 8000)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Environment check (always runs first)
# ---------------------------------------------------------------------------

# Minimum version requirements
MIN_VERSIONS = {
    "trl": (0, 16, 0),
    "unsloth": (2024, 12, 0),  # best-effort: unsloth uses date-based versions
    "transformers": (4, 45, 0),
    "vllm": (0, 6, 0),
    "torch": (2, 4, 0),
    "peft": (0, 10, 0),
}


def _parse_version(v_str: str) -> tuple[int, ...]:
    """Parse version string to tuple, handling non-numeric parts."""
    parts = []
    for seg in v_str.split(".")[:3]:
        clean = "".join(c for c in seg if c.isdigit())
        parts.append(int(clean) if clean else 0)
    return tuple(parts)


def _check_version(name: str, actual: str, minimum: tuple[int, ...]) -> str:
    """Return 'OK', 'WARN', or 'MISSING'."""
    try:
        parsed = _parse_version(actual)
        if parsed >= minimum:
            return "OK"
        return f"WARN (got {actual}, need >= {'.'.join(str(x) for x in minimum)})"
    except Exception:
        return f"WARN (could not parse version '{actual}')"


def check_environment(dry_run: bool = False) -> dict[str, str]:
    """
    Print environment info. Returns dict of {lib: version_str}.
    In dry-run mode, ImportErrors are caught and reported as warnings.
    """
    print("\n" + "=" * 60)
    print("ENVIRONMENT CHECK")
    print("=" * 60)
    print(f"Python: {sys.version.split()[0]}")

    # GPU info (skip if no torch)
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        if cuda_available:
            gpu_count = torch.cuda.device_count()
            for i in range(gpu_count):
                props = torch.cuda.get_device_properties(i)
                total_gb = props.total_memory / 1e9
                print(f"GPU {i}: {props.name} ({total_gb:.1f} GB)")
        else:
            print("CUDA: NOT AVAILABLE")
            if not dry_run:
                print(
                    "  WARNING: GPU required for S1-S4. Use --dry-run for import-only check."
                )
    except ImportError:
        print("CUDA: torch not installed, cannot check GPU")

    versions: dict[str, str] = {}
    lib_imports = {
        "torch": "torch",
        "transformers": "transformers",
        "trl": "trl",
        "unsloth": "unsloth",
        "vllm": "vllm",
        "peft": "peft",
        "datasets": "datasets",
        "accelerate": "accelerate",
    }

    print("\nLibrary versions:")
    for lib, module in lib_imports.items():
        try:
            mod = __import__(module)
            version = getattr(mod, "__version__", "unknown")
            versions[lib] = version
            check = _check_version(lib, version, MIN_VERSIONS.get(lib, (0,)))
            status = "OK" if check == "OK" else check
            print(f"  {lib:<16} {version:<20} {status}")
        except ImportError as e:
            versions[lib] = "NOT INSTALLED"
            if dry_run:
                print(
                    f"  {lib:<16} {'NOT INSTALLED':<20} WARNING (dry-run: acceptable)"
                )
            else:
                print(
                    f"  {lib:<16} {'NOT INSTALLED':<20} ERROR (required for GPU phases)"
                )

    print("=" * 60)
    return versions


# ---------------------------------------------------------------------------
# Shared state (populated by S1, reused by S2/S3)
# ---------------------------------------------------------------------------

_shared: dict[str, Any] = {
    "model": None,
    "tokenizer": None,
    "model_name_used": None,
    "s3_step_time": None,  # for S4 comparison
}


# ---------------------------------------------------------------------------
# Dummy data helpers
# ---------------------------------------------------------------------------

# JUDGMENT CALL: Using text-only prompts as baseline for S2/S3 setup.
# Qwen2.5-VL supports both text and multimodal input.
# For vision input in GRPO, TRL expects messages with image tokens.
# The exact format for vision prompts in TRL GRPOTrainer is uncertain —
# it depends on whether GRPOTrainer calls processor vs tokenizer internally.
# S3 uses text-only first; vision format note is in S3 comments.
#
# Text prompt simulates the Red Agent task: generate a misleading visualization config.
_DUMMY_PROMPTS_TEXT = [
    (
        "You are a visualization expert. Given a bar chart showing quarterly sales data, "
        "describe one subtle way to make it misleading while appearing professional. "
        "Keep your answer under 50 words."
    ),
    (
        "You are analyzing a line chart of temperature trends. Suggest one axis manipulation "
        "technique that could exaggerate the visual trend. Keep your answer under 50 words."
    ),
]

# Messages format expected by TRL GRPOTrainer (chat template)
# JUDGMENT CALL: TRL GRPOTrainer's dataset should contain 'prompt' field
# formatted as chat messages (list of dicts) OR as a plain string.
# Using plain string format first (simpler), which GRPOTrainer applies chat template to.
# If this fails, switch to pre-formatted messages with apply_chat_template.
_DUMMY_DATASET_RECORDS = [{"prompt": p} for p in _DUMMY_PROMPTS_TEXT]


# ---------------------------------------------------------------------------
# Result tracker
# ---------------------------------------------------------------------------


class PhaseResult:
    def __init__(self, phase: str, description: str):
        self.phase = phase
        self.description = description
        self.status: str = "SKIP"  # PASS / FAIL / SKIP
        self.duration: float = 0.0
        self.vram_gb: float = 0.0
        self.notes: list[str] = []
        self.error: str = ""
        self.diagnosis: str = ""

    def passed(self, notes: list[str], duration: float, vram_gb: float = 0.0):
        self.status = "PASS"
        self.notes = notes
        self.duration = duration
        self.vram_gb = vram_gb

    def failed(
        self, error: str, diagnosis: str, duration: float = 0.0, vram_gb: float = 0.0
    ):
        self.status = "FAIL"
        self.error = error
        self.diagnosis = diagnosis
        self.duration = duration
        self.vram_gb = vram_gb

    def skipped(self, reason: str):
        self.status = "SKIP"
        self.notes = [reason]


def _vram_gb() -> float:
    """Return peak VRAM usage in GB (resets peak tracker)."""
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e9
    except Exception:
        pass
    return 0.0


def _reset_vram_peak():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Phase S1: Model Load
# ---------------------------------------------------------------------------


def phase_s1_load_model(model_name: str) -> PhaseResult:
    """
    Validate: Unsloth FastVisionModel can load Qwen2.5-VL-3B-Instruct + wrap LoRA.

    Success criteria:
      - Model object created
      - LoRA injected: trainable_params > 0 AND < 5% of total_params
      - VRAM peak < 12 GB
    """
    result = PhaseResult("S1", "model load (Unsloth FastVisionModel + LoRA)")
    _reset_vram_peak()
    t0 = time.time()

    try:
        import torch
        from unsloth import FastVisionModel  # type: ignore[import]

        print(f"\n[S1] Loading model: {model_name}")
        print("     dtype=bfloat16, load_in_4bit=False")

        # JUDGMENT CALL: load_in_4bit=False to keep weight precision for GRPO.
        # GRPO needs float32/bfloat16 gradients; 4-bit quantization may break
        # advantage-weighted gradient computation. If VRAM is too tight, can
        # retry with load_in_4bit=True (but this is not recommended for GRPO).
        #
        # Fallback model name: if unsloth hub doesn't have VL-3B, try HF hub.
        model = None
        tokenizer = None
        model_name_used = model_name

        model_candidates = [model_name]
        if model_name.startswith("unsloth/"):
            hf_name = model_name.replace("unsloth/", "Qwen/", 1)
            model_candidates.append(hf_name)
        elif not model_name.startswith("Qwen/"):
            model_candidates.append("Qwen/Qwen2.5-VL-3B-Instruct")

        last_error = None
        for candidate in model_candidates:
            try:
                print(f"     Trying: {candidate}")
                model, tokenizer = FastVisionModel.from_pretrained(
                    candidate,
                    load_in_4bit=False,
                    dtype=torch.bfloat16,
                    # JUDGMENT CALL: max_seq_length=2048 for smoke test (normal training uses 4096)
                    max_seq_length=2048,
                )
                model_name_used = candidate
                print(f"     Loaded from: {candidate}")
                break
            except Exception as e:
                last_error = e
                print(f"     Failed: {candidate} — {type(e).__name__}: {e}")
                continue

        if model is None:
            raise RuntimeError(f"All model candidates failed. Last error: {last_error}")

        # Inject LoRA
        # JUDGMENT CALL: target_modules=None lets Unsloth pick VL-appropriate modules.
        # For Qwen2.5-VL, Unsloth typically targets q_proj, k_proj, v_proj, o_proj,
        # gate_proj, up_proj, down_proj in the language model backbone.
        # Explicitly NOT targeting vision encoder weights (they don't need to be trained).
        print("[S1] Injecting LoRA (r=16, alpha=32)...")
        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=False,  # Red Agent doesn't need VE fine-tuning
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            random_state=42,
            # JUDGMENT CALL: use_rslora=False (default); can try True if training unstable
            use_rslora=False,
        )

        # Count parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_pct = trainable_params / total_params * 100

        vram = _vram_gb()
        duration = time.time() - t0

        # Store for downstream phases
        _shared["model"] = model
        _shared["tokenizer"] = tokenizer
        _shared["model_name_used"] = model_name_used

        # Validate criteria
        notes = [
            f"Model: {model_name_used}",
            f"Trainable params: {trainable_params/1e6:.1f}M / {total_params/1e9:.2f}B ({trainable_pct:.2f}%)",
            f"VRAM peak: {vram:.1f} GB",
        ]

        issues = []
        if trainable_params == 0:
            issues.append("CRITICAL: trainable_params == 0 (LoRA not injected)")
        if trainable_pct >= 5.0:
            issues.append(
                f"WARNING: trainable_pct={trainable_pct:.1f}% >= 5% (unexpectedly large)"
            )
        if vram > 12.0:
            issues.append(f"WARNING: VRAM {vram:.1f} GB > 12 GB threshold")

        if issues:
            for iss in issues:
                notes.append(iss)

        # Fail only on critical issues
        if trainable_params == 0:
            result.failed(
                error="trainable_params == 0",
                diagnosis="LoRA injection failed — check FastVisionModel.get_peft_model() API",
                duration=duration,
                vram_gb=vram,
            )
        else:
            result.passed(notes, duration, vram)

    except ImportError as e:
        result.failed(
            error=str(e),
            diagnosis=(
                "unsloth not installed in this env. "
                "On server: pip install unsloth>=2024.12 or conda install from unsloth channel."
            ),
            duration=time.time() - t0,
        )
    except Exception as e:
        result.failed(
            error=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
            diagnosis=(
                "Model load failed. Common causes: "
                "(a) Model name not found — try Qwen/Qwen2.5-VL-3B-Instruct as fallback, "
                "(b) Unsloth version < 2024.12 doesn't support Qwen2.5-VL, "
                "(c) VRAM insufficient (need >= 8 GB for 3B bf16)."
            ),
            duration=time.time() - t0,
        )

    return result


# ---------------------------------------------------------------------------
# Phase S2: GRPOTrainer Initialization
# ---------------------------------------------------------------------------


def phase_s2_init_trainer() -> PhaseResult:
    """
    Validate: TRL GRPOTrainer accepts Unsloth VL model + reward_funcs interface.

    Success criteria:
      - GRPOTrainer object created without crash
      - reward_funcs=[dummy_reward] accepted
      - No import error / version mismatch
    """
    result = PhaseResult("S2", "GRPOTrainer init (TRL interface)")
    _reset_vram_peak()
    t0 = time.time()

    try:
        import torch
        import trl
        from datasets import Dataset  # type: ignore[import]
        from trl import GRPOConfig, GRPOTrainer  # type: ignore[import]

        model = _shared.get("model")
        tokenizer = _shared.get("tokenizer")
        if model is None or tokenizer is None:
            result.failed(
                error="S1 model not loaded",
                diagnosis="Run S1 first (or run --phase=all)",
            )
            return result

        # Dummy reward function
        # JUDGMENT CALL: TRL GRPOTrainer reward_funcs signature is:
        #   def reward_fn(prompts: list[str], completions: list[str], **kwargs) -> list[float]
        # In newer TRL (0.17+) the signature may accept completions as list of lists
        # (grouped by num_generations). Using flat signature as primary attempt.
        # If this fails, try grouped signature: completions: list[list[str]]
        def dummy_reward(prompts, completions, **kwargs) -> list[float]:
            """Minimal reward: random float in [0,1]. Used only to verify interface."""
            if isinstance(completions[0], list):
                # Grouped format (TRL >= 0.17 behavior): flatten to one reward per item
                return [random.random() for _ in completions]
            return [random.random() for _ in completions]

        # Minimal dataset
        # JUDGMENT CALL: GRPOTrainer requires a dataset with 'prompt' column.
        # Using 2 records — minimum to allow num_generations=4 with batch_size=1
        # (TRL will repeat prompts to fill num_generations).
        dummy_dataset = Dataset.from_list(_DUMMY_DATASET_RECORDS)

        # JUDGMENT CALL on GRPOConfig parameters:
        # - max_steps=1: we only care about initialization + 1 step
        # - num_generations=4: minimum group size (normal training: 16)
        # - per_device_train_batch_size=1: minimal VRAM footprint
        # - gradient_checkpointing=True: required for 3B on 48GB with Blue model also loaded
        # - bf16=True: matches Unsloth loading dtype
        # - max_completion_length=128: smoke test doesn't need long generations
        # - use_vllm=False: S2 is init-only; vLLM tested in S4
        #
        # NOTE: Some TRL versions use 'num_generations' others 'K' — using num_generations
        # which is the stable name since TRL 0.12. If AttributeError, check TRL version.
        grpo_config = GRPOConfig(
            output_dir="/tmp/smoke_grpo_s2",
            max_steps=1,
            num_generations=4,
            per_device_train_batch_size=1,
            gradient_checkpointing=True,
            bf16=True,
            max_completion_length=128,
            # Disable logging to avoid wandb/tensorboard noise in smoke test
            report_to="none",
            logging_steps=1,
            # JUDGMENT CALL: remove_unused_columns=False to keep our minimal dataset intact
            remove_unused_columns=False,
        )

        print("[S2] Initializing GRPOTrainer...")
        print(f"     TRL version: {trl.__version__}")

        trainer = GRPOTrainer(
            model=model,
            args=grpo_config,
            # JUDGMENT CALL: reward_funcs parameter name — confirmed in TRL GRPOTrainer API.
            # In some early versions it was 'reward_model', in 0.16+ it's 'reward_funcs'.
            reward_funcs=[dummy_reward],
            train_dataset=dummy_dataset,
            # JUDGMENT CALL: tokenizer/processing_class — TRL 0.16+ uses 'processing_class'
            # which accepts both tokenizer and processor. Trying 'processing_class' first;
            # fall back to 'tokenizer' if this fails.
            # Note: Unsloth FastVisionModel returns a processor (not just tokenizer) for VL models.
            processing_class=tokenizer,
        )

        vram = _vram_gb()
        duration = time.time() - t0

        # Check for vLLM integration flag in config
        has_vllm_flag = hasattr(grpo_config, "use_vllm")
        unsloth_version = "unknown"
        try:
            import unsloth

            unsloth_version = getattr(unsloth, "__version__", "unknown")
        except ImportError:
            pass

        notes = [
            f"TRL version: {trl.__version__}",
            f"Unsloth version: {unsloth_version}",
            f"GRPOConfig.use_vllm attr exists: {has_vllm_flag}",
            f"reward_funcs interface: accepted",
            f"VRAM peak: {vram:.1f} GB",
        ]
        result.passed(notes, duration, vram)

        # Store trainer for potential reuse (but S3 will rebuild with its own config)
        _shared["_s2_trainer"] = trainer

    except ImportError as e:
        result.failed(
            error=str(e),
            diagnosis=(
                "TRL or datasets not installed. "
                "On server: pip install trl>=0.16 datasets accelerate"
            ),
            duration=time.time() - t0,
        )
    except TypeError as e:
        # Common: wrong parameter name (processing_class vs tokenizer, reward_funcs vs reward_model)
        result.failed(
            error=f"TypeError: {e}",
            diagnosis=(
                "GRPOTrainer API mismatch. Likely causes: "
                "(a) 'processing_class' not accepted — try 'tokenizer' param instead, "
                "(b) 'reward_funcs' not accepted — check TRL version >= 0.16, "
                "(c) 'num_generations' renamed — check TRL changelog."
                " SERVER FIX: adjust parameter names to match installed TRL version."
            ),
            duration=time.time() - t0,
        )
    except Exception as e:
        result.failed(
            error=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
            diagnosis="GRPOTrainer init failed unexpectedly. Check TRL + Unsloth compatibility.",
            duration=time.time() - t0,
        )

    return result


# ---------------------------------------------------------------------------
# Phase S3: One GRPO Step (HF Generate — baseline, no vLLM)
# ---------------------------------------------------------------------------


def phase_s3_one_step() -> PhaseResult:
    """
    Validate: GRPOTrainer can run one train step. reward_funcs truly called.

    This is the baseline (use_vllm=False). S4 adds vLLM.

    Success criteria:
      - trainer.train() completes 1 step without crash
      - dummy reward called at least once (call_count > 0)
      - VRAM peak < 35 GB (leaves ~13 GB for Blue model)
      - Step time < 300s (if > 300s, something is hung)

    Known risk for Vision models:
      TRL GRPOTrainer may not correctly handle Qwen2.5-VL's image token format
      when the model is a VisionLanguageModel with a separate processor.
      Text-only prompts are used here as baseline; if this fails on VL-specific
      calls (e.g., process_vision_info), the error will indicate fallback needed.
    """
    result = PhaseResult("S3", "one GRPO step (HF generate, no vLLM)")
    _reset_vram_peak()
    t0 = time.time()

    try:
        import torch
        from datasets import Dataset  # type: ignore[import]
        from trl import GRPOConfig, GRPOTrainer  # type: ignore[import]

        model = _shared.get("model")
        tokenizer = _shared.get("tokenizer")
        if model is None or tokenizer is None:
            result.failed(
                error="S1 model not loaded",
                diagnosis="Run S1 first (or run --phase=all)",
            )
            return result

        # Call counter (closure-based, to survive across GRPOTrainer internals)
        call_counts = {"reward": 0}

        def counting_reward(prompts, completions, **kwargs) -> list[float]:
            """Reward function with call counter. Returns random scores."""
            n = len(completions)
            call_counts["reward"] += 1
            print(f"     [reward] call #{call_counts['reward']}, n_completions={n}")
            return [random.uniform(0.0, 1.0) for _ in range(n)]

        # Minimal dataset (2 records)
        dummy_dataset = Dataset.from_list(_DUMMY_DATASET_RECORDS)

        # JUDGMENT CALL on S3 config:
        # - use_vllm=False: explicitly disable vLLM for baseline test
        # - num_generations=4: minimum group size; reduces VRAM for generation
        # - max_completion_length=64: keep generation short for smoke test
        # - max_steps=1: one step only
        # - gradient_accumulation_steps=1: simplest possible
        # - dataloader_num_workers=0: avoid multiprocess issues in smoke test
        grpo_config = GRPOConfig(
            output_dir="/tmp/smoke_grpo_s3",
            max_steps=1,
            num_generations=4,
            per_device_train_batch_size=1,
            gradient_checkpointing=True,
            bf16=True,
            max_completion_length=64,
            gradient_accumulation_steps=1,
            report_to="none",
            logging_steps=1,
            remove_unused_columns=False,
            # Explicitly no vLLM
            # JUDGMENT CALL: use_vllm might not exist in all TRL versions.
            # Wrapped in try/except at config creation level below.
        )

        # Try to set use_vllm=False explicitly (some TRL versions require it)
        try:
            grpo_config.use_vllm = False
        except AttributeError:
            pass  # older TRL: vLLM not a concept, defaults to HF generate

        print("[S3] Building GRPOTrainer (use_vllm=False)...")

        # JUDGMENT CALL: 'processing_class' vs 'tokenizer' — try processing_class first.
        # If that fails, retry with 'tokenizer'.
        trainer = None
        init_method_used = None

        for init_kwargs in [
            {"processing_class": tokenizer},
            {"tokenizer": tokenizer},
        ]:
            try:
                trainer = GRPOTrainer(
                    model=model,
                    args=grpo_config,
                    reward_funcs=[counting_reward],
                    train_dataset=dummy_dataset,
                    **init_kwargs,
                )
                init_method_used = list(init_kwargs.keys())[0]
                print(f"     Trainer init succeeded with: {init_method_used}")
                break
            except TypeError as e:
                print(
                    f"     Trainer init failed with {list(init_kwargs.keys())[0]}: {e}"
                )
                continue

        if trainer is None:
            result.failed(
                error="GRPOTrainer init failed with all parameter combinations",
                diagnosis=(
                    "Neither 'processing_class' nor 'tokenizer' accepted by GRPOTrainer. "
                    "Check TRL version and API. May need: pip install --upgrade trl"
                ),
                duration=time.time() - t0,
            )
            return result

        # Run one step
        print("[S3] Running trainer.train() (1 step, HF generate)...")
        print("     This may take 30-120s depending on GPU...")
        step_t0 = time.time()
        trainer.train()
        step_time = time.time() - step_t0

        vram = _vram_gb()
        duration = time.time() - t0

        # Validate
        notes = [
            f"Trainer init param: {init_method_used}",
            f"Reward call count: {call_counts['reward']} (expected > 0)",
            f"VRAM peak: {vram:.1f} GB",
            f"Step time: {step_time:.1f}s",
        ]

        issues = []
        if call_counts["reward"] == 0:
            issues.append("CRITICAL: reward function was never called!")
        if vram > 35.0:
            issues.append(
                f"WARNING: VRAM {vram:.1f} GB > 35 GB (may conflict with Blue model)"
            )
        if step_time > 300:
            issues.append(
                f"WARNING: step time {step_time:.0f}s > 300s (suspected hang/OOM)"
            )

        for iss in issues:
            notes.append(iss)

        # Store step time for S4 comparison
        _shared["s3_step_time"] = step_time

        if call_counts["reward"] == 0:
            result.failed(
                error="reward function not called",
                diagnosis=(
                    "GRPOTrainer didn't invoke reward_funcs. "
                    "Possible: dataset format incompatible, or TRL version doesn't "
                    "support this reward interface. Check TRL >= 0.16."
                ),
                duration=duration,
                vram_gb=vram,
            )
        else:
            result.passed(notes, duration, vram)

    except ImportError as e:
        result.failed(
            error=str(e),
            diagnosis="Import failed. TRL/datasets not installed.",
            duration=time.time() - t0,
        )
    except RuntimeError as e:
        err_str = str(e)
        # Detect known VL-related errors
        if any(
            x in err_str for x in ["image", "vision", "pixel_values", "process_vision"]
        ):
            result.failed(
                error=f"RuntimeError (vision-related): {e}",
                diagnosis=(
                    "KNOWN TRL+VL LIMITATION: GRPOTrainer may not handle Qwen2.5-VL's "
                    "vision processor format automatically. "
                    "Workaround: use text-only prompts (no image token) for GRPO training, "
                    "relying on the model's chart-domain SFT weights rather than image input. "
                    "This is acceptable for Red Agent task (generates text config, not reads images). "
                    "Alternatively: pre-process image tokens into text representations."
                ),
                duration=time.time() - t0,
                vram_gb=_vram_gb(),
            )
        elif "CUDA out of memory" in err_str:
            result.failed(
                error=f"OOM: {e}",
                diagnosis=(
                    f"VRAM OOM during S3. Current peak: {_vram_gb():.1f} GB. "
                    "Try: reduce num_generations from 4 to 2, or max_completion_length to 32."
                ),
                duration=time.time() - t0,
                vram_gb=_vram_gb(),
            )
        else:
            result.failed(
                error=f"RuntimeError: {e}\n{traceback.format_exc()}",
                diagnosis="Unexpected runtime error. Check full traceback.",
                duration=time.time() - t0,
                vram_gb=_vram_gb(),
            )
    except Exception as e:
        result.failed(
            error=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
            diagnosis="Unexpected error in S3. Check traceback above.",
            duration=time.time() - t0,
            vram_gb=_vram_gb(),
        )

    return result


# ---------------------------------------------------------------------------
# Phase S4: vLLM Rollout Integration (CRITICAL RISK POINT)
# ---------------------------------------------------------------------------


def phase_s4_vllm_rollout(vllm_host: str, vllm_port: int) -> PhaseResult:
    """
    Validate: GRPOTrainer(use_vllm=True) + Unsloth FastVisionModel via vLLM rollout.

    This is the highest-risk phase. Known failure modes:
      (a) TRL use_vllm doesn't support image/vision input in messages
      (b) Unsloth FastVisionModel weight sync to vLLM engine fails
      (c) vLLM version incompatible with TRL GRPO weight broadcast API
      (d) GRPOConfig doesn't have use_vllm (TRL version too old)

    If this fails:
      Decision = fallback to HF generate rollout (S3 already validated),
      reduce group_size 16 → 8. Smoke test is "3/4 pass" = proceed with trainer.py refactor.

    PRECONDITION: A vLLM server must be running on vllm_host:vllm_port.
      Start with:
        CUDA_VISIBLE_DEVICES=<gpu_id> python -m vllm.entrypoints.openai.api_server \\
          --model Qwen/Qwen2.5-VL-3B-Instruct \\
          --dtype bfloat16 \\
          --port 8001 \\
          --gpu-memory-utilization 0.35 \\
          --max-model-len 2048

    JUDGMENT CALL on TRL vLLM API:
      TRL 0.16+ GRPOConfig supports use_vllm=True. The config fields are:
        - use_vllm: bool
        - vllm_server_host: str (some versions: vllm_server_host OR vllm_host)
        - vllm_server_port: int (some versions: vllm_server_port OR vllm_port)
      The exact field names may differ between TRL 0.16/0.17/0.18.
      This script uses the 0.17+ names; adjust if you get AttributeError on config fields.

    ADDITIONAL JUDGMENT CALL:
      TRL's vLLM rollout for GRPO uses a client-server approach where:
      - The trainer sends prompts to the vLLM server for generation (rollout)
      - The trainer uses the local model for gradient computation
      This is DIFFERENT from embedding vLLM in-process.
      Weight synchronization (keeping vLLM server weights in sync with updated policy)
      may require TRL-specific vLLM server patches. Check TRL docs for
      "vllm_server_host" + "weight sync" for the exact protocol.
    """
    result = PhaseResult("S4", "vLLM rollout (GRPOTrainer use_vllm=True)")
    _reset_vram_peak()
    t0 = time.time()

    # --- PRECONDITION: check vLLM server reachability ---
    print(f"\n[S4] Checking vLLM server at {vllm_host}:{vllm_port}...")
    server_reachable = False
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3)
        connect_result = sock.connect_ex((vllm_host, vllm_port))
        sock.close()
        server_reachable = connect_result == 0
    except Exception as e:
        server_reachable = False

    if not server_reachable:
        result.skipped(
            reason=(
                f"vLLM server not reachable at {vllm_host}:{vllm_port}. S4 SKIPPED.\n"
                f"  To run S4, start vLLM server first:\n"
                f"    CUDA_VISIBLE_DEVICES=<gpu_id> python -m vllm.entrypoints.openai.api_server \\\n"
                f"      --model Qwen/Qwen2.5-VL-3B-Instruct \\\n"
                f"      --dtype bfloat16 \\\n"
                f"      --port {vllm_port} \\\n"
                f"      --gpu-memory-utilization 0.35 \\\n"
                f"      --max-model-len 2048\n"
                f"  Then re-run: python tests/smoke_grpo_unsloth_vl.py --phase=S4"
            )
        )
        print(f"     SKIP: server not reachable at {vllm_host}:{vllm_port}")
        print(f"     Run S4 separately after starting the vLLM server.")
        return result

    print(f"     vLLM server reachable at {vllm_host}:{vllm_port}")

    try:
        import torch
        import trl
        from datasets import Dataset  # type: ignore[import]
        from trl import GRPOConfig, GRPOTrainer  # type: ignore[import]

        model = _shared.get("model")
        tokenizer = _shared.get("tokenizer")
        if model is None or tokenizer is None:
            result.failed(
                error="S1 model not loaded",
                diagnosis="Run S1 first (or run --phase=all)",
            )
            return result

        # Check that GRPOConfig has use_vllm attribute
        # JUDGMENT CALL: TRL < 0.16 doesn't have this — fail fast with clear message
        test_config = GRPOConfig(output_dir="/tmp/smoke_test_attr_check")
        if not hasattr(test_config, "use_vllm"):
            result.failed(
                error="GRPOConfig has no 'use_vllm' attribute",
                diagnosis=(
                    f"TRL version {trl.__version__} doesn't support vLLM rollout. "
                    "Need TRL >= 0.16. Upgrade: pip install trl>=0.16"
                ),
                duration=time.time() - t0,
            )
            return result

        call_counts = {"reward": 0}

        def counting_reward_s4(prompts, completions, **kwargs) -> list[float]:
            n = len(completions)
            call_counts["reward"] += 1
            print(f"     [reward-s4] call #{call_counts['reward']}, n_completions={n}")
            return [random.uniform(0.0, 1.0) for _ in range(n)]

        dummy_dataset = Dataset.from_list(_DUMMY_DATASET_RECORDS)

        # JUDGMENT CALL on vLLM GRPOConfig fields:
        # TRL 0.17 uses: vllm_server_host, vllm_server_port
        # Some versions use: vllm_host, vllm_port (older naming)
        # Build the config dict and try both naming schemes.
        config_kwargs_primary = {
            "output_dir": "/tmp/smoke_grpo_s4",
            "max_steps": 1,
            "num_generations": 4,
            "per_device_train_batch_size": 1,
            "bf16": True,
            "max_completion_length": 64,
            "gradient_accumulation_steps": 1,
            "report_to": "none",
            "logging_steps": 1,
            "remove_unused_columns": False,
            "use_vllm": True,
            "vllm_server_host": vllm_host,
            "vllm_server_port": vllm_port,
        }

        # Try primary naming; if TypeError on vllm_server_host/port, try alternate
        grpo_config = None
        config_variant_used = None

        for variant_name, extra_kwargs in [
            ("primary (vllm_server_host/port)", {}),
            (
                "alternate (vllm_host/port)",
                {
                    "vllm_server_host": None,
                    "vllm_server_port": None,
                    "vllm_host": vllm_host,
                    "vllm_port": vllm_port,
                },
            ),
        ]:
            try:
                kwargs = {
                    k: v for k, v in config_kwargs_primary.items() if v is not None
                }
                kwargs.update({k: v for k, v in extra_kwargs.items() if v is not None})
                grpo_config = GRPOConfig(**kwargs)
                config_variant_used = variant_name
                print(f"     GRPOConfig variant: {variant_name}")
                break
            except TypeError as e:
                print(f"     GRPOConfig variant '{variant_name}' failed: {e}")
                continue

        if grpo_config is None:
            result.failed(
                error="GRPOConfig creation failed with all vLLM field name variants",
                diagnosis=(
                    "TRL GRPOConfig doesn't accept the expected vLLM server fields. "
                    "SERVER FIX: check 'trl.GRPOConfig' source for the exact field names "
                    "for vLLM server host/port in the installed version."
                ),
                duration=time.time() - t0,
            )
            return result

        print("[S4] Initializing GRPOTrainer (use_vllm=True)...")

        trainer = None
        init_method_used = None
        for init_kwargs in [
            {"processing_class": tokenizer},
            {"tokenizer": tokenizer},
        ]:
            try:
                trainer = GRPOTrainer(
                    model=model,
                    args=grpo_config,
                    reward_funcs=[counting_reward_s4],
                    train_dataset=dummy_dataset,
                    **init_kwargs,
                )
                init_method_used = list(init_kwargs.keys())[0]
                break
            except TypeError as e:
                print(
                    f"     Trainer init failed with {list(init_kwargs.keys())[0]}: {e}"
                )
                continue

        if trainer is None:
            result.failed(
                error="GRPOTrainer init failed with all parameter combinations",
                diagnosis="GRPOTrainer API mismatch. Check TRL version.",
                duration=time.time() - t0,
            )
            return result

        print("[S4] Running trainer.train() (1 step, vLLM rollout)...")
        print("     Expected: faster than S3 (vLLM throughput advantage)")
        step_t0 = time.time()
        trainer.train()
        step_time = time.time() - step_t0

        vram = _vram_gb()
        duration = time.time() - t0

        s3_step_time = _shared.get("s3_step_time")
        speedup_str = ""
        if s3_step_time and s3_step_time > 0:
            ratio = s3_step_time / max(step_time, 0.1)
            speedup_str = f" ({ratio:.1f}x vs S3 HF generate)"

        notes = [
            f"Config variant: {config_variant_used}",
            f"Trainer init param: {init_method_used}",
            f"Reward call count: {call_counts['reward']} (expected > 0)",
            f"VRAM peak: {vram:.1f} GB",
            f"Step time: {step_time:.1f}s{speedup_str}",
        ]

        issues = []
        if call_counts["reward"] == 0:
            issues.append("CRITICAL: reward function was never called (vLLM path)")
        if vram > 40.0:
            issues.append(
                f"WARNING: VRAM {vram:.1f} GB > 40 GB (risk of OOM with Blue model)"
            )
        if s3_step_time and step_time > s3_step_time:
            issues.append(
                f"WARNING: vLLM step ({step_time:.1f}s) slower than HF generate ({s3_step_time:.1f}s). "
                "Expected vLLM to be faster. Check if vLLM rollout actually used."
            )

        for iss in issues:
            notes.append(iss)

        if call_counts["reward"] == 0:
            result.failed(
                error="reward function not called in vLLM path",
                diagnosis="vLLM rollout path didn't invoke reward_funcs. Check TRL vLLM integration.",
                duration=duration,
                vram_gb=vram,
            )
        else:
            result.passed(notes, duration, vram)

    except ImportError as e:
        result.failed(
            error=str(e),
            diagnosis="Import error. TRL/datasets not installed.",
            duration=time.time() - t0,
        )
    except RuntimeError as e:
        err_str = str(e)
        if (
            "weight" in err_str.lower()
            or "sync" in err_str.lower()
            or "broadcast" in err_str.lower()
        ):
            result.failed(
                error=f"RuntimeError (weight sync): {e}",
                diagnosis=(
                    "KNOWN RISK: Unsloth FastVisionModel weight sync to vLLM server failed. "
                    "TRL's vLLM integration uses a weight broadcast protocol that may not be "
                    "compatible with Unsloth's modified model structure. "
                    "DECISION: fallback to HF generate rollout (S3 validated). "
                    "group_size: 16 → 8 to compensate."
                ),
                duration=time.time() - t0,
                vram_gb=_vram_gb(),
            )
        elif "image" in err_str or "vision" in err_str or "pixel" in err_str:
            result.failed(
                error=f"RuntimeError (vision input): {e}",
                diagnosis=(
                    "KNOWN RISK: TRL vLLM rollout doesn't support vision/image input in prompts. "
                    "Workaround: use text-only GRPO prompts (no image token). "
                    "Red Agent task can be reformulated as text-only config generation. "
                    "DECISION: use text-only prompts in production + HF generate if needed."
                ),
                duration=time.time() - t0,
                vram_gb=_vram_gb(),
            )
        elif "connection" in err_str.lower() or "refused" in err_str.lower():
            result.failed(
                error=f"Connection error: {e}",
                diagnosis=(
                    f"TRL couldn't connect to vLLM server at {vllm_host}:{vllm_port}. "
                    "Server port check passed but TRL connection failed. "
                    "Possible: TRL uses a different endpoint or auth. Check TRL vLLM docs."
                ),
                duration=time.time() - t0,
                vram_gb=_vram_gb(),
            )
        else:
            result.failed(
                error=f"RuntimeError: {e}\n{traceback.format_exc()}",
                diagnosis=(
                    "Unexpected runtime error in S4 vLLM path. "
                    "DECISION: if S3 passed, proceed with HF generate fallback."
                ),
                duration=time.time() - t0,
                vram_gb=_vram_gb(),
            )
    except Exception as e:
        result.failed(
            error=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
            diagnosis=(
                "Unexpected error in S4. "
                "If S3 passed, this is a partial pass — fallback to HF generate is safe."
            ),
            duration=time.time() - t0,
            vram_gb=_vram_gb(),
        )

    return result


# ---------------------------------------------------------------------------
# Dry-run mode: import check only
# ---------------------------------------------------------------------------


def run_dry_run():
    """
    Only perform import checks and version detection. No GPU, no model loading.
    """
    print("\n" + "=" * 60)
    print("DRY-RUN MODE: import check only (no GPU required)")
    print("=" * 60)

    libs_to_check = [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("trl", "trl"),
        ("unsloth", "unsloth"),
        ("unsloth.FastVisionModel", "unsloth"),
        ("vllm", "vllm"),
        ("peft", "peft"),
        ("datasets", "datasets"),
        ("accelerate", "accelerate"),
    ]

    all_ok = True
    for display_name, module_name in libs_to_check:
        try:
            mod = __import__(module_name)
            # Try sub-attribute if needed
            if "." in display_name:
                for attr in display_name.split(".")[1:]:
                    mod = getattr(mod, attr)
            version = getattr(
                mod if "." not in display_name else __import__(module_name),
                "__version__",
                "unknown",
            )
            print(f"  [OK]   {display_name:<40} {version}")
        except ImportError as e:
            print(f"  [WARN] {display_name:<40} NOT INSTALLED ({e})")
            all_ok = False
        except AttributeError as e:
            print(f"  [WARN] {display_name:<40} module ok but attr missing ({e})")

    print()

    # Check GRPOTrainer and GRPOConfig exist in TRL
    print("TRL API checks:")
    try:
        from trl import GRPOConfig, GRPOTrainer  # type: ignore[import]

        print("  [OK]   from trl import GRPOConfig, GRPOTrainer")

        # Check key config fields
        import inspect

        try:
            cfg_fields = inspect.signature(GRPOConfig.__init__).parameters
            for field in [
                "use_vllm",
                "num_generations",
                "vllm_server_host",
                "vllm_server_port",
                "max_completion_length",
            ]:
                if field in cfg_fields:
                    print(f"  [OK]   GRPOConfig.{field} exists")
                else:
                    print(
                        f"  [WARN] GRPOConfig.{field} NOT FOUND (may be named differently)"
                    )
        except Exception as e:
            print(f"  [WARN] Could not inspect GRPOConfig fields: {e}")

        try:
            trainer_params = inspect.signature(GRPOTrainer.__init__).parameters
            for field in ["reward_funcs", "processing_class", "tokenizer"]:
                if field in trainer_params:
                    print(f"  [OK]   GRPOTrainer.__init__.{field} exists")
                else:
                    print(f"  [WARN] GRPOTrainer.__init__.{field} NOT FOUND")
        except Exception as e:
            print(f"  [WARN] Could not inspect GRPOTrainer params: {e}")

    except ImportError:
        print("  [WARN] TRL not installed — GRPOTrainer/GRPOConfig not available")

    # Check Unsloth FastVisionModel
    print("\nUnsloth API checks:")
    try:
        from unsloth import FastVisionModel  # type: ignore[import]

        print("  [OK]   from unsloth import FastVisionModel")
        for method in ["from_pretrained", "get_peft_model"]:
            if hasattr(FastVisionModel, method):
                print(f"  [OK]   FastVisionModel.{method} exists")
            else:
                print(f"  [WARN] FastVisionModel.{method} NOT FOUND")
    except ImportError:
        print("  [WARN] Unsloth not installed — FastVisionModel not available")

    print("\n" + ("=" * 60))
    if all_ok:
        print("DRY-RUN: All imports OK (ready for GPU phases)")
    else:
        print("DRY-RUN: Some imports MISSING (expected if running on local Mac)")
        print("         Install required packages in adviz-grpo conda env on server:")
        print(
            "         pip install trl>=0.16 unsloth>=2024.12 vllm>=0.6 peft accelerate datasets"
        )
    print("=" * 60)


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------


def print_summary(results: list[PhaseResult]):
    print("\n" + "=" * 60)
    print("SMOKE TEST SUMMARY")
    print("=" * 60)

    phase_labels = {
        "S1": "model load (Unsloth VL-3B + LoRA)",
        "S2": "GRPOTrainer init",
        "S3": "one step HF generate",
        "S4": "vLLM rollout",
    }

    passed_count = 0
    skipped_count = 0
    failed_count = 0

    for r in results:
        label = phase_labels.get(r.phase, r.description)
        if r.status == "PASS":
            passed_count += 1
            vram_str = f"{r.vram_gb:.1f} GB" if r.vram_gb > 0 else "N/A"
            time_str = f"{r.duration:.1f}s"
            print(f"  {r.phase} ({label}):  PASS  ({vram_str},  {time_str})")
            for note in r.notes:
                print(f"       {note}")
        elif r.status == "SKIP":
            skipped_count += 1
            print(f"  {r.phase} ({label}):  SKIP")
            for note in r.notes:
                print(f"       {note}")
        else:
            failed_count += 1
            print(f"  {r.phase} ({label}):  FAIL")
            print(f"       Error: {r.error[:200]}{'...' if len(r.error) > 200 else ''}")
            print(f"       Diagnosis: {r.diagnosis}")

    print("-" * 60)

    # Decision logic
    s1_pass = any(r.phase == "S1" and r.status == "PASS" for r in results)
    s2_pass = any(r.phase == "S2" and r.status == "PASS" for r in results)
    s3_pass = any(r.phase == "S3" and r.status == "PASS" for r in results)
    s4_pass = any(r.phase == "S4" and r.status == "PASS" for r in results)
    s4_skip = any(r.phase == "S4" and r.status == "SKIP" for r in results)

    print("\nDecision:")
    if s1_pass and s2_pass and s3_pass and s4_pass:
        print("  ALL PASS: Full GRPO pipeline validated.")
        print("  Proceed with trainer.py refactor (v13 GRPO plan, ~10 days).")
        print("  Use vLLM rollout with num_generations=16 in production.")
    elif s1_pass and s2_pass and s3_pass and (not s4_pass):
        if s4_skip:
            print("  S1-S3 PASS, S4 SKIPPED (vLLM server not started).")
            print("  Run S4 separately after starting vLLM server on port 8001.")
            print(
                "  For now: S3 validates HF generate path — safe to proceed with trainer.py refactor."
            )
        else:
            print("  S1-S3 PASS, S4 FAIL: vLLM rollout not supported in this config.")
            print("  DECISION: fallback to HF generate rollout.")
            print("    - group_size: 16 -> 8 (to compensate for slower HF generate)")
            print("    - trainer.py refactor proceeds (10-day estimate unchanged)")
            print("    - vLLM rollout can be retried in future (not blocking)")
    elif s1_pass and s2_pass and not s3_pass:
        print("  S1-S2 PASS, S3 FAIL: One GRPO step failed.")
        print("  DECISION: investigate S3 error before proceeding.")
        print("    - Check vision prompt format compatibility with TRL GRPOTrainer")
        print(
            "    - May need to use text-only prompts for GRPO (Red Agent can work text-only)"
        )
        print("    - If text-only works: proceed with trainer.py refactor")
    elif s1_pass and not s2_pass:
        print("  S1 PASS, S2 FAIL: GRPOTrainer init failed.")
        print("  DECISION: investigate TRL version / API mismatch before proceeding.")
        print("    - Upgrade TRL: pip install --upgrade trl")
        print("    - Check TRL GRPOTrainer API docs for installed version")
    elif not s1_pass:
        print("  S1 FAIL: Model load failed.")
        print("  DECISION: fix model loading before anything else.")
        print("    - Upgrade unsloth: pip install --upgrade unsloth")
        print("    - Verify Qwen2.5-VL-3B-Instruct available in HF hub or local cache")
        print("    - Check VRAM availability (need >= 8 GB for 3B bf16)")
    else:
        print("  MIXED RESULTS: See individual phase status above.")

    print("=" * 60)


# ---------------------------------------------------------------------------
# Phase runner with result printing
# ---------------------------------------------------------------------------


def run_phase(result: PhaseResult) -> PhaseResult:
    """Print a phase result immediately after it finishes."""
    print(f"\n{'=' * 50}")
    status_str = result.status
    print(f"Phase {result.phase}: {status_str}")
    print(f"  Description: {result.description}")
    if result.status == "PASS":
        print(f"  Duration: {result.duration:.1f}s")
        if result.vram_gb > 0:
            print(f"  VRAM peak: {result.vram_gb:.1f} GB")
        for note in result.notes:
            print(f"  {note}")
    elif result.status == "FAIL":
        print(f"  Duration: {result.duration:.1f}s")
        print(
            f"  Error: {result.error[:300]}{'...' if len(result.error) > 300 else ''}"
        )
        print(f"  Diagnosis: {result.diagnosis}")
    else:
        for note in result.notes:
            print(f"  {note}")
    print(f"{'=' * 50}")
    return result


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main():
    args = parse_args()

    if args.dry_run:
        check_environment(dry_run=True)
        run_dry_run()
        return

    # Environment check (always run for GPU phases)
    check_environment(dry_run=False)

    results: list[PhaseResult] = []
    run_s1 = args.phase in ("S1", "all")
    run_s2 = args.phase in ("S2", "all")
    run_s3 = args.phase in ("S3", "all")
    run_s4 = args.phase in ("S4", "all")

    # S1: model load
    if run_s1:
        r = phase_s1_load_model(args.model_name)
        run_phase(r)
        results.append(r)

    # S2: trainer init (requires S1 model)
    if run_s2:
        if args.phase == "S2" and _shared.get("model") is None:
            print(
                "[S2] Note: running S2 standalone requires S1 model. Running S1 first..."
            )
            r1 = phase_s1_load_model(args.model_name)
            run_phase(r1)
            results.append(r1)
        r = phase_s2_init_trainer()
        run_phase(r)
        results.append(r)

    # S3: one step HF generate (requires S1 model)
    if run_s3:
        if _shared.get("model") is None and args.phase == "S3":
            print(
                "[S3] Note: running S3 standalone requires S1 model. Running S1 first..."
            )
            r1 = phase_s1_load_model(args.model_name)
            run_phase(r1)
            results.append(r1)
        r = phase_s3_one_step()
        run_phase(r)
        results.append(r)

    # S4: vLLM rollout (requires S1 model + external vLLM server)
    if run_s4:
        if _shared.get("model") is None and args.phase == "S4":
            print(
                "[S4] Note: running S4 standalone requires S1 model. Running S1 first..."
            )
            r1 = phase_s1_load_model(args.model_name)
            run_phase(r1)
            results.append(r1)
        r = phase_s4_vllm_rollout(args.vllm_host, args.vllm_port)
        run_phase(r)
        results.append(r)

    # Summary
    if results:
        print_summary(results)


if __name__ == "__main__":
    main()
