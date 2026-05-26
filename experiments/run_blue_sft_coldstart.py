"""Run Blue LoRA cold-start SFT from Misviz-synth labeled data.

Tier 3.2 (2026-05-26): Standalone script that instantiates a LoRAFineTuner
for the Blue agent with the same params as exp24c/d and calls
`coldstart_finetune` on the Misviz-synth SFT JSONL produced by
`build_blue_misviz_sft.py`.

The resulting adapter can then be loaded into vLLM for direct Misviz eval
(SFT-only Blue) and/or as the prior_adapter for a subsequent GRPO run
(SFT + GRPO Blue).

Usage:
    PYTHONPATH=/tmp/nvml_shim_path python experiments/run_blue_sft_coldstart.py \
        --sft-path data/blue_misviz_synth_sft_v1.jsonl \
        --output-dir outputs/exp24e_blue_sft_coldstart \
        --seed 42
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.lora_finetuner import LoRAConfig, LoRAFineTuner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-path", required=True, help="Path to Blue SFT JSONL")
    ap.add_argument(
        "--output-dir", default="outputs/exp24e_blue_sft_coldstart",
        help="Base output dir for the cold-start adapter"
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--num-epochs", type=int, default=3)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument(
        "--base-model",
        default="unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit",
    )
    args = ap.parse_args()

    sft_path = Path(args.sft_path)
    if not sft_path.exists():
        logger.error(f"SFT path not found: {sft_path}")
        return 1

    # Count records
    n_records = sum(1 for line in open(sft_path) if line.strip())
    logger.info(f"SFT data: {sft_path} ({n_records} records)")

    output_dir = Path(args.output_dir) / f"blue-agent-evolved_lora_checkpoints_seed{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build Blue LoRA config (same as exp24c/d blue_lora block)
    config = LoRAConfig(
        backend="vllm",
        base_model=args.base_model,
        use_vision_model=True,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        warmup_steps=10,
        max_seq_length=4096,
        bf16=True,
        vllm_adapter_name="blue-agent-evolved",
        finetune_every_n_epochs=1,
        min_episodes_for_finetune=1,
        epo_entropy_coef=0.0,
        output_dir=output_dir,
        gguf_output_dir=Path(args.output_dir) / "gguf",
    )

    logger.info(
        f"LoRA config: r={config.lora_r} alpha={config.lora_alpha} "
        f"lr={config.learning_rate} epochs={config.num_train_epochs}"
    )

    # Effective gradient steps: n_records / (batch * grad_accum) * epochs
    eff_steps = (n_records // (config.per_device_train_batch_size * config.gradient_accumulation_steps)) * config.num_train_epochs
    logger.info(f"Effective gradient steps: ~{eff_steps}")

    finetuner = LoRAFineTuner(config)

    logger.info("Starting cold-start finetune...")
    result = finetuner.coldstart_finetune(sft_path)

    if result.get("success"):
        logger.info("=== Blue SFT cold-start SUCCESS ===")
        logger.info(f"  adapter_path: {result['adapter_path']}")
        logger.info(f"  training_loss: {result.get('training_loss')}")
        logger.info(f"  train_runtime: {result.get('train_runtime')}")
        # Save result summary
        summary_path = output_dir / "sft_result.json"
        with open(summary_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        logger.info(f"  Summary: {summary_path}")
        return 0
    else:
        logger.error(f"=== Blue SFT cold-start FAILED ===")
        logger.error(f"  error: {result.get('error')}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
