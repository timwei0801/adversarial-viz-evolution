"""
Phase 2 Gamma Track — Main Script

γ track: best-of-N SFT 自進化訓練入口。

Usage:
    # 完整訓練
    python experiments/phase2_gamma.py \
        --config experiments/configs/phase2_gamma_v5critic.yaml

    # Smoke test (無 GPU，mock 所有 LLM/LoRA)
    python experiments/phase2_gamma.py \
        --config experiments/configs/phase2_gamma_v5critic.yaml \
        --smoke-test

    # Resume from checkpoint
    python experiments/phase2_gamma.py \
        --config experiments/configs/phase2_gamma_v5critic.yaml \
        --resume outputs/phase2/gamma_v5critic/checkpoints/checkpoint_epoch_9.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from loguru import logger

# 確保 src/ 在 Python path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def load_datasets(path: Path) -> list:
    """從 JSONL 載入測試資料集。"""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    logger.info(f"Loaded {len(records)} datasets from {path}")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 2 Gamma Track — best-of-N SFT self-evolution training"
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML config (e.g. experiments/configs/phase2_gamma_v5critic.yaml)",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        default=False,
        help="Run smoke test (1 epoch, 5 datasets, N=2, mock LLM/LoRA)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to checkpoint JSON for resuming training",
    )
    args = parser.parse_args()

    # --- Load config ---
    if not args.config.exists():
        logger.error(f"Config file not found: {args.config}")
        return 1

    from src.training.phase2_gamma_trainer import GammaConfig, Phase2GammaTrainer

    config = GammaConfig.from_yaml(args.config)

    # CLI flag overrides YAML setting
    if args.smoke_test:
        config.smoke_test = True
        logger.info("Smoke test mode enabled via CLI flag")

    # Update output_dir name for smoke test
    if config.smoke_test:
        config.output_dir = config.output_dir.parent / "smoke_gamma"

    config.output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Config loaded: n_epochs={config.n_epochs}, best_of_n={config.best_of_n}, "
                f"smoke_test={config.smoke_test}")

    # --- Load datasets ---
    dataset_path = config.test_dataset_path
    if not dataset_path.is_absolute():
        dataset_path = _REPO_ROOT / dataset_path
    if not dataset_path.exists():
        logger.error(f"Dataset file not found: {dataset_path}")
        return 1

    datasets = load_datasets(dataset_path)
    if not datasets:
        logger.error("No datasets loaded, aborting")
        return 1

    # --- Build trainer ---
    logger.info("Building Phase2GammaTrainer...")
    trainer = Phase2GammaTrainer.from_config(config)

    # --- Resume ---
    if args.resume is not None:
        if not args.resume.exists():
            logger.error(f"Resume checkpoint not found: {args.resume}")
            return 1
        trainer.set_resume_checkpoint(args.resume)
        logger.info(f"Will resume from checkpoint: {args.resume}")

    # --- Train ---
    logger.info("Starting γ training...")
    metrics = trainer.train(datasets)

    # --- Save smoke results at predictable path ---
    if config.smoke_test:
        smoke_path = config.output_dir / "smoke_gamma_results.json"
        with open(smoke_path, "w", encoding="utf-8") as f:
            json.dump(metrics.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"Smoke test results saved to: {smoke_path}")

    # --- Summary ---
    logger.info("=" * 60)
    logger.info("Phase 2 Gamma Training Complete")
    logger.info(f"  Total epochs:           {metrics.total_epochs}")
    logger.info(f"  Final mean reward:      {metrics.final_mean_reward:.4f}")
    logger.info(f"  Improvement vs baseline:{metrics.improvement_vs_baseline:+.4f}")
    logger.info(f"  Finetune runs:          {len(metrics.finetune_history)}")
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
