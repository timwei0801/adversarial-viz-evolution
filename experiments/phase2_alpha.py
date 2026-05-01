"""
Phase 2 Alpha Experiment

CLI entry point for α track (no-training critic-guided inference).

Compares with-critic vs without-critic on the test dataset,
outputs summary JSON with per-dimension stats and paired t-test.

Usage:
    # Normal run (requires vLLM server + Blue checkpoint)
    python experiments/phase2_alpha.py \
        --config experiments/configs/phase2_alpha_v5critic.yaml

    # Smoke test (no GPU, no vLLM needed)
    python experiments/phase2_alpha.py \
        --config experiments/configs/phase2_alpha_v5critic.yaml \
        --smoke-test
"""

import argparse
import json
import sys
from pathlib import Path

import yaml
from loguru import logger

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.training.phase2_alpha_runner import Phase2AlphaRunner
from src.training.phase2_pipeline import Phase2Config


def _load_config(config_path: Path, smoke_test_override: bool) -> Phase2Config:
    """Load YAML config and build Phase2Config."""
    with open(config_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if raw is None:
        raw = {}

    cfg = Phase2Config(
        blue_checkpoint_path=raw.get("blue_checkpoint_path", ""),
        blue_adapter_name=raw.get("blue_adapter_name", "blue-v5"),
        test_dataset_path=Path(
            raw.get("test_dataset_path", "src/data/phase2_test_datasets.jsonl")
        ),
        max_refinement_iterations=int(raw.get("max_refinement_iterations", 3)),
        output_dir=Path(raw.get("output_dir", "outputs/phase2")),
        smoke_test=smoke_test_override or bool(raw.get("smoke_test", False)),
    )
    return cfg


def _load_datasets(config: Phase2Config) -> list:
    """Load JSONL dataset file, respecting smoke_test (5-record cap)."""
    import json as _json

    dataset_path = config.test_dataset_path
    if not dataset_path.exists():
        logger.error(f"Dataset file not found: {dataset_path}")
        sys.exit(1)

    records = []
    with open(dataset_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(_json.loads(line))

    if config.smoke_test:
        records = records[:5]
        logger.info(f"smoke_test mode: using first {len(records)} records")
    else:
        logger.info(f"Loaded {len(records)} dataset records from {dataset_path}")

    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2 Alpha: critic-guided inference quality comparison"
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run in smoke-test mode (no GPU, mock LLM, 5 datasets)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG logging",
    )
    args = parser.parse_args()

    # --- Logging ---
    log_level = "DEBUG" if args.debug else "INFO"
    logger.remove()
    logger.add(sys.stderr, level=log_level)

    logger.info(f"Phase 2 Alpha | config={args.config} | smoke_test={args.smoke_test}")

    # --- Config ---
    config = _load_config(args.config, smoke_test_override=args.smoke_test)
    logger.info(
        f"Config: blue_adapter={config.blue_adapter_name}, "
        f"output_dir={config.output_dir}, smoke_test={config.smoke_test}"
    )

    # --- Load datasets ---
    datasets = _load_datasets(config)
    if not datasets:
        logger.error("No datasets loaded, exiting.")
        sys.exit(1)

    # --- Build runner ---
    runner = Phase2AlphaRunner.from_config(config)

    # --- Determine output path ---
    fname = "smoke_alpha_results.json" if config.smoke_test else "alpha_results.json"
    output_path = config.output_dir / fname

    # --- Run ---
    results = runner.run(datasets, output_path=output_path)

    # --- Print summary ---
    summary = results.get("summary", {})
    logger.info("=" * 60)
    logger.info("ALPHA RUNNER SUMMARY")
    logger.info(f"  n_datasets  : {summary.get('n_datasets', 0)}")
    logger.info(f"  win_rate    : {summary.get('win_rate', 0.0):.3f}")
    logger.info(f"  reward_gain_mean: {summary.get('reward_gain_mean', 0.0):.4f}")
    logger.info(f"  reward_gain_std : {summary.get('reward_gain_std', 0.0):.4f}")
    logger.info("")
    logger.info("  Per-dimension delta (with_critic - without_critic):")
    for dim, delta in summary.get("per_dimension_delta", {}).items():
        logger.info(f"    {dim:<22}: {delta:+.4f}")
    logger.info("")
    logger.info("  Paired t-test (total reward):")
    ttest = summary.get("ttest", {}).get("total", {})
    logger.info(f"    t={ttest.get('t_statistic')}, "
                f"p={ttest.get('p_value')}, "
                f"sig_05={ttest.get('significant_05')}")
    logger.info("=" * 60)
    logger.info(f"Output: {output_path}")

    # Print final JSON summary to stdout for easy piping
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
