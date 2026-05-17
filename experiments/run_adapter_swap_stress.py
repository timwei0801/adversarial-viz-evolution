#!/usr/bin/env python3
"""Real 100-iteration stress test for AdapterSwapManager (v15 Phase 0).

Runs `AdapterSwapManager.swap_adapter` 100 times against a real
`BlueInferenceServer` to validate that the swap path is robust enough for the
v15 Sequential dual-GRPO training loop (~60 swaps over 30 epochs, plus margin).

What this test covers (and what it does NOT):
    COVERED — exercised with real components:
        - BlueInferenceServer .start() / .stop() lifecycle 100x
        - HTTP /health probe over a real socket
        - nvidia-smi VRAM polling on the real GPU
        - AdapterSwapManager retry / fallback / timeout logic

    NOT COVERED — out of scope here:
        - Real LoRA adapter hot-loading into a live vLLM process. In v15 the
          factory closure is what handles that cost; here we use a no-op
          BlueAgent because real VLM weight load takes minutes per swap and
          is orthogonal to lifecycle correctness.

Pass criteria (per v15 master-spec §5.3):
    - 100 / 100 swaps succeed
    - mean swap_time < 60 s  (master-spec target was <90s per swap; <60 mean
      gives 30s headroom for real LoRA loads added later)
    - max vram_peak_during_swap_gb < 30 GB

Usage:
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \\
        experiments/run_adapter_swap_stress.py

    # Optional flags
    --n 100             total swaps (default 100)
    --rotate 10         number of distinct fake adapter paths to rotate among
    --gpu 0             GPU device index to monitor

Exit code 0 on full pass; 1 on any failure or threshold breach.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Ensure repo root is importable when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from loguru import logger

from src.training.adapter_swap_manager import AdapterSwapManager
from src.training.blue_inference_server import BlueInferenceServer


# ---------------------------------------------------------------------------
# Factory: builds a real BlueInferenceServer with a no-op BlueAgent.
# In production v15, the closure here would build a fresh BlueAgent with the
# requested LoRA adapter wired into its vLLM client. Here we keep it cheap
# so we can run 100 iterations in minutes rather than hours.
# ---------------------------------------------------------------------------

def make_server_factory():
    """Return a callable `(adapter_path) -> BlueInferenceServer` for testing.

    The returned factory:
      - Logs the requested adapter path (so we can verify rotation)
      - Constructs a BlueInferenceServer with blue_agent=None (no inference work)
      - Returns the un-started server; the manager calls .start()
    """

    def factory(*, adapter_path: str) -> BlueInferenceServer:
        logger.info(f"[StressFactory] building server for adapter={adapter_path!r}")
        # blue_agent=None is acceptable: /health endpoint does not need an agent.
        # /critique would hit None and fall back to keyword heuristic, but we
        # don't call /critique in this test.
        return BlueInferenceServer(blue_agent=None, host="127.0.0.1", port=0)

    return factory


# ---------------------------------------------------------------------------
# Main stress loop
# ---------------------------------------------------------------------------

def run_stress(
    n_iterations: int,
    rotate: int,
    gpu_index: int,
) -> Dict[str, Any]:
    """Run the swap stress test. Returns a results summary dict."""
    fake_adapters = [f"/fake/adapter_v{i}" for i in range(rotate)]
    logger.info(
        f"[Stress] starting {n_iterations} swaps, rotating among "
        f"{rotate} adapter paths, GPU{gpu_index}"
    )

    manager = AdapterSwapManager(
        server_factory=make_server_factory(),
        max_retries=2,
        timeouts={
            "shutdown": 60.0,
            "gpu_release": 30.0,
            "startup": 120.0,
            "health": 30.0,
        },
        gpu_index=gpu_index,
    )

    metrics: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    t_start = time.monotonic()

    try:
        for i in range(n_iterations):
            adapter = fake_adapters[i % rotate]
            fallback = fake_adapters[0]
            iter_start = time.monotonic()
            result = manager.swap_adapter(adapter, fallback_path=fallback)
            iter_elapsed = time.monotonic() - iter_start

            row = {
                "iter": i,
                "adapter": adapter,
                "success": result["success"],
                "elapsed_sec": result["elapsed_sec"],
                "wall_sec": iter_elapsed,
                "vram_peak_gb": result["vram_peak_during_swap_gb"],
                "active_adapter": result["active_adapter_path"],
                "error": result["error"],
            }
            metrics.append(row)

            if not result["success"]:
                failures.append(row)
                logger.error(
                    f"[Stress] iter {i} FAILED: error={result['error']}"
                )
            else:
                # Assert per-iter health right away — manager's health_check
                # should return True between swaps.
                if not manager.health_check():
                    row["post_health_fail"] = True
                    failures.append(row)
                    logger.error(f"[Stress] iter {i} health_check returned False")

            if (i + 1) % 10 == 0:
                logger.info(
                    f"[Stress] progress: {i + 1}/{n_iterations} done, "
                    f"{len(failures)} failures so far"
                )
    finally:
        # Best-effort cleanup of whatever's running at the end.
        try:
            manager._force_teardown_current()  # type: ignore[attr-defined]
        except Exception as exc:
            logger.warning(f"[Stress] final teardown raised: {exc!r}")

    total_elapsed = time.monotonic() - t_start

    successes = [m for m in metrics if m["success"]]
    elapsed_values = [m["elapsed_sec"] for m in metrics]
    vram_values = [m["vram_peak_gb"] for m in metrics]

    summary: Dict[str, Any] = {
        "n_iterations": n_iterations,
        "n_success": len(successes),
        "n_failure": len(failures),
        "total_wall_sec": total_elapsed,
        "mean_swap_sec": statistics.mean(elapsed_values) if elapsed_values else 0.0,
        "median_swap_sec": statistics.median(elapsed_values) if elapsed_values else 0.0,
        "max_swap_sec": max(elapsed_values) if elapsed_values else 0.0,
        "max_vram_peak_gb": max(vram_values) if vram_values else 0.0,
        "failures": failures,
    }
    return summary


# ---------------------------------------------------------------------------
# Reporting + pass/fail evaluation
# ---------------------------------------------------------------------------

def evaluate(summary: Dict[str, Any]) -> bool:
    """Print summary + return True if all pass criteria met."""
    print()
    print("=" * 72)
    print("AdapterSwapManager 100-iter Stress Test — Summary")
    print("=" * 72)
    print(f"  Iterations         : {summary['n_iterations']}")
    print(f"  Successes          : {summary['n_success']}")
    print(f"  Failures           : {summary['n_failure']}")
    print(f"  Total wall time    : {summary['total_wall_sec']:.1f} s")
    print(f"  Mean swap time     : {summary['mean_swap_sec']:.2f} s")
    print(f"  Median swap time   : {summary['median_swap_sec']:.2f} s")
    print(f"  Max swap time      : {summary['max_swap_sec']:.2f} s")
    print(f"  Max VRAM peak      : {summary['max_vram_peak_gb']:.2f} GB")
    print("=" * 72)

    # Pass criteria
    all_success = summary["n_success"] == summary["n_iterations"]
    mean_ok = summary["mean_swap_sec"] < 60.0
    vram_ok = summary["max_vram_peak_gb"] < 30.0

    print(f"  PASS: 100/100 success         : {all_success}")
    print(f"  PASS: mean swap_time < 60s    : {mean_ok}")
    print(f"  PASS: max VRAM peak  < 30 GB  : {vram_ok}")
    print("=" * 72)

    if summary["failures"]:
        print("\nFailure details:")
        for f in summary["failures"][:5]:
            print(f"  iter {f['iter']}: {f.get('error')}")
        if len(summary["failures"]) > 5:
            print(f"  ... and {len(summary['failures']) - 5} more")

    return all_success and mean_ok and vram_ok


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="AdapterSwapManager stress test")
    parser.add_argument("--n", type=int, default=100, help="number of swap iterations")
    parser.add_argument("--rotate", type=int, default=10, help="distinct adapter paths")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device index to monitor")
    args = parser.parse_args()

    summary = run_stress(
        n_iterations=args.n,
        rotate=args.rotate,
        gpu_index=args.gpu,
    )
    passed = evaluate(summary)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
