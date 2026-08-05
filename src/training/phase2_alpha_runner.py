"""
Phase 2 Alpha Runner

α track: no-training inference comparing with/without critic quality.

Runs a test dataset through two pipelines (with critic, without critic),
collects AlphaEpisodes, outputs summary JSON with paired t-test results.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from loguru import logger
from scipy import stats

from src.training.phase2_episode_collector import AlphaEpisode, Phase2EpisodeCollector
from src.training.phase2_pipeline import Phase2Config, Phase2Pipeline, Phase2Result


class Phase2AlphaRunner:
    """
    α track: no-training inference, with/without critic comparison.
    """

    def __init__(
        self,
        pipeline_with_critic: Phase2Pipeline,
        pipeline_without_critic: Phase2Pipeline,
        collector: Phase2EpisodeCollector,
        config: Phase2Config,
    ) -> None:
        self.pipeline_with = pipeline_with_critic
        self.pipeline_without = pipeline_without_critic
        self.collector = collector
        self.config = config

    def run(
        self,
        datasets: List[Dict[str, Any]],
        output_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Run each dataset through both pipelines, collect episodes,
        compute summary stats + paired t-test, write JSON.

        Returns summary dict.
        """
        logger.info(f"Phase2AlphaRunner: starting on {len(datasets)} datasets")

        per_dataset: List[Dict[str, Any]] = []

        for i, record in enumerate(datasets):
            dataset_id = record.get("id", f"ds_{i:03d}")
            logger.info(f"  [{i+1}/{len(datasets)}] {dataset_id}")

            # --- with critic ---
            result_with = self.pipeline_with.run(record, use_critic=True)

            # --- without critic ---
            result_without = self.pipeline_without.run(record, use_critic=False)

            gain = result_with.rewards.get("total", 0.0) - result_without.rewards.get(
                "total", 0.0
            )

            episode = AlphaEpisode(
                dataset_id=dataset_id,
                with_critic_result=result_with,
                without_critic_result=result_without,
                reward_gain=gain,
            )
            self.collector.collect_alpha(episode)

            per_dataset.append(
                {
                    "dataset_id": dataset_id,
                    "domain": record.get("domain", "unknown"),
                    "with_critic": result_with.to_dict(),
                    "without_critic": result_without.to_dict(),
                    "reward_gain": gain,
                }
            )

        summary = self._build_summary(per_dataset)
        result_doc = {"per_dataset": per_dataset, "summary": summary}

        # --- Write output ---
        if output_path is None:
            fname = (
                "smoke_alpha_results.json"
                if self.config.smoke_test
                else "alpha_results.json"
            )
            output_path = self.config.output_dir / fname

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(result_doc, fh, indent=2, ensure_ascii=False)

        logger.info(f"Alpha results written -> {output_path}")
        return result_doc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_summary(self, per_dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute mean/std per dimension + paired t-test."""
        dims = [
            "no_misleading",
            "chart_type_fit",
            "visual_clarity",
            "data_ink_ratio",
            "aesthetic",
            "accessibility",
            "total",
        ]

        with_vals: Dict[str, List[float]] = {d: [] for d in dims}
        without_vals: Dict[str, List[float]] = {d: [] for d in dims}

        for item in per_dataset:
            for d in dims:
                with_vals[d].append(item["with_critic"]["rewards"].get(d, 0.0))
                without_vals[d].append(item["without_critic"]["rewards"].get(d, 0.0))

        def _stats(vals: List[float]) -> Dict[str, float]:
            if not vals:
                return {"mean": 0.0, "std": 0.0}
            mean = sum(vals) / len(vals)
            if len(vals) > 1:
                variance = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
                std = variance**0.5
            else:
                std = 0.0
            return {"mean": round(mean, 6), "std": round(std, 6)}

        with_summary = {d: _stats(with_vals[d]) for d in dims}
        without_summary = {d: _stats(without_vals[d]) for d in dims}

        # Paired t-test per dimension
        ttest: Dict[str, Dict[str, Any]] = {}
        for d in dims:
            w = with_vals[d]
            wo = without_vals[d]
            if len(w) >= 2 and len(set(v1 - v2 for v1, v2 in zip(w, wo))) > 1:
                t_stat, p_val = stats.ttest_rel(w, wo)
                ttest[d] = {
                    "t_statistic": round(float(t_stat), 6),
                    "p_value": round(float(p_val), 6),
                    "significant_05": bool(p_val < 0.05),
                }
            else:
                ttest[d] = {
                    "t_statistic": None,
                    "p_value": None,
                    "significant_05": None,
                    "note": "insufficient_samples_or_zero_variance",
                }

        alpha_summary = self.collector.get_alpha_summary()

        return {
            "n_datasets": len(per_dataset),
            "with_critic": with_summary,
            "without_critic": without_summary,
            "ttest": ttest,
            "reward_gain_mean": alpha_summary.get("reward_gain_mean", 0.0),
            "reward_gain_std": alpha_summary.get("reward_gain_std", 0.0),
            "win_rate": alpha_summary.get("win_rate", 0.0),
            "per_dimension_delta": alpha_summary.get("per_dimension_delta", {}),
        }

    @classmethod
    def from_config(cls, config: Phase2Config) -> "Phase2AlphaRunner":
        """
        Factory: build two pipelines (with/without critic) + collector.

        In smoke_test mode, both pipelines use MockBlueAgent / MockGeneratorAgent.
        """
        pipeline_with = Phase2Pipeline.from_config(config)

        # Pipeline without critic: same config, but critic wired to None
        # We build a second pipeline and override the critic to None.
        no_critic_config = Phase2Config(
            blue_checkpoint_path=config.blue_checkpoint_path,
            blue_adapter_name=config.blue_adapter_name,
            test_dataset_path=config.test_dataset_path,
            max_refinement_iterations=config.max_refinement_iterations,
            output_dir=config.output_dir,
            smoke_test=config.smoke_test,
        )
        pipeline_without = Phase2Pipeline.from_config(no_critic_config)
        # Force no-critic by setting critic=None; Pipeline.run(use_critic=False) handles the rest
        pipeline_without.critic = None

        collector = Phase2EpisodeCollector(
            mode="alpha",
            output_dir=config.output_dir,
            min_episodes=1,  # α doesn't finetune, so threshold is irrelevant
        )

        return cls(
            pipeline_with_critic=pipeline_with,
            pipeline_without_critic=pipeline_without,
            collector=collector,
            config=config,
        )
