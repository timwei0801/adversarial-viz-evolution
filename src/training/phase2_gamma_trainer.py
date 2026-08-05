"""
Phase 2 Gamma Trainer

γ track: 多 epoch best-of-N SFT 自進化訓練。

每個 epoch 對每筆 dataset 產生 N 個候選 chart（best-of-N），
透過 RewardCalculator 選出最佳候選，收集成 SFT training sample，
每 K epoch 呼叫 LoRAFineTuner 微調 LLM backbone。

ADR: docs/decisions/2026-05-02-phase2-implementation.md 第 3.5 章
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

from .lora_finetuner import LoRAConfig, LoRAFineTuner

# ---- Forward declarations (避免循環 import) ----
# Phase2Pipeline 和 Phase2EpisodeCollector 由 Backend A 實作，
# 這裡僅做型別宣告，runtime 才 import。


def _import_pipeline():
    from .phase2_pipeline import Phase2Pipeline  # type: ignore

    return Phase2Pipeline


def _import_collector():
    from .phase2_episode_collector import (  # type: ignore
        GammaEpisode,
        Phase2EpisodeCollector,
    )

    return Phase2EpisodeCollector, GammaEpisode


def _import_phase2config():
    from .phase2_pipeline import Phase2Config  # type: ignore

    return Phase2Config


# ---- Dataclasses ----


@dataclass
class GammaConfig:
    """
    γ 專用設定，包含 Phase2Config 的所有欄位並新增 γ 特有欄位。

    繼承語意：GammaConfig **組合** Phase2Config 而非繼承，
    以避免循環 import（Phase2Config 在 Backend A 的檔案）。
    實際使用時 GammaTrainer 會把 base fields 轉換成 Phase2Config。
    """

    # --- Phase2Config base fields ---
    blue_checkpoint_path: str = ""
    blue_adapter_name: str = "blue-v5"
    test_dataset_path: Path = Path("src/data/phase2_test_datasets.jsonl")
    max_refinement_iterations: int = 3
    output_dir: Path = Path("outputs/phase2/gamma_v5critic")
    smoke_test: bool = False

    # --- γ 專有欄位 ---
    n_epochs: int = 30
    best_of_n: int = 4
    finetune_every_n_epochs: int = 5
    lora_config: Optional[LoRAConfig] = None

    # --- Wandb ---
    wandb_project: str = "adversarial-viz-evolution"
    wandb_run_name: str = "phase2-gamma"

    @classmethod
    def from_yaml(cls, path: Path) -> "GammaConfig":
        """從 YAML 檔案載入設定。"""
        import yaml  # type: ignore

        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        lora_raw = raw.pop("lora", None)
        lora_cfg: Optional[LoRAConfig] = None
        if lora_raw:
            lora_cfg = LoRAConfig(
                **{
                    k: v
                    for k, v in lora_raw.items()
                    if k in LoRAConfig.__dataclass_fields__
                }
            )

        # 轉換 Path 欄位
        for key in ("test_dataset_path", "output_dir"):
            if key in raw:
                raw[key] = Path(raw[key])

        # 過濾掉非 GammaConfig 的欄位（如 wandb_*）
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        filtered["lora_config"] = lora_cfg
        return cls(**filtered)

    def to_phase2config(self) -> Any:
        """轉換成 Phase2Config（由 Backend A 實作）。"""
        Phase2Config = _import_phase2config()
        return Phase2Config(
            blue_checkpoint_path=self.blue_checkpoint_path,
            blue_adapter_name=self.blue_adapter_name,
            test_dataset_path=self.test_dataset_path,
            max_refinement_iterations=self.max_refinement_iterations,
            output_dir=self.output_dir,
            smoke_test=self.smoke_test,
        )


@dataclass
class EpochMetrics:
    """單一 epoch 的訓練指標。"""

    epoch: int
    n_datasets: int
    n_candidates_total: int
    mean_reward: float
    std_reward: float
    dim_means: Dict[str, float]
    best_reward: float
    worst_reward: float
    elapsed_sec: float
    finetune_triggered: bool
    finetune_result: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "n_datasets": self.n_datasets,
            "n_candidates_total": self.n_candidates_total,
            "mean_reward": self.mean_reward,
            "std_reward": self.std_reward,
            "dim_means": self.dim_means,
            "best_reward": self.best_reward,
            "worst_reward": self.worst_reward,
            "elapsed_sec": self.elapsed_sec,
            "finetune_triggered": self.finetune_triggered,
            "finetune_result": self.finetune_result,
        }


@dataclass
class TrainingMetrics:
    """γ 訓練結果摘要。"""

    total_epochs: int
    per_epoch_mean_reward: List[float]
    finetune_history: List[Dict[str, Any]]
    final_mean_reward: float
    improvement_vs_baseline: float  # epoch 0 vs last epoch delta
    epoch_details: List[EpochMetrics] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_epochs": self.total_epochs,
            "per_epoch_mean_reward": self.per_epoch_mean_reward,
            "finetune_history": self.finetune_history,
            "final_mean_reward": self.final_mean_reward,
            "improvement_vs_baseline": self.improvement_vs_baseline,
            "epoch_details": [e.to_dict() for e in self.epoch_details],
        }


# ---- Main trainer ----


class Phase2GammaTrainer:
    """
    γ track: 多 epoch best-of-N SFT 訓練器。

    依賴（Backend A 產出）:
      - Phase2Pipeline     (src/training/phase2_pipeline.py)
      - Phase2EpisodeCollector / GammaEpisode  (src/training/phase2_episode_collector.py)
    """

    def __init__(
        self,
        pipeline: Any,  # Phase2Pipeline
        collector: Any,  # Phase2EpisodeCollector (mode="gamma")
        finetuner: LoRAFineTuner,
        config: GammaConfig,
    ) -> None:
        self.pipeline = pipeline
        self.collector = collector
        self.finetuner = finetuner
        self.config = config
        self._wandb_run: Optional[Any] = None

    # ---- Wandb helpers ----

    def _init_wandb(self) -> None:
        try:
            import wandb  # type: ignore

            mode = "disabled" if self.config.smoke_test else "online"
            self._wandb_run = wandb.init(
                project=self.config.wandb_project,
                name=self.config.wandb_run_name,
                config={
                    "n_epochs": self.config.n_epochs,
                    "best_of_n": self.config.best_of_n,
                    "finetune_every_n_epochs": self.config.finetune_every_n_epochs,
                    "smoke_test": self.config.smoke_test,
                },
                mode=mode,
            )
            logger.info(f"Wandb initialized (mode={mode})")
        except Exception as e:
            logger.warning(f"Wandb init failed (non-fatal): {e}")

    def _log_wandb(self, metrics: EpochMetrics) -> None:
        if self._wandb_run is None:
            return
        try:
            import wandb  # type: ignore

            log_dict: Dict[str, Any] = {
                "epoch": metrics.epoch,
                "reward/mean": metrics.mean_reward,
                "reward/std": metrics.std_reward,
                "reward/best": metrics.best_reward,
                "reward/worst": metrics.worst_reward,
            }
            for dim, val in metrics.dim_means.items():
                log_dict[f"reward_dim/{dim}"] = val
            if metrics.finetune_result:
                log_dict["lora/training_loss"] = metrics.finetune_result.get(
                    "training_loss", float("nan")
                )
            wandb.log(log_dict, step=metrics.epoch)
        except Exception as e:
            logger.warning(f"Wandb log failed (non-fatal): {e}")

    # ---- Core training ----

    def train(self, datasets: List[Dict[str, Any]]) -> TrainingMetrics:
        """
        主訓練 loop。

        Args:
            datasets: phase2_test_datasets.jsonl 讀入的 list

        Returns:
            TrainingMetrics
        """
        self._init_wandb()

        n_epochs = 1 if self.config.smoke_test else self.config.n_epochs
        best_of_n = 2 if self.config.smoke_test else self.config.best_of_n

        # smoke test 下只跑前 5 筆
        active_datasets = datasets[:5] if self.config.smoke_test else datasets

        logger.info(
            f"=== Phase 2 Gamma Training start: "
            f"{n_epochs} epochs, N={best_of_n}, "
            f"{len(active_datasets)} datasets ==="
        )

        per_epoch_mean: List[float] = []
        epoch_details: List[EpochMetrics] = []
        checkpoint_dir = self.config.output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # --- resume: 讀取 last_epoch ---
        start_epoch = 0
        resume_checkpoint = getattr(self, "_resume_checkpoint", None)
        if resume_checkpoint and resume_checkpoint.exists():
            start_epoch = self._load_checkpoint(resume_checkpoint, per_epoch_mean)
            logger.info(f"Resumed from epoch {start_epoch}")

        for epoch in range(start_epoch, n_epochs):
            epoch_start = time.time()
            logger.info(f"--- Epoch {epoch}/{n_epochs - 1} ---")

            best_rewards: List[float] = []
            dim_accum: Dict[str, List[float]] = {}

            for ds in active_datasets:
                # best-of-N: 產生 N 個候選
                candidates = []
                for _ in range(best_of_n):
                    result = self.pipeline.run(ds, use_critic=True)
                    candidates.append(result)

                # 由 collector 統一選 best、填 ChatML messages 並收集
                episode = self.collector.build_gamma_episode(
                    dataset_id=ds.get("id", "unknown"),
                    epoch=epoch,
                    candidates=candidates,
                )
                self.collector.collect_gamma(episode)

                best_rewards.append(episode.best_reward)
                best = candidates[episode.best_idx]
                for dim, val in best.rewards.items():
                    if dim == "total":
                        continue
                    dim_accum.setdefault(dim, []).append(val)

            # 計算 epoch 指標
            import statistics

            mean_r = statistics.mean(best_rewards) if best_rewards else 0.0
            std_r = statistics.stdev(best_rewards) if len(best_rewards) > 1 else 0.0
            dim_means = {dim: statistics.mean(vals) for dim, vals in dim_accum.items()}
            per_epoch_mean.append(mean_r)

            elapsed = time.time() - epoch_start

            # finetune 觸發
            # smoke test 時覆寫 finetuner config，確保每 epoch 都觸發
            finetune_triggered = False
            finetune_result: Optional[Dict[str, Any]] = None
            if self.config.smoke_test:
                self.finetuner.config.finetune_every_n_epochs = 1
                self.finetuner.config.min_episodes_for_finetune = 1
            if self.finetuner.should_finetune(epoch, self.collector):
                logger.info(f"Epoch {epoch}: triggering LoRA finetune")
                finetune_result = self.finetuner.finetune(self.collector, epoch)
                finetune_triggered = True
                logger.info(f"Finetune result: {finetune_result}")

            metrics = EpochMetrics(
                epoch=epoch,
                n_datasets=len(active_datasets),
                n_candidates_total=len(active_datasets) * best_of_n,
                mean_reward=mean_r,
                std_reward=std_r,
                dim_means=dim_means,
                best_reward=max(best_rewards) if best_rewards else 0.0,
                worst_reward=min(best_rewards) if best_rewards else 0.0,
                elapsed_sec=elapsed,
                finetune_triggered=finetune_triggered,
                finetune_result=finetune_result,
            )
            epoch_details.append(metrics)
            self._log_wandb(metrics)

            # checkpoint 儲存
            self._save_checkpoint(checkpoint_dir, epoch, per_epoch_mean, metrics)

            logger.info(
                f"Epoch {epoch}: mean_reward={mean_r:.4f} "
                f"std={std_r:.4f} elapsed={elapsed:.1f}s"
            )

        # --- 計算總結 ---
        baseline = per_epoch_mean[0] if per_epoch_mean else 0.0
        final = per_epoch_mean[-1] if per_epoch_mean else 0.0
        improvement = final - baseline

        summary = TrainingMetrics(
            total_epochs=n_epochs - start_epoch,
            per_epoch_mean_reward=per_epoch_mean,
            finetune_history=self.finetuner.get_history(),
            final_mean_reward=final,
            improvement_vs_baseline=improvement,
            epoch_details=epoch_details,
        )

        # 輸出 results JSON
        results_path = self.config.output_dir / "gamma_results.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(summary.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved to {results_path}")

        if self._wandb_run is not None:
            try:
                self._wandb_run.finish()
            except Exception:
                pass

        return summary

    # ---- Checkpoint ----

    def _save_checkpoint(
        self,
        checkpoint_dir: Path,
        epoch: int,
        per_epoch_mean: List[float],
        metrics: EpochMetrics,
    ) -> None:
        ckpt = {
            "last_epoch": epoch,
            "per_epoch_mean_reward": per_epoch_mean,
            "collector_stats": self.collector.get_stats(),
            "latest_metrics": metrics.to_dict(),
        }
        path = checkpoint_dir / f"checkpoint_epoch_{epoch}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(ckpt, f, indent=2, ensure_ascii=False)
        logger.debug(f"Checkpoint saved: {path}")

    def _load_checkpoint(
        self,
        checkpoint_path: Path,
        per_epoch_mean: List[float],
    ) -> int:
        """載入 checkpoint，回傳 start_epoch（last_epoch + 1）。"""
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
        last_epoch: int = ckpt.get("last_epoch", -1)
        per_epoch_mean.extend(ckpt.get("per_epoch_mean_reward", []))
        return last_epoch + 1

    def set_resume_checkpoint(self, path: Path) -> None:
        """設定 resume checkpoint 路徑（由 CLI 呼叫）。"""
        self._resume_checkpoint = path

    # ---- Factory ----

    @classmethod
    def from_config(cls, config: GammaConfig) -> "Phase2GammaTrainer":
        """工廠方法：根據 GammaConfig 建立完整 trainer。"""
        Phase2Pipeline = _import_pipeline()
        Phase2EpisodeCollector, _ = _import_collector()

        phase2_cfg = config.to_phase2config()

        if config.smoke_test:
            # smoke test 模式：使用 Backend A 提供的 Mock 類別（含真實 ChartConfig）
            from unittest.mock import MagicMock

            from .phase2_pipeline import (  # type: ignore
                MockBlueAgent,
                MockGeneratorAgent,
            )
            from .reward import RewardCalculator

            reward_calc = RewardCalculator()
            pipeline = Phase2Pipeline(
                generator=MockGeneratorAgent(),
                reward_calc=reward_calc,
                config=phase2_cfg,
                critic=MockBlueAgent(),
            )

            mock_finetuner = MagicMock(spec=LoRAFineTuner)
            mock_finetuner.finetune.return_value = {
                "success": True,
                "training_loss": 0.5,
                "run_id": "smoke_finetune",
            }
            mock_finetuner.should_finetune.return_value = True
            mock_finetuner.get_history.return_value = []
            mock_finetuner.config = MagicMock()
            mock_finetuner.config.finetune_every_n_epochs = 1
            mock_finetuner.config.min_episodes_for_finetune = 1

            finetuner = mock_finetuner
        else:
            # 正式模式：建立真實 Pipeline 和 LoRAFineTuner
            pipeline = Phase2Pipeline.from_config(phase2_cfg)
            lora_cfg = config.lora_config or LoRAConfig()
            finetuner = LoRAFineTuner(lora_cfg)

        collector = Phase2EpisodeCollector(
            mode="gamma",
            output_dir=config.output_dir,
            min_episodes=20,
        )

        return cls(
            pipeline=pipeline,
            collector=collector,
            finetuner=finetuner,
            config=config,
        )
