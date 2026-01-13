"""數據集統計分析

提供數據集分布分析、品質檢查和可視化功能。
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

from src.data.misleader_types import CURRICULUM_ORDER, MisleaderType

from .dataset_generator import (
    DatasetStatistics,
    MisleadingChartSample,
    MisleadingDataset,
)


class DatasetAnalyzer:
    """數據集分析器"""

    def __init__(self, dataset: MisleadingDataset):
        """初始化分析器

        Args:
            dataset: 要分析的數據集
        """
        self.dataset = dataset

    def analyze(self) -> DatasetStatistics:
        """執行完整分析

        Returns:
            數據集統計資訊
        """
        logger.info(f"Analyzing dataset with {len(self.dataset)} samples")

        # 收集統計資料
        chart_types: Dict[str, int] = defaultdict(int)
        misleader_types: Dict[str, int] = defaultdict(int)
        severities: List[float] = []
        curriculum_levels: Dict[int, int] = defaultdict(int)
        cooccurrence: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

        for sample in self.dataset.samples:
            # 圖表類型
            chart_type = sample.original_config.get("chart_type", "unknown")
            chart_types[chart_type] += 1

            # 誤導類型
            for mt in sample.misleader_types:
                misleader_types[mt] += 1

                # 課程級別
                try:
                    mt_enum = MisleaderType(mt)
                    if mt_enum in CURRICULUM_ORDER:
                        level = CURRICULUM_ORDER.index(mt_enum)
                        curriculum_levels[level] += 1
                except ValueError:
                    pass

            # 嚴重度
            severities.append(sample.severity)

            # 共現矩陣
            for i, mt1 in enumerate(sample.misleader_types):
                for mt2 in sample.misleader_types[i + 1 :]:
                    cooccurrence[mt1][mt2] += 1
                    cooccurrence[mt2][mt1] += 1

        # 嚴重度分布 (分成 10 個 bin)
        severity_bins = self._bin_severities(severities)

        # 計算平均嚴重度
        avg_severity = np.mean(severities) if severities else 0.0

        statistics = DatasetStatistics(
            total_samples=len(self.dataset),
            chart_type_distribution=dict(chart_types),
            misleader_type_distribution=dict(misleader_types),
            severity_distribution=severity_bins,
            avg_severity=float(avg_severity),
            misleader_cooccurrence={k: dict(v) for k, v in cooccurrence.items()},
            curriculum_level_distribution=dict(curriculum_levels),
        )

        # 更新數據集的統計資訊
        self.dataset.statistics = statistics

        logger.info(f"Analysis complete: {statistics.total_samples} samples analyzed")
        return statistics

    def _bin_severities(self, severities: List[float]) -> Dict[str, int]:
        """將嚴重度分箱"""
        bins = {
            "0.0-0.1": 0,
            "0.1-0.2": 0,
            "0.2-0.3": 0,
            "0.3-0.4": 0,
            "0.4-0.5": 0,
            "0.5-0.6": 0,
            "0.6-0.7": 0,
            "0.7-0.8": 0,
            "0.8-0.9": 0,
            "0.9-1.0": 0,
        }

        for s in severities:
            if s < 0.1:
                bins["0.0-0.1"] += 1
            elif s < 0.2:
                bins["0.1-0.2"] += 1
            elif s < 0.3:
                bins["0.2-0.3"] += 1
            elif s < 0.4:
                bins["0.3-0.4"] += 1
            elif s < 0.5:
                bins["0.4-0.5"] += 1
            elif s < 0.6:
                bins["0.5-0.6"] += 1
            elif s < 0.7:
                bins["0.6-0.7"] += 1
            elif s < 0.8:
                bins["0.7-0.8"] += 1
            elif s < 0.9:
                bins["0.8-0.9"] += 1
            else:
                bins["0.9-1.0"] += 1

        return bins

    def get_summary(self) -> str:
        """取得摘要報告

        Returns:
            文字摘要報告
        """
        if self.dataset.statistics is None:
            self.analyze()

        stats = self.dataset.statistics
        lines = [
            "=" * 50,
            "Dataset Summary",
            "=" * 50,
            f"Total Samples: {stats.total_samples}",
            f"Average Severity: {stats.avg_severity:.3f}",
            "",
            "Chart Type Distribution:",
        ]

        for ct, count in sorted(
            stats.chart_type_distribution.items(), key=lambda x: -x[1]
        ):
            pct = count / stats.total_samples * 100
            lines.append(f"  {ct}: {count} ({pct:.1f}%)")

        lines.append("")
        lines.append("Misleader Type Distribution:")
        for mt, count in sorted(
            stats.misleader_type_distribution.items(), key=lambda x: -x[1]
        ):
            pct = count / stats.total_samples * 100
            lines.append(f"  {mt}: {count} ({pct:.1f}%)")

        lines.append("")
        lines.append("Severity Distribution:")
        for bin_name, count in stats.severity_distribution.items():
            pct = count / stats.total_samples * 100 if stats.total_samples > 0 else 0
            bar = "#" * int(pct / 5)
            lines.append(f"  {bin_name}: {bar} ({count})")

        lines.append("=" * 50)
        return "\n".join(lines)

    def check_balance(
        self,
        max_imbalance_ratio: float = 5.0,
    ) -> Dict[str, Any]:
        """檢查數據集平衡性

        Args:
            max_imbalance_ratio: 最大允許的不平衡比率

        Returns:
            平衡性檢查結果
        """
        if self.dataset.statistics is None:
            self.analyze()

        stats = self.dataset.statistics
        issues = []

        # 檢查圖表類型平衡
        ct_counts = list(stats.chart_type_distribution.values())
        if ct_counts:
            ct_ratio = (
                max(ct_counts) / min(ct_counts) if min(ct_counts) > 0 else float("inf")
            )
            if ct_ratio > max_imbalance_ratio:
                issues.append(
                    f"Chart type imbalance: ratio={ct_ratio:.1f} (max allowed: {max_imbalance_ratio})"
                )

        # 檢查誤導類型平衡
        mt_counts = list(stats.misleader_type_distribution.values())
        if mt_counts:
            mt_ratio = (
                max(mt_counts) / min(mt_counts) if min(mt_counts) > 0 else float("inf")
            )
            if mt_ratio > max_imbalance_ratio:
                issues.append(
                    f"Misleader type imbalance: ratio={mt_ratio:.1f} (max allowed: {max_imbalance_ratio})"
                )

        return {
            "is_balanced": len(issues) == 0,
            "issues": issues,
            "chart_type_ratio": ct_ratio if ct_counts else None,
            "misleader_type_ratio": mt_ratio if mt_counts else None,
        }

    def get_samples_by_type(
        self,
        misleader_type: str,
    ) -> List[MisleadingChartSample]:
        """按誤導類型篩選樣本

        Args:
            misleader_type: 誤導類型

        Returns:
            符合條件的樣本列表
        """
        return [s for s in self.dataset.samples if misleader_type in s.misleader_types]

    def get_samples_by_severity(
        self,
        min_severity: float = 0.0,
        max_severity: float = 1.0,
    ) -> List[MisleadingChartSample]:
        """按嚴重度範圍篩選樣本

        Args:
            min_severity: 最小嚴重度
            max_severity: 最大嚴重度

        Returns:
            符合條件的樣本列表
        """
        return [
            s
            for s in self.dataset.samples
            if min_severity <= s.severity <= max_severity
        ]

    def get_samples_by_chart_type(
        self,
        chart_type: str,
    ) -> List[MisleadingChartSample]:
        """按圖表類型篩選樣本

        Args:
            chart_type: 圖表類型

        Returns:
            符合條件的樣本列表
        """
        return [
            s
            for s in self.dataset.samples
            if s.original_config.get("chart_type") == chart_type
        ]


class DatasetSplitter:
    """數據集分割器"""

    def __init__(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: Optional[int] = 42,
        stratify_by: Optional[str] = None,  # "chart_type", "misleader_type", "severity"
    ):
        """初始化分割器

        Args:
            train_ratio: 訓練集比例
            val_ratio: 驗證集比例
            test_ratio: 測試集比例
            seed: 隨機種子
            stratify_by: 分層依據
        """
        total = train_ratio + val_ratio + test_ratio
        if not np.isclose(total, 1.0, atol=0.01):
            raise ValueError(f"Ratios must sum to 1.0, got {total}")

        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        self.stratify_by = stratify_by
        self._rng = np.random.default_rng(seed)

    def split(self, dataset: MisleadingDataset) -> MisleadingDataset:
        """分割數據集

        Args:
            dataset: 要分割的數據集

        Returns:
            已分割的數據集 (原地修改)
        """
        n = len(dataset)
        indices = np.arange(n)

        if self.stratify_by:
            train_idx, val_idx, test_idx = self._stratified_split(dataset, indices)
        else:
            train_idx, val_idx, test_idx = self._random_split(indices)

        dataset.train_indices = train_idx.tolist()
        dataset.val_indices = val_idx.tolist()
        dataset.test_indices = test_idx.tolist()

        logger.info(
            f"Split dataset: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
        )

        return dataset

    def _random_split(
        self,
        indices: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """隨機分割"""
        self._rng.shuffle(indices)
        n = len(indices)

        train_end = int(n * self.train_ratio)
        val_end = train_end + int(n * self.val_ratio)

        train_idx = indices[:train_end]
        val_idx = indices[train_end:val_end]
        test_idx = indices[val_end:]

        return train_idx, val_idx, test_idx

    def _stratified_split(
        self,
        dataset: MisleadingDataset,
        indices: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """分層分割"""
        # 按分層依據分組
        groups: Dict[str, List[int]] = defaultdict(list)

        for idx in indices:
            sample = dataset.samples[idx]

            if self.stratify_by == "chart_type":
                key = sample.original_config.get("chart_type", "unknown")
            elif self.stratify_by == "misleader_type":
                key = sample.misleader_types[0] if sample.misleader_types else "unknown"
            elif self.stratify_by == "severity":
                # 將嚴重度分為 3 組
                if sample.severity < 0.33:
                    key = "low"
                elif sample.severity < 0.66:
                    key = "medium"
                else:
                    key = "high"
            else:
                key = "all"

            groups[key].append(idx)

        # 對每個組進行分割
        train_indices = []
        val_indices = []
        test_indices = []

        for group_indices in groups.values():
            group_arr = np.array(group_indices)
            self._rng.shuffle(group_arr)
            n = len(group_arr)

            train_end = int(n * self.train_ratio)
            val_end = train_end + int(n * self.val_ratio)

            train_indices.extend(group_arr[:train_end].tolist())
            val_indices.extend(group_arr[train_end:val_end].tolist())
            test_indices.extend(group_arr[val_end:].tolist())

        return (
            np.array(train_indices),
            np.array(val_indices),
            np.array(test_indices),
        )


# ===== Convenience Functions =====


def analyze_dataset(dataset: MisleadingDataset) -> DatasetStatistics:
    """便利函數：分析數據集"""
    analyzer = DatasetAnalyzer(dataset)
    return analyzer.analyze()


def split_dataset(
    dataset: MisleadingDataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: Optional[int] = 42,
    stratify_by: Optional[str] = None,
) -> MisleadingDataset:
    """便利函數：分割數據集"""
    splitter = DatasetSplitter(
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        stratify_by=stratify_by,
    )
    return splitter.split(dataset)
