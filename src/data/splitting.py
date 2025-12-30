"""數據分割工具

提供 train/validation/test 分割功能。
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class SplitStrategy(Enum):
    """分割策略"""

    RANDOM = "random"  # 隨機分割
    SEQUENTIAL = "sequential"  # 順序分割（適合時間序列）
    STRATIFIED = "stratified"  # 分層分割（保持類別比例）
    GROUP = "group"  # 按群組分割


@dataclass
class SplitConfig:
    """分割配置"""

    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    strategy: SplitStrategy = SplitStrategy.RANDOM
    stratify_column: Optional[str] = None  # 分層分割的欄位
    group_column: Optional[str] = None  # 群組分割的欄位
    shuffle: bool = True
    random_state: Optional[int] = None

    def __post_init__(self):
        """驗證配置"""
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not np.isclose(total, 1.0, atol=0.01):
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")


@dataclass
class SplitResult:
    """分割結果"""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray

    @property
    def sizes(self) -> Dict[str, int]:
        """各分割的大小"""
        return {
            "train": len(self.train),
            "val": len(self.val),
            "test": len(self.test),
        }

    @property
    def ratios(self) -> Dict[str, float]:
        """各分割的比例"""
        total = len(self.train) + len(self.val) + len(self.test)
        return {
            "train": len(self.train) / total,
            "val": len(self.val) / total,
            "test": len(self.test) / total,
        }


class DataSplitter:
    """數據分割器"""

    def __init__(self, config: Optional[SplitConfig] = None):
        """
        初始化分割器

        Args:
            config: 分割配置
        """
        self.config = config or SplitConfig()
        self._rng = np.random.default_rng(self.config.random_state)

    def split(self, df: pd.DataFrame) -> SplitResult:
        """
        分割數據

        Args:
            df: 輸入數據

        Returns:
            分割結果
        """
        n = len(df)
        indices = np.arange(n)

        if self.config.strategy == SplitStrategy.RANDOM:
            train_idx, val_idx, test_idx = self._random_split(indices)

        elif self.config.strategy == SplitStrategy.SEQUENTIAL:
            train_idx, val_idx, test_idx = self._sequential_split(indices)

        elif self.config.strategy == SplitStrategy.STRATIFIED:
            if self.config.stratify_column is None:
                raise ValueError("stratify_column required for stratified split")
            train_idx, val_idx, test_idx = self._stratified_split(df, indices)

        elif self.config.strategy == SplitStrategy.GROUP:
            if self.config.group_column is None:
                raise ValueError("group_column required for group split")
            train_idx, val_idx, test_idx = self._group_split(df, indices)

        else:
            raise ValueError(f"Unknown split strategy: {self.config.strategy}")

        return SplitResult(
            train=df.iloc[train_idx].reset_index(drop=True),
            val=df.iloc[val_idx].reset_index(drop=True),
            test=df.iloc[test_idx].reset_index(drop=True),
            train_indices=train_idx,
            val_indices=val_idx,
            test_indices=test_idx,
        )

    def _random_split(
        self,
        indices: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """隨機分割"""
        n = len(indices)

        if self.config.shuffle:
            indices = self._rng.permutation(indices)

        train_size = int(n * self.config.train_ratio)
        val_size = int(n * self.config.val_ratio)

        train_idx = indices[:train_size]
        val_idx = indices[train_size : train_size + val_size]
        test_idx = indices[train_size + val_size :]

        return train_idx, val_idx, test_idx

    def _sequential_split(
        self,
        indices: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """順序分割（適合時間序列）"""
        n = len(indices)

        train_size = int(n * self.config.train_ratio)
        val_size = int(n * self.config.val_ratio)

        train_idx = indices[:train_size]
        val_idx = indices[train_size : train_size + val_size]
        test_idx = indices[train_size + val_size :]

        return train_idx, val_idx, test_idx

    def _stratified_split(
        self,
        df: pd.DataFrame,
        indices: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """分層分割"""
        col = self.config.stratify_column
        groups = df[col].values

        train_idx_list = []
        val_idx_list = []
        test_idx_list = []

        # 對每個類別分別分割
        unique_groups = np.unique(groups)

        for group in unique_groups:
            group_indices = indices[groups == group]

            if self.config.shuffle:
                group_indices = self._rng.permutation(group_indices)

            n = len(group_indices)
            train_size = max(1, int(n * self.config.train_ratio))
            val_size = max(1, int(n * self.config.val_ratio))

            train_idx_list.extend(group_indices[:train_size])
            val_idx_list.extend(group_indices[train_size : train_size + val_size])
            test_idx_list.extend(group_indices[train_size + val_size :])

        # 最後打亂
        if self.config.shuffle:
            train_idx = self._rng.permutation(train_idx_list)
            val_idx = self._rng.permutation(val_idx_list)
            test_idx = self._rng.permutation(test_idx_list)
        else:
            train_idx = np.array(train_idx_list)
            val_idx = np.array(val_idx_list)
            test_idx = np.array(test_idx_list)

        return train_idx, val_idx, test_idx

    def _group_split(
        self,
        df: pd.DataFrame,
        indices: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """群組分割（確保同一群組的數據在同一分割中）"""
        col = self.config.group_column
        groups = df[col].values
        unique_groups = np.unique(groups)

        n_groups = len(unique_groups)

        if self.config.shuffle:
            unique_groups = self._rng.permutation(unique_groups)

        train_groups_size = int(n_groups * self.config.train_ratio)
        val_groups_size = int(n_groups * self.config.val_ratio)

        train_groups = set(unique_groups[:train_groups_size])
        val_groups = set(
            unique_groups[train_groups_size : train_groups_size + val_groups_size]
        )
        test_groups = set(unique_groups[train_groups_size + val_groups_size :])

        train_idx = indices[np.isin(groups, list(train_groups))]
        val_idx = indices[np.isin(groups, list(val_groups))]
        test_idx = indices[np.isin(groups, list(test_groups))]

        return train_idx, val_idx, test_idx


class TimeSeriesSplitter:
    """時間序列專用分割器

    支援滑動窗口、擴展窗口等分割方式。
    """

    def __init__(
        self,
        n_splits: int = 5,
        test_size: Optional[int] = None,
        gap: int = 0,
    ):
        """
        初始化時間序列分割器

        Args:
            n_splits: 分割數量
            test_size: 測試集大小
            gap: 訓練集和測試集之間的間隔
        """
        self.n_splits = n_splits
        self.test_size = test_size
        self.gap = gap

    def split(
        self,
        df: pd.DataFrame,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        生成時間序列交叉驗證分割

        Args:
            df: 輸入數據

        Yields:
            (train_indices, test_indices) 元組
        """
        n = len(df)
        test_size = self.test_size or n // (self.n_splits + 1)

        splits = []

        for i in range(self.n_splits):
            test_end = n - i * test_size
            test_start = test_end - test_size
            train_end = test_start - self.gap

            if train_end <= 0:
                break

            train_idx = np.arange(0, train_end)
            test_idx = np.arange(test_start, test_end)

            splits.append((train_idx, test_idx))

        return splits[::-1]  # 反轉順序，從早到晚

    def expanding_window_split(
        self,
        df: pd.DataFrame,
        initial_train_size: int,
        step_size: int,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        擴展窗口分割

        Args:
            df: 輸入數據
            initial_train_size: 初始訓練集大小
            step_size: 每次擴展的步長

        Returns:
            分割列表
        """
        n = len(df)
        test_size = self.test_size or step_size

        splits = []
        train_end = initial_train_size

        while train_end + self.gap + test_size <= n:
            test_start = train_end + self.gap
            test_end = test_start + test_size

            train_idx = np.arange(0, train_end)
            test_idx = np.arange(test_start, test_end)

            splits.append((train_idx, test_idx))
            train_end += step_size

        return splits

    def sliding_window_split(
        self,
        df: pd.DataFrame,
        window_size: int,
        step_size: int,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        滑動窗口分割

        Args:
            df: 輸入數據
            window_size: 窗口大小
            step_size: 滑動步長

        Returns:
            分割列表
        """
        n = len(df)
        test_size = self.test_size or step_size

        splits = []
        train_start = 0

        while train_start + window_size + self.gap + test_size <= n:
            train_end = train_start + window_size
            test_start = train_end + self.gap
            test_end = test_start + test_size

            train_idx = np.arange(train_start, train_end)
            test_idx = np.arange(test_start, test_end)

            splits.append((train_idx, test_idx))
            train_start += step_size

        return splits


# 便利函數
def train_test_split(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
    shuffle: bool = True,
    random_state: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """便利函數：簡單的訓練/測試分割"""
    config = SplitConfig(
        train_ratio=1 - test_ratio,
        val_ratio=0,
        test_ratio=test_ratio,
        shuffle=shuffle,
        random_state=random_state,
    )
    splitter = DataSplitter(config)
    result = splitter.split(df)
    return result.train, result.test


def train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    shuffle: bool = True,
    random_state: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """便利函數：訓練/驗證/測試分割"""
    config = SplitConfig(
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        shuffle=shuffle,
        random_state=random_state,
    )
    splitter = DataSplitter(config)
    result = splitter.split(df)
    return result.train, result.val, result.test


def stratified_split(
    df: pd.DataFrame,
    stratify_column: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """便利函數：分層分割"""
    config = SplitConfig(
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        strategy=SplitStrategy.STRATIFIED,
        stratify_column=stratify_column,
        random_state=random_state,
    )
    splitter = DataSplitter(config)
    result = splitter.split(df)
    return result.train, result.val, result.test


def time_series_split(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """便利函數：時間序列分割（順序分割）"""
    config = SplitConfig(
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        strategy=SplitStrategy.SEQUENTIAL,
        shuffle=False,
    )
    splitter = DataSplitter(config)
    result = splitter.split(df)
    return result.train, result.val, result.test
