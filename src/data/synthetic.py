"""合成數據生成器

產生各種類型的合成數據，用於訓練和測試。
支援進階特性：異常值、缺失值、噪音、趨勢等。
"""

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .loaders import DatasetMetadata, DatasetSource, DatasetType, LoadedDataset


class TrendType(Enum):
    """趨勢類型"""

    NONE = "none"
    LINEAR_UP = "linear_up"
    LINEAR_DOWN = "linear_down"
    EXPONENTIAL = "exponential"
    LOGARITHMIC = "logarithmic"
    SINUSOIDAL = "sinusoidal"
    RANDOM_WALK = "random_walk"


class SeasonalityType(Enum):
    """季節性類型"""

    NONE = "none"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    YEARLY = "yearly"


@dataclass
class NoiseConfig:
    """噪音配置"""

    enabled: bool = True
    noise_type: str = "gaussian"  # gaussian, uniform, laplace
    noise_level: float = 0.1  # 噪音強度 (相對於數據範圍)
    seed: Optional[int] = None


@dataclass
class OutlierConfig:
    """異常值配置"""

    enabled: bool = False
    outlier_ratio: float = 0.05  # 異常值比例
    outlier_magnitude: float = 3.0  # 異常值倍數 (相對於標準差)
    outlier_type: str = "random"  # random, clustered, sequential


@dataclass
class MissingConfig:
    """缺失值配置"""

    enabled: bool = False
    missing_ratio: float = 0.05  # 缺失值比例
    missing_pattern: str = "random"  # random, sequential, column_based


@dataclass
class SyntheticConfig:
    """合成數據配置"""

    num_rows: int = 100
    seed: Optional[int] = None
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    outliers: OutlierConfig = field(default_factory=OutlierConfig)
    missing: MissingConfig = field(default_factory=MissingConfig)


class SyntheticDataGenerator:
    """合成數據生成器

    支援多種數據類型和進階特性。
    """

    def __init__(self, config: Optional[SyntheticConfig] = None):
        """
        初始化生成器

        Args:
            config: 合成配置
        """
        self.config = config or SyntheticConfig()
        self._rng = np.random.default_rng(self.config.seed)

    def generate(
        self,
        dataset_type: Union[DatasetType, str],
        **kwargs,
    ) -> LoadedDataset:
        """
        生成合成數據

        Args:
            dataset_type: 數據類型
            **kwargs: 額外參數

        Returns:
            生成的數據集
        """
        if isinstance(dataset_type, str):
            dataset_type = DatasetType(dataset_type)

        # 根據類型生成數據
        generators = {
            DatasetType.TIME_SERIES: self._generate_time_series,
            DatasetType.CATEGORICAL: self._generate_categorical,
            DatasetType.CORRELATION: self._generate_correlation,
            DatasetType.PROPORTION: self._generate_proportion,
            DatasetType.DISTRIBUTION: self._generate_distribution,
            DatasetType.MULTI_VARIATE: self._generate_multivariate,
        }

        generator = generators.get(dataset_type)
        if not generator:
            raise ValueError(f"Unsupported dataset type: {dataset_type}")

        df = generator(**kwargs)

        # 應用進階特性（比例數據不應用噪音和異常值，以維持總和為 100%）
        if dataset_type != DatasetType.PROPORTION:
            df = self._apply_noise(df)
            df = self._apply_outliers(df)
        df = self._apply_missing(df)

        # 建立元數據
        metadata = self._create_metadata(df, dataset_type, kwargs)

        return LoadedDataset(data=df, metadata=metadata)

    def _generate_time_series(
        self,
        num_series: int = 1,
        trend: Union[TrendType, str] = TrendType.LINEAR_UP,
        seasonality: Union[SeasonalityType, str] = SeasonalityType.NONE,
        start_date: Optional[str] = None,
        freq: str = "D",
        value_range: Tuple[float, float] = (0, 100),
        **kwargs,
    ) -> pd.DataFrame:
        """生成時間序列數據"""
        if isinstance(trend, str):
            trend = TrendType(trend)
        if isinstance(seasonality, str):
            seasonality = SeasonalityType(seasonality)

        n = self.config.num_rows
        start = pd.Timestamp(start_date) if start_date else pd.Timestamp("2020-01-01")
        dates = pd.date_range(start=start, periods=n, freq=freq)

        data = {"date": dates}

        for i in range(num_series):
            series_name = f"value_{i}" if num_series > 1 else "value"

            # 基礎趨勢
            base = self._generate_trend(n, trend, value_range)

            # 添加季節性
            seasonal = self._generate_seasonality(n, seasonality)
            values = base + seasonal * (value_range[1] - value_range[0]) * 0.2

            data[series_name] = values

        return pd.DataFrame(data)

    def _generate_trend(
        self,
        n: int,
        trend: TrendType,
        value_range: Tuple[float, float],
    ) -> np.ndarray:
        """生成趨勢"""
        t = np.linspace(0, 1, n)
        vmin, vmax = value_range

        if trend == TrendType.NONE:
            return np.full(n, (vmin + vmax) / 2)
        elif trend == TrendType.LINEAR_UP:
            return vmin + (vmax - vmin) * t
        elif trend == TrendType.LINEAR_DOWN:
            return vmax - (vmax - vmin) * t
        elif trend == TrendType.EXPONENTIAL:
            return vmin + (vmax - vmin) * (np.exp(t) - 1) / (np.e - 1)
        elif trend == TrendType.LOGARITHMIC:
            return vmin + (vmax - vmin) * np.log1p(t * (np.e - 1)) / np.log(np.e)
        elif trend == TrendType.SINUSOIDAL:
            return (vmin + vmax) / 2 + (vmax - vmin) / 2 * np.sin(2 * np.pi * t)
        elif trend == TrendType.RANDOM_WALK:
            steps = self._rng.normal(0, 1, n)
            walk = np.cumsum(steps)
            # 正規化到指定範圍
            walk = (walk - walk.min()) / (walk.max() - walk.min() + 1e-8)
            return vmin + (vmax - vmin) * walk

        return np.full(n, (vmin + vmax) / 2)

    def _generate_seasonality(
        self,
        n: int,
        seasonality: SeasonalityType,
    ) -> np.ndarray:
        """生成季節性成分"""
        if seasonality == SeasonalityType.NONE:
            return np.zeros(n)

        # 週期長度
        periods = {
            SeasonalityType.DAILY: 24,
            SeasonalityType.WEEKLY: 7,
            SeasonalityType.MONTHLY: 30,
            SeasonalityType.YEARLY: 365,
        }

        period = periods.get(seasonality, 1)
        t = np.arange(n)

        return np.sin(2 * np.pi * t / period)

    def _generate_categorical(
        self,
        num_categories: int = 5,
        value_range: Tuple[float, float] = (10, 100),
        category_names: Optional[List[str]] = None,
        include_subcategory: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """生成類別比較數據"""
        n = self.config.num_rows

        # 類別名稱
        if category_names is None:
            category_names = [f"Category_{chr(65 + i)}" for i in range(num_categories)]
        else:
            num_categories = len(category_names)

        # 生成數據
        categories = self._rng.choice(category_names, size=n)
        values = self._rng.uniform(value_range[0], value_range[1], size=n)

        data = {
            "category": categories,
            "value": values,
        }

        # 可選：添加子類別
        if include_subcategory:
            subcategories = [f"Sub_{i+1}" for i in range(3)]
            data["subcategory"] = self._rng.choice(subcategories, size=n)

        return pd.DataFrame(data)

    def _generate_correlation(
        self,
        correlation: float = 0.7,
        x_range: Tuple[float, float] = (0, 100),
        num_variables: int = 2,
        **kwargs,
    ) -> pd.DataFrame:
        """生成相關性數據"""
        n = self.config.num_rows

        # 生成相關的變數
        mean = [50] * num_variables
        cov_value = correlation * 25 * 25  # 基於 std=25 的協方差

        # 構建協方差矩陣
        cov = np.full((num_variables, num_variables), cov_value)
        np.fill_diagonal(cov, 25 * 25)

        data_matrix = self._rng.multivariate_normal(mean, cov, size=n)

        # 縮放到指定範圍
        for i in range(num_variables):
            col = data_matrix[:, i]
            data_matrix[:, i] = (col - col.min()) / (col.max() - col.min() + 1e-8)
            data_matrix[:, i] = (
                x_range[0] + (x_range[1] - x_range[0]) * data_matrix[:, i]
            )

        # 建立 DataFrame
        columns = [f"var_{i}" if i > 0 else "x" for i in range(num_variables)]
        if num_variables == 2:
            columns = ["x", "y"]

        return pd.DataFrame(data_matrix, columns=columns)

    def _generate_proportion(
        self,
        num_categories: int = 5,
        category_names: Optional[List[str]] = None,
        distribution: str = "uniform",  # uniform, skewed, equal
        **kwargs,
    ) -> pd.DataFrame:
        """生成比例數據"""
        # 類別名稱
        if category_names is None:
            category_names = [f"Part_{chr(65 + i)}" for i in range(num_categories)]
        else:
            num_categories = len(category_names)

        # 生成比例
        if distribution == "uniform":
            proportions = self._rng.uniform(0.1, 1.0, size=num_categories)
        elif distribution == "skewed":
            proportions = self._rng.exponential(1.0, size=num_categories)
        else:  # equal
            proportions = np.ones(num_categories)

        # 正規化為百分比
        proportions = proportions / proportions.sum() * 100

        return pd.DataFrame(
            {
                "category": category_names,
                "value": proportions,
                "percentage": proportions,
            }
        )

    def _generate_distribution(
        self,
        distribution_type: str = "normal",
        params: Optional[Dict[str, float]] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """生成分佈數據"""
        n = self.config.num_rows
        params = params or {}

        if distribution_type == "normal":
            mean = params.get("mean", 50)
            std = params.get("std", 15)
            values = self._rng.normal(mean, std, size=n)

        elif distribution_type == "uniform":
            low = params.get("low", 0)
            high = params.get("high", 100)
            values = self._rng.uniform(low, high, size=n)

        elif distribution_type == "exponential":
            scale = params.get("scale", 20)
            values = self._rng.exponential(scale, size=n)

        elif distribution_type == "bimodal":
            mean1 = params.get("mean1", 30)
            mean2 = params.get("mean2", 70)
            std = params.get("std", 10)
            # 混合兩個正態分佈
            n1 = n // 2
            n2 = n - n1
            values = np.concatenate(
                [
                    self._rng.normal(mean1, std, size=n1),
                    self._rng.normal(mean2, std, size=n2),
                ]
            )
            self._rng.shuffle(values)

        else:
            values = self._rng.normal(50, 15, size=n)

        return pd.DataFrame({"value": values})

    def _generate_multivariate(
        self,
        num_variables: int = 5,
        correlation_matrix: Optional[np.ndarray] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """生成多變量數據"""
        n = self.config.num_rows

        # 默認相關矩陣（輕微相關）
        if correlation_matrix is None:
            correlation_matrix = np.eye(num_variables)
            # 添加一些隨機相關
            for i in range(num_variables):
                for j in range(i + 1, num_variables):
                    corr = self._rng.uniform(-0.5, 0.5)
                    correlation_matrix[i, j] = corr
                    correlation_matrix[j, i] = corr

        # 轉換為協方差矩陣
        std = 25
        cov = correlation_matrix * (std**2)

        # 確保正定
        eigenvalues = np.linalg.eigvalsh(cov)
        if np.any(eigenvalues < 0):
            cov = cov + (-eigenvalues.min() + 0.01) * np.eye(num_variables)

        mean = [50] * num_variables
        data_matrix = self._rng.multivariate_normal(mean, cov, size=n)

        columns = [f"var_{i+1}" for i in range(num_variables)]
        return pd.DataFrame(data_matrix, columns=columns)

    def _apply_noise(self, df: pd.DataFrame) -> pd.DataFrame:
        """應用噪音"""
        if not self.config.noise.enabled:
            return df

        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            data_range = df[col].max() - df[col].min()
            noise_std = data_range * self.config.noise.noise_level

            if self.config.noise.noise_type == "gaussian":
                noise = self._rng.normal(0, noise_std, size=len(df))
            elif self.config.noise.noise_type == "uniform":
                noise = self._rng.uniform(-noise_std, noise_std, size=len(df))
            elif self.config.noise.noise_type == "laplace":
                noise = self._rng.laplace(0, noise_std / np.sqrt(2), size=len(df))
            else:
                noise = np.zeros(len(df))

            df[col] = df[col] + noise

        return df

    def _apply_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """應用異常值"""
        if not self.config.outliers.enabled:
            return df

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        n = len(df)
        num_outliers = int(n * self.config.outliers.outlier_ratio)

        for col in numeric_cols:
            # 選擇異常值位置
            if self.config.outliers.outlier_type == "sequential":
                start = self._rng.integers(0, n - num_outliers)
                outlier_indices = list(range(start, start + num_outliers))
            elif self.config.outliers.outlier_type == "clustered":
                center = self._rng.integers(0, n)
                outlier_indices = [
                    (center + i) % n
                    for i in range(-num_outliers // 2, num_outliers // 2 + 1)
                ][:num_outliers]
            else:  # random
                outlier_indices = self._rng.choice(n, size=num_outliers, replace=False)

            # 生成異常值
            mean = df[col].mean()
            std = df[col].std()
            magnitude = self.config.outliers.outlier_magnitude

            for idx in outlier_indices:
                direction = self._rng.choice([-1, 1])
                df.loc[idx, col] = mean + direction * magnitude * std

        return df

    def _apply_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """應用缺失值"""
        if not self.config.missing.enabled:
            return df

        n = len(df)
        num_missing = int(n * self.config.missing.missing_ratio)

        # 可以設為缺失的欄位（排除時間欄位）
        cols_for_missing = [
            col
            for col in df.columns
            if df[col].dtype != "datetime64[ns]" and col != "date"
        ]

        if not cols_for_missing:
            return df

        if self.config.missing.missing_pattern == "sequential":
            # 連續缺失
            start = self._rng.integers(0, n - num_missing)
            missing_indices = list(range(start, start + num_missing))
            col = self._rng.choice(cols_for_missing)
            df.loc[missing_indices, col] = np.nan

        elif self.config.missing.missing_pattern == "column_based":
            # 某些欄位更容易缺失
            weights = self._rng.uniform(0, 1, size=len(cols_for_missing))
            weights = weights / weights.sum()

            for _ in range(num_missing):
                col = self._rng.choice(cols_for_missing, p=weights)
                idx = self._rng.integers(0, n)
                df.loc[idx, col] = np.nan

        else:  # random
            # 隨機缺失
            for _ in range(num_missing):
                col = self._rng.choice(cols_for_missing)
                idx = self._rng.integers(0, n)
                df.loc[idx, col] = np.nan

        return df

    def _create_metadata(
        self,
        df: pd.DataFrame,
        dataset_type: DatasetType,
        kwargs: Dict[str, Any],
    ) -> DatasetMetadata:
        """建立元數據"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        category_cols = df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()
        datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

        return DatasetMetadata(
            name=f"synthetic_{dataset_type.value}_{random.randint(1000, 9999)}",
            description=f"Synthetic {dataset_type.value} dataset",
            dataset_type=dataset_type,
            source=DatasetSource.SYNTHETIC,
            num_rows=len(df),
            num_columns=len(df.columns),
            columns=df.columns.tolist(),
            column_types={col: str(df[col].dtype) for col in df.columns},
            has_missing=self.config.missing.enabled,
            has_outliers=self.config.outliers.enabled,
            time_column=datetime_cols[0] if datetime_cols else None,
            category_columns=category_cols,
            numeric_columns=numeric_cols,
            tags=["synthetic", dataset_type.value],
        )


# 便利函數
def generate_time_series(
    num_rows: int = 100,
    trend: Union[TrendType, str] = TrendType.LINEAR_UP,
    seasonality: Union[SeasonalityType, str] = SeasonalityType.NONE,
    with_noise: bool = True,
    with_outliers: bool = False,
    **kwargs,
) -> LoadedDataset:
    """便利函數：生成時間序列數據"""
    config = SyntheticConfig(
        num_rows=num_rows,
        noise=NoiseConfig(enabled=with_noise),
        outliers=OutlierConfig(enabled=with_outliers),
    )
    generator = SyntheticDataGenerator(config)
    return generator.generate(
        DatasetType.TIME_SERIES,
        trend=trend,
        seasonality=seasonality,
        **kwargs,
    )


def generate_categorical(
    num_rows: int = 100,
    num_categories: int = 5,
    with_noise: bool = True,
    **kwargs,
) -> LoadedDataset:
    """便利函數：生成類別數據"""
    config = SyntheticConfig(
        num_rows=num_rows,
        noise=NoiseConfig(enabled=with_noise),
    )
    generator = SyntheticDataGenerator(config)
    return generator.generate(
        DatasetType.CATEGORICAL,
        num_categories=num_categories,
        **kwargs,
    )


def generate_correlation(
    num_rows: int = 100,
    correlation: float = 0.7,
    with_noise: bool = True,
    **kwargs,
) -> LoadedDataset:
    """便利函數：生成相關性數據"""
    config = SyntheticConfig(
        num_rows=num_rows,
        noise=NoiseConfig(enabled=with_noise),
    )
    generator = SyntheticDataGenerator(config)
    return generator.generate(
        DatasetType.CORRELATION,
        correlation=correlation,
        **kwargs,
    )


def generate_proportion(
    num_categories: int = 5,
    distribution: str = "uniform",
    **kwargs,
) -> LoadedDataset:
    """便利函數：生成比例數據"""
    config = SyntheticConfig(num_rows=num_categories)
    generator = SyntheticDataGenerator(config)
    return generator.generate(
        DatasetType.PROPORTION,
        num_categories=num_categories,
        distribution=distribution,
        **kwargs,
    )
