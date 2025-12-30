"""資料預處理工具

提供數據清洗、轉換、特徵工程等功能。
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger


class ScalingMethod(Enum):
    """縮放方法"""

    NONE = "none"
    MINMAX = "minmax"  # 縮放到 [0, 1]
    STANDARD = "standard"  # 標準化 (mean=0, std=1)
    ROBUST = "robust"  # 使用中位數和 IQR
    LOG = "log"  # 對數轉換


class ImputationMethod(Enum):
    """缺失值填補方法"""

    DROP = "drop"  # 刪除有缺失值的行
    MEAN = "mean"  # 使用平均值
    MEDIAN = "median"  # 使用中位數
    MODE = "mode"  # 使用眾數
    FORWARD_FILL = "ffill"  # 向前填補
    BACKWARD_FILL = "bfill"  # 向後填補
    INTERPOLATE = "interpolate"  # 線性插值
    CONSTANT = "constant"  # 使用固定值


class OutlierMethod(Enum):
    """異常值處理方法"""

    NONE = "none"
    IQR = "iqr"  # 使用 IQR 方法
    ZSCORE = "zscore"  # 使用 Z-score 方法
    PERCENTILE = "percentile"  # 使用百分位數
    WINSORIZE = "winsorize"  # 縮尾處理


@dataclass
class PreprocessingConfig:
    """預處理配置"""

    # 缺失值處理
    imputation_method: ImputationMethod = ImputationMethod.MEAN
    imputation_constant: Any = 0

    # 異常值處理
    outlier_method: OutlierMethod = OutlierMethod.NONE
    outlier_threshold: float = 1.5  # IQR 倍數或 Z-score 閾值
    outlier_percentile: Tuple[float, float] = (0.01, 0.99)

    # 縮放
    scaling_method: ScalingMethod = ScalingMethod.NONE
    scaling_range: Tuple[float, float] = (0, 1)

    # 編碼
    encode_categorical: bool = False
    encoding_method: str = "label"  # label, onehot

    # 其他
    remove_duplicates: bool = False
    sort_by: Optional[str] = None
    sort_ascending: bool = True


class DataPreprocessor:
    """數據預處理器"""

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        """
        初始化預處理器

        Args:
            config: 預處理配置
        """
        self.config = config or PreprocessingConfig()
        self._scalers: Dict[str, Dict[str, float]] = {}
        self._encoders: Dict[str, Dict[str, int]] = {}

    def fit_transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        擬合並轉換數據

        Args:
            df: 輸入數據
            columns: 要處理的欄位，None 表示所有欄位

        Returns:
            處理後的數據
        """
        df = df.copy()

        # 移除重複行
        if self.config.remove_duplicates:
            df = self._remove_duplicates(df)

        # 處理缺失值
        df = self._handle_missing(df, columns)

        # 處理異常值
        df = self._handle_outliers(df, columns)

        # 縮放
        df = self._scale_data(df, columns, fit=True)

        # 編碼類別欄位
        if self.config.encode_categorical:
            df = self._encode_categorical(df, fit=True)

        # 排序
        if self.config.sort_by:
            df = df.sort_values(
                self.config.sort_by, ascending=self.config.sort_ascending
            )

        return df.reset_index(drop=True)

    def transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        使用已擬合的參數轉換數據

        Args:
            df: 輸入數據
            columns: 要處理的欄位

        Returns:
            處理後的數據
        """
        df = df.copy()

        # 處理缺失值
        df = self._handle_missing(df, columns)

        # 處理異常值
        df = self._handle_outliers(df, columns)

        # 縮放（使用已儲存的參數）
        df = self._scale_data(df, columns, fit=False)

        # 編碼類別欄位（使用已儲存的編碼）
        if self.config.encode_categorical:
            df = self._encode_categorical(df, fit=False)

        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """移除重複行"""
        n_before = len(df)
        df = df.drop_duplicates()
        n_removed = n_before - len(df)
        if n_removed > 0:
            logger.info(f"Removed {n_removed} duplicate rows")
        return df

    def _handle_missing(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """處理缺失值"""
        method = self.config.imputation_method

        if method == ImputationMethod.DROP:
            return df.dropna(subset=columns)

        cols = columns or df.columns.tolist()
        numeric_cols = df[cols].select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [c for c in cols if c not in numeric_cols]

        # 處理數值欄位
        for col in numeric_cols:
            if df[col].isnull().any():
                if method == ImputationMethod.MEAN:
                    df[col] = df[col].fillna(df[col].mean())
                elif method == ImputationMethod.MEDIAN:
                    df[col] = df[col].fillna(df[col].median())
                elif method == ImputationMethod.MODE:
                    df[col] = df[col].fillna(df[col].mode().iloc[0])
                elif method == ImputationMethod.FORWARD_FILL:
                    df[col] = df[col].ffill()
                elif method == ImputationMethod.BACKWARD_FILL:
                    df[col] = df[col].bfill()
                elif method == ImputationMethod.INTERPOLATE:
                    df[col] = df[col].interpolate()
                elif method == ImputationMethod.CONSTANT:
                    df[col] = df[col].fillna(self.config.imputation_constant)

        # 處理非數值欄位（使用眾數或常數）
        for col in non_numeric_cols:
            if df[col].isnull().any():
                if method in [
                    ImputationMethod.MODE,
                    ImputationMethod.MEAN,
                    ImputationMethod.MEDIAN,
                ]:
                    mode_val = df[col].mode()
                    if len(mode_val) > 0:
                        df[col] = df[col].fillna(mode_val.iloc[0])
                elif method == ImputationMethod.CONSTANT:
                    df[col] = df[col].fillna(str(self.config.imputation_constant))
                elif method == ImputationMethod.FORWARD_FILL:
                    df[col] = df[col].ffill()
                elif method == ImputationMethod.BACKWARD_FILL:
                    df[col] = df[col].bfill()

        return df

    def _handle_outliers(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """處理異常值"""
        method = self.config.outlier_method

        if method == OutlierMethod.NONE:
            return df

        cols = columns or df.columns.tolist()
        numeric_cols = df[cols].select_dtypes(include=[np.number]).columns.tolist()

        for col in numeric_cols:
            if method == OutlierMethod.IQR:
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - self.config.outlier_threshold * iqr
                upper = q3 + self.config.outlier_threshold * iqr
                df[col] = df[col].clip(lower, upper)

            elif method == OutlierMethod.ZSCORE:
                mean = df[col].mean()
                std = df[col].std()
                threshold = self.config.outlier_threshold
                lower = mean - threshold * std
                upper = mean + threshold * std
                df[col] = df[col].clip(lower, upper)

            elif method == OutlierMethod.PERCENTILE:
                lower = df[col].quantile(self.config.outlier_percentile[0])
                upper = df[col].quantile(self.config.outlier_percentile[1])
                df[col] = df[col].clip(lower, upper)

            elif method == OutlierMethod.WINSORIZE:
                lower = df[col].quantile(self.config.outlier_percentile[0])
                upper = df[col].quantile(self.config.outlier_percentile[1])
                df.loc[df[col] < lower, col] = lower
                df.loc[df[col] > upper, col] = upper

        return df

    def _scale_data(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        fit: bool = True,
    ) -> pd.DataFrame:
        """縮放數據"""
        method = self.config.scaling_method

        if method == ScalingMethod.NONE:
            return df

        cols = columns or df.columns.tolist()
        numeric_cols = df[cols].select_dtypes(include=[np.number]).columns.tolist()

        for col in numeric_cols:
            if fit:
                # 計算並儲存縮放參數
                if method == ScalingMethod.MINMAX:
                    self._scalers[col] = {
                        "min": df[col].min(),
                        "max": df[col].max(),
                    }
                elif method == ScalingMethod.STANDARD:
                    self._scalers[col] = {
                        "mean": df[col].mean(),
                        "std": df[col].std(),
                    }
                elif method == ScalingMethod.ROBUST:
                    self._scalers[col] = {
                        "median": df[col].median(),
                        "iqr": df[col].quantile(0.75) - df[col].quantile(0.25),
                    }

            # 應用縮放
            if col in self._scalers:
                params = self._scalers[col]

                if method == ScalingMethod.MINMAX:
                    range_val = params["max"] - params["min"]
                    if range_val > 0:
                        scaled = (df[col] - params["min"]) / range_val
                        # 縮放到指定範圍
                        scale_range = self.config.scaling_range
                        df[col] = (
                            scaled * (scale_range[1] - scale_range[0]) + scale_range[0]
                        )

                elif method == ScalingMethod.STANDARD:
                    if params["std"] > 0:
                        df[col] = (df[col] - params["mean"]) / params["std"]

                elif method == ScalingMethod.ROBUST:
                    if params["iqr"] > 0:
                        df[col] = (df[col] - params["median"]) / params["iqr"]

                elif method == ScalingMethod.LOG:
                    # 對數轉換（處理非正數）
                    min_val = df[col].min()
                    if min_val <= 0:
                        df[col] = np.log1p(df[col] - min_val + 1)
                    else:
                        df[col] = np.log(df[col])

        return df

    def _encode_categorical(
        self,
        df: pd.DataFrame,
        fit: bool = True,
    ) -> pd.DataFrame:
        """編碼類別欄位"""
        categorical_cols = df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        if self.config.encoding_method == "label":
            for col in categorical_cols:
                if fit:
                    unique_vals = df[col].unique()
                    self._encoders[col] = {val: i for i, val in enumerate(unique_vals)}

                if col in self._encoders:
                    df[col] = df[col].map(self._encoders[col])
                    # 處理未知類別
                    df[col] = df[col].fillna(-1).astype(int)

        elif self.config.encoding_method == "onehot":
            df = pd.get_dummies(df, columns=categorical_cols, prefix=categorical_cols)

        return df

    def inverse_transform(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """反轉縮放"""
        df = df.copy()
        method = self.config.scaling_method

        if method == ScalingMethod.NONE:
            return df

        cols = columns or list(self._scalers.keys())

        for col in cols:
            if col not in self._scalers or col not in df.columns:
                continue

            params = self._scalers[col]

            if method == ScalingMethod.MINMAX:
                scale_range = self.config.scaling_range
                scaled = (df[col] - scale_range[0]) / (scale_range[1] - scale_range[0])
                df[col] = scaled * (params["max"] - params["min"]) + params["min"]

            elif method == ScalingMethod.STANDARD:
                df[col] = df[col] * params["std"] + params["mean"]

            elif method == ScalingMethod.ROBUST:
                df[col] = df[col] * params["iqr"] + params["median"]

        return df


# 便利函數
def clean_data(
    df: pd.DataFrame,
    drop_missing: bool = False,
    remove_duplicates: bool = True,
    handle_outliers: bool = False,
) -> pd.DataFrame:
    """便利函數：清洗數據"""
    config = PreprocessingConfig(
        imputation_method=(
            ImputationMethod.DROP if drop_missing else ImputationMethod.MEAN
        ),
        remove_duplicates=remove_duplicates,
        outlier_method=OutlierMethod.IQR if handle_outliers else OutlierMethod.NONE,
    )
    preprocessor = DataPreprocessor(config)
    return preprocessor.fit_transform(df)


def normalize_data(
    df: pd.DataFrame,
    method: str = "minmax",
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """便利函數：正規化數據"""
    scaling_methods = {
        "minmax": ScalingMethod.MINMAX,
        "standard": ScalingMethod.STANDARD,
        "robust": ScalingMethod.ROBUST,
        "log": ScalingMethod.LOG,
    }

    config = PreprocessingConfig(
        scaling_method=scaling_methods.get(method, ScalingMethod.MINMAX),
    )
    preprocessor = DataPreprocessor(config)
    return preprocessor.fit_transform(df, columns)


def fill_missing(
    df: pd.DataFrame,
    method: str = "mean",
    constant: Any = 0,
) -> pd.DataFrame:
    """便利函數：填補缺失值"""
    imputation_methods = {
        "mean": ImputationMethod.MEAN,
        "median": ImputationMethod.MEDIAN,
        "mode": ImputationMethod.MODE,
        "ffill": ImputationMethod.FORWARD_FILL,
        "bfill": ImputationMethod.BACKWARD_FILL,
        "interpolate": ImputationMethod.INTERPOLATE,
        "constant": ImputationMethod.CONSTANT,
    }

    config = PreprocessingConfig(
        imputation_method=imputation_methods.get(method, ImputationMethod.MEAN),
        imputation_constant=constant,
    )
    preprocessor = DataPreprocessor(config)
    return preprocessor.fit_transform(df)


def detect_outliers(
    df: pd.DataFrame,
    method: str = "iqr",
    threshold: float = 1.5,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """檢測異常值

    Returns:
        布林 DataFrame，True 表示異常值
    """
    cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
    result = pd.DataFrame(index=df.index)

    for col in cols:
        if method == "iqr":
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr
            result[col] = (df[col] < lower) | (df[col] > upper)

        elif method == "zscore":
            mean = df[col].mean()
            std = df[col].std()
            z_scores = np.abs((df[col] - mean) / std)
            result[col] = z_scores > threshold

    return result


def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """取得數據摘要"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    summary = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_counts": df.isnull().sum().to_dict(),
        "missing_percentage": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        "duplicates": df.duplicated().sum(),
        "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
    }

    if numeric_cols:
        summary["numeric_stats"] = df[numeric_cols].describe().to_dict()

    if categorical_cols:
        summary["categorical_info"] = {
            col: {
                "unique_count": df[col].nunique(),
                "top_values": df[col].value_counts().head(5).to_dict(),
            }
            for col in categorical_cols
        }

    return summary
