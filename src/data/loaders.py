"""數據集載入器

提供統一的數據集載入介面，支援多種數據來源。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from loguru import logger


class DatasetType(Enum):
    """數據集類型"""

    TIME_SERIES = "time_series"  # 時間序列數據
    CATEGORICAL = "categorical"  # 類別比較數據
    CORRELATION = "correlation"  # 相關性數據
    PROPORTION = "proportion"  # 比例數據
    DISTRIBUTION = "distribution"  # 分佈數據
    HIERARCHICAL = "hierarchical"  # 層級數據
    GEOSPATIAL = "geospatial"  # 地理空間數據
    NETWORK = "network"  # 網絡數據
    MULTI_VARIATE = "multi_variate"  # 多變量數據


class DatasetSource(Enum):
    """數據來源"""

    SYNTHETIC = "synthetic"  # 合成數據
    UCI = "uci"  # UCI Machine Learning Repository
    KAGGLE = "kaggle"  # Kaggle Datasets
    LOCAL = "local"  # 本地檔案
    BUILTIN = "builtin"  # 內建數據


@dataclass
class DatasetMetadata:
    """數據集元數據"""

    name: str
    description: str
    dataset_type: DatasetType
    source: DatasetSource
    num_rows: int = 0
    num_columns: int = 0
    columns: List[str] = field(default_factory=list)
    column_types: Dict[str, str] = field(default_factory=dict)
    has_missing: bool = False
    has_outliers: bool = False
    time_column: Optional[str] = None
    category_columns: List[str] = field(default_factory=list)
    numeric_columns: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    license: str = ""
    url: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "dataset_type": self.dataset_type.value,
            "source": self.source.value,
            "num_rows": self.num_rows,
            "num_columns": self.num_columns,
            "columns": self.columns,
            "column_types": self.column_types,
            "has_missing": self.has_missing,
            "has_outliers": self.has_outliers,
            "time_column": self.time_column,
            "category_columns": self.category_columns,
            "numeric_columns": self.numeric_columns,
            "tags": self.tags,
            "license": self.license,
            "url": self.url,
        }


@dataclass
class LoadedDataset:
    """載入後的數據集"""

    data: pd.DataFrame
    metadata: DatasetMetadata
    train_data: Optional[pd.DataFrame] = None
    val_data: Optional[pd.DataFrame] = None
    test_data: Optional[pd.DataFrame] = None

    @property
    def is_split(self) -> bool:
        """是否已分割"""
        return self.train_data is not None


class BaseLoader(ABC):
    """數據載入器基礎類別"""

    def __init__(self, cache_dir: Optional[Path] = None):
        """
        初始化載入器

        Args:
            cache_dir: 快取目錄
        """
        self.cache_dir = cache_dir or Path("data/cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def load(self, name: str, **kwargs) -> LoadedDataset:
        """載入數據集"""
        pass

    @abstractmethod
    def list_datasets(self) -> List[DatasetMetadata]:
        """列出可用的數據集"""
        pass

    def _infer_metadata(self, df: pd.DataFrame, name: str) -> DatasetMetadata:
        """從 DataFrame 推斷元數據"""
        # 分析欄位類型
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        category_cols = df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()
        datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

        # 檢查是否有缺失值
        has_missing = df.isnull().any().any()

        # 檢查異常值（使用 IQR 方法）
        has_outliers = False
        for col in numeric_cols:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            outliers = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).any()
            if outliers:
                has_outliers = True
                break

        # 推斷數據類型
        dataset_type = self._infer_dataset_type(
            df, numeric_cols, category_cols, datetime_cols
        )

        return DatasetMetadata(
            name=name,
            description=f"Dataset: {name}",
            dataset_type=dataset_type,
            source=DatasetSource.LOCAL,
            num_rows=len(df),
            num_columns=len(df.columns),
            columns=df.columns.tolist(),
            column_types={col: str(df[col].dtype) for col in df.columns},
            has_missing=has_missing,
            has_outliers=has_outliers,
            time_column=datetime_cols[0] if datetime_cols else None,
            category_columns=category_cols,
            numeric_columns=numeric_cols,
        )

    def _infer_dataset_type(
        self,
        df: pd.DataFrame,
        numeric_cols: List[str],
        category_cols: List[str],
        datetime_cols: List[str],
    ) -> DatasetType:
        """推斷數據集類型"""
        # 有時間欄位 -> 時間序列
        if datetime_cols:
            return DatasetType.TIME_SERIES

        # 主要是類別欄位 -> 類別比較
        if len(category_cols) > len(numeric_cols):
            return DatasetType.CATEGORICAL

        # 只有數值欄位且數量少 -> 相關性數據
        if len(numeric_cols) <= 3 and len(category_cols) == 0:
            return DatasetType.CORRELATION

        # 有一個類別欄位和一個數值欄位 -> 比例數據
        if len(category_cols) == 1 and len(numeric_cols) == 1:
            return DatasetType.PROPORTION

        # 多個數值欄位 -> 多變量
        if len(numeric_cols) > 3:
            return DatasetType.MULTI_VARIATE

        return DatasetType.CATEGORICAL


class LocalLoader(BaseLoader):
    """本地檔案載入器"""

    def __init__(self, data_dir: Optional[Path] = None, **kwargs):
        super().__init__(**kwargs)
        self.data_dir = data_dir or Path("data/raw")

    def load(self, name: str, **kwargs) -> LoadedDataset:
        """
        載入本地數據集

        Args:
            name: 檔案名稱（含或不含副檔名）
            **kwargs: 傳遞給 pandas 的參數

        Returns:
            載入的數據集
        """
        # 尋找檔案
        file_path = self._find_file(name)
        if not file_path:
            raise FileNotFoundError(f"Dataset '{name}' not found in {self.data_dir}")

        # 根據副檔名載入
        df = self._load_file(file_path, **kwargs)
        logger.info(
            f"Loaded dataset '{name}': {len(df)} rows, {len(df.columns)} columns"
        )

        # 建立元數據
        metadata = self._infer_metadata(df, name)
        metadata.source = DatasetSource.LOCAL

        return LoadedDataset(data=df, metadata=metadata)

    def _find_file(self, name: str) -> Optional[Path]:
        """尋找數據檔案"""
        # 支援的格式
        extensions = [".csv", ".parquet", ".json", ".xlsx", ".xls"]

        # 如果已有副檔名
        path = self.data_dir / name
        if path.exists():
            return path

        # 嘗試各種副檔名
        for ext in extensions:
            path = self.data_dir / f"{name}{ext}"
            if path.exists():
                return path

        return None

    def _load_file(self, path: Path, **kwargs) -> pd.DataFrame:
        """根據副檔名載入檔案"""
        suffix = path.suffix.lower()

        if suffix == ".csv":
            return pd.read_csv(path, **kwargs)
        elif suffix == ".parquet":
            return pd.read_parquet(path, **kwargs)
        elif suffix == ".json":
            return pd.read_json(path, **kwargs)
        elif suffix in [".xlsx", ".xls"]:
            return pd.read_excel(path, **kwargs)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

    def list_datasets(self) -> List[DatasetMetadata]:
        """列出本地可用的數據集"""
        datasets = []
        extensions = {".csv", ".parquet", ".json", ".xlsx", ".xls"}

        if not self.data_dir.exists():
            return datasets

        for file in self.data_dir.iterdir():
            if file.suffix.lower() in extensions:
                try:
                    loaded = self.load(file.stem)
                    datasets.append(loaded.metadata)
                except Exception as e:
                    logger.warning(f"Failed to load {file.name}: {e}")

        return datasets


class DataLoader:
    """統一數據載入器

    整合多種載入器，提供統一的介面。
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
    ):
        """
        初始化數據載入器

        Args:
            data_dir: 數據目錄
            cache_dir: 快取目錄
        """
        self.data_dir = Path(data_dir) if data_dir else Path("data")
        self.cache_dir = Path(cache_dir) if cache_dir else self.data_dir / "cache"

        # 初始化各種載入器
        self._loaders: Dict[DatasetSource, BaseLoader] = {
            DatasetSource.LOCAL: LocalLoader(
                data_dir=self.data_dir / "raw",
                cache_dir=self.cache_dir,
            ),
        }

    def load(
        self,
        name: str,
        source: Union[DatasetSource, str] = DatasetSource.LOCAL,
        **kwargs,
    ) -> LoadedDataset:
        """
        載入數據集

        Args:
            name: 數據集名稱
            source: 數據來源
            **kwargs: 額外參數

        Returns:
            載入的數據集
        """
        if isinstance(source, str):
            source = DatasetSource(source)

        if source not in self._loaders:
            raise ValueError(f"Unsupported source: {source}")

        return self._loaders[source].load(name, **kwargs)

    def load_multiple(
        self,
        names: List[str],
        source: Union[DatasetSource, str] = DatasetSource.LOCAL,
        **kwargs,
    ) -> List[LoadedDataset]:
        """載入多個數據集"""
        return [self.load(name, source, **kwargs) for name in names]

    def list_datasets(
        self,
        source: Optional[Union[DatasetSource, str]] = None,
        dataset_type: Optional[Union[DatasetType, str]] = None,
    ) -> List[DatasetMetadata]:
        """
        列出可用的數據集

        Args:
            source: 篩選數據來源
            dataset_type: 篩選數據類型

        Returns:
            數據集元數據列表
        """
        all_datasets = []

        # 收集所有來源的數據集
        for loader_source, loader in self._loaders.items():
            if source and loader_source != DatasetSource(source):
                continue
            try:
                datasets = loader.list_datasets()
                all_datasets.extend(datasets)
            except Exception as e:
                logger.warning(f"Failed to list datasets from {loader_source}: {e}")

        # 篩選類型
        if dataset_type:
            if isinstance(dataset_type, str):
                dataset_type = DatasetType(dataset_type)
            all_datasets = [d for d in all_datasets if d.dataset_type == dataset_type]

        return all_datasets

    def register_loader(self, source: DatasetSource, loader: BaseLoader) -> None:
        """註冊新的載入器"""
        self._loaders[source] = loader
        logger.info(f"Registered loader for source: {source}")


# 便利函數
def load_dataset(
    name: str,
    source: Union[DatasetSource, str] = DatasetSource.LOCAL,
    **kwargs,
) -> LoadedDataset:
    """便利函數：載入數據集"""
    loader = DataLoader()
    return loader.load(name, source, **kwargs)


def list_datasets(
    source: Optional[Union[DatasetSource, str]] = None,
    dataset_type: Optional[Union[DatasetType, str]] = None,
) -> List[DatasetMetadata]:
    """便利函數：列出數據集"""
    loader = DataLoader()
    return loader.list_datasets(source, dataset_type)
