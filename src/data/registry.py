"""數據集 Registry

管理所有可用的數據集，支援快速檢索和篩選。
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from loguru import logger

from .loaders import (
    DataLoader,
    DatasetMetadata,
    DatasetSource,
    DatasetType,
    LoadedDataset,
)
from .synthetic import SyntheticDataGenerator


class DatasetRegistry:
    """數據集 Registry

    集中管理所有數據集，提供統一的存取介面。
    """

    _instance: Optional["DatasetRegistry"] = None

    def __new__(cls, *args, **kwargs):
        """單例模式"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        registry_file: Optional[Path] = None,
    ):
        """
        初始化 Registry

        Args:
            data_dir: 數據目錄
            registry_file: Registry 檔案路徑
        """
        if self._initialized:
            return

        self.data_dir = Path(data_dir) if data_dir else Path("data")
        self.registry_file = registry_file or self.data_dir / "registry.json"

        # 數據集元數據
        self._datasets: Dict[str, DatasetMetadata] = {}

        # 預定義的合成數據集配置
        self._synthetic_configs: Dict[str, Dict[str, Any]] = {}

        # 數據載入器
        self._loader = DataLoader(data_dir=self.data_dir)

        # 合成數據生成器
        self._generator = SyntheticDataGenerator()

        # 載入已儲存的 registry
        self._load_registry()

        # 註冊內建數據集
        self._register_builtin_datasets()

        self._initialized = True

    def _load_registry(self) -> None:
        """從檔案載入 registry"""
        if self.registry_file.exists():
            try:
                with open(self.registry_file, "r") as f:
                    data = json.load(f)

                for name, meta_dict in data.get("datasets", {}).items():
                    # 轉換 enum
                    meta_dict["dataset_type"] = DatasetType(meta_dict["dataset_type"])
                    meta_dict["source"] = DatasetSource(meta_dict["source"])
                    self._datasets[name] = DatasetMetadata(**meta_dict)

                self._synthetic_configs = data.get("synthetic_configs", {})
                logger.info(f"Loaded {len(self._datasets)} datasets from registry")

            except Exception as e:
                logger.warning(f"Failed to load registry: {e}")

    def _save_registry(self) -> None:
        """儲存 registry 到檔案"""
        try:
            self.registry_file.parent.mkdir(parents=True, exist_ok=True)

            data = {
                "datasets": {
                    name: meta.to_dict() for name, meta in self._datasets.items()
                },
                "synthetic_configs": self._synthetic_configs,
            }

            with open(self.registry_file, "w") as f:
                json.dump(data, f, indent=2)

            logger.debug(f"Saved registry to {self.registry_file}")

        except Exception as e:
            logger.error(f"Failed to save registry: {e}")

    def _register_builtin_datasets(self) -> None:
        """註冊內建的合成數據集配置"""
        builtin_configs = {
            # 時間序列數據集
            "ts_linear_trend": {
                "type": DatasetType.TIME_SERIES,
                "description": "線性上升趨勢時間序列",
                "config": {"trend": "linear_up", "num_rows": 100},
            },
            "ts_seasonal_daily": {
                "type": DatasetType.TIME_SERIES,
                "description": "日季節性時間序列",
                "config": {
                    "trend": "linear_up",
                    "seasonality": "daily",
                    "num_rows": 100,
                },
            },
            "ts_random_walk": {
                "type": DatasetType.TIME_SERIES,
                "description": "隨機遊走時間序列",
                "config": {"trend": "random_walk", "num_rows": 200},
            },
            # 類別數據集
            "cat_5_categories": {
                "type": DatasetType.CATEGORICAL,
                "description": "5 類別比較數據",
                "config": {"num_categories": 5, "num_rows": 50},
            },
            "cat_with_subcategory": {
                "type": DatasetType.CATEGORICAL,
                "description": "帶子類別的比較數據",
                "config": {
                    "num_categories": 4,
                    "include_subcategory": True,
                    "num_rows": 100,
                },
            },
            # 相關性數據集
            "corr_high_positive": {
                "type": DatasetType.CORRELATION,
                "description": "高正相關散點數據",
                "config": {"correlation": 0.9, "num_rows": 100},
            },
            "corr_low_negative": {
                "type": DatasetType.CORRELATION,
                "description": "低負相關散點數據",
                "config": {"correlation": -0.3, "num_rows": 100},
            },
            "corr_no_correlation": {
                "type": DatasetType.CORRELATION,
                "description": "無相關散點數據",
                "config": {"correlation": 0.0, "num_rows": 100},
            },
            # 比例數據集
            "prop_uniform": {
                "type": DatasetType.PROPORTION,
                "description": "均勻分佈比例數據",
                "config": {"num_categories": 5, "distribution": "uniform"},
            },
            "prop_skewed": {
                "type": DatasetType.PROPORTION,
                "description": "偏斜分佈比例數據",
                "config": {"num_categories": 6, "distribution": "skewed"},
            },
            # 分佈數據集
            "dist_normal": {
                "type": DatasetType.DISTRIBUTION,
                "description": "正態分佈數據",
                "config": {"distribution_type": "normal", "num_rows": 200},
            },
            "dist_bimodal": {
                "type": DatasetType.DISTRIBUTION,
                "description": "雙峰分佈數據",
                "config": {"distribution_type": "bimodal", "num_rows": 200},
            },
            # 多變量數據集
            "multi_5vars": {
                "type": DatasetType.MULTI_VARIATE,
                "description": "5 變量多變量數據",
                "config": {"num_variables": 5, "num_rows": 100},
            },
        }

        for name, config in builtin_configs.items():
            self._synthetic_configs[name] = config

    def register(
        self,
        name: str,
        metadata: DatasetMetadata,
        overwrite: bool = False,
    ) -> None:
        """
        註冊數據集

        Args:
            name: 數據集名稱
            metadata: 元數據
            overwrite: 是否覆蓋已存在的
        """
        if name in self._datasets and not overwrite:
            raise ValueError(
                f"Dataset '{name}' already exists. Use overwrite=True to replace."
            )

        self._datasets[name] = metadata
        self._save_registry()
        logger.info(f"Registered dataset: {name}")

    def unregister(self, name: str) -> None:
        """取消註冊數據集"""
        if name in self._datasets:
            del self._datasets[name]
            self._save_registry()
            logger.info(f"Unregistered dataset: {name}")

    def get(self, name: str) -> LoadedDataset:
        """
        取得數據集

        Args:
            name: 數據集名稱

        Returns:
            載入的數據集
        """
        # 檢查是否為預定義的合成數據集
        if name in self._synthetic_configs:
            return self._generate_synthetic(name)

        # 檢查已註冊的數據集
        if name in self._datasets:
            metadata = self._datasets[name]
            return self._loader.load(name, source=metadata.source)

        # 嘗試從本地載入
        try:
            return self._loader.load(name)
        except FileNotFoundError:
            raise KeyError(f"Dataset '{name}' not found in registry")

    def _generate_synthetic(self, name: str) -> LoadedDataset:
        """生成合成數據集"""
        config = self._synthetic_configs[name]
        dataset_type = config["type"]
        gen_config = config.get("config", {})

        # 設置生成器配置
        num_rows = gen_config.pop("num_rows", 100)
        self._generator.config.num_rows = num_rows

        # 生成數據
        dataset = self._generator.generate(dataset_type, **gen_config)

        # 更新名稱
        dataset.metadata.name = name
        dataset.metadata.description = config.get("description", "")

        return dataset

    def list(
        self,
        dataset_type: Optional[Union[DatasetType, str]] = None,
        source: Optional[Union[DatasetSource, str]] = None,
        tags: Optional[List[str]] = None,
        has_missing: Optional[bool] = None,
        has_outliers: Optional[bool] = None,
    ) -> List[str]:
        """
        列出數據集名稱

        Args:
            dataset_type: 篩選數據類型
            source: 篩選數據來源
            tags: 篩選標籤
            has_missing: 篩選是否有缺失值
            has_outliers: 篩選是否有異常值

        Returns:
            符合條件的數據集名稱列表
        """
        # 轉換字串為 enum
        if isinstance(dataset_type, str):
            dataset_type = DatasetType(dataset_type)
        if isinstance(source, str):
            source = DatasetSource(source)

        results = []

        # 檢查已註冊的數據集
        for name, metadata in self._datasets.items():
            if self._matches_filter(
                metadata, dataset_type, source, tags, has_missing, has_outliers
            ):
                results.append(name)

        # 檢查合成數據集配置
        for name, config in self._synthetic_configs.items():
            cfg_type = config["type"]
            if dataset_type and cfg_type != dataset_type:
                continue
            if source and source != DatasetSource.SYNTHETIC:
                continue
            results.append(name)

        return sorted(set(results))

    def _matches_filter(
        self,
        metadata: DatasetMetadata,
        dataset_type: Optional[DatasetType],
        source: Optional[DatasetSource],
        tags: Optional[List[str]],
        has_missing: Optional[bool],
        has_outliers: Optional[bool],
    ) -> bool:
        """檢查元數據是否符合篩選條件"""
        if dataset_type and metadata.dataset_type != dataset_type:
            return False
        if source and metadata.source != source:
            return False
        if tags and not all(tag in metadata.tags for tag in tags):
            return False
        if has_missing is not None and metadata.has_missing != has_missing:
            return False
        if has_outliers is not None and metadata.has_outliers != has_outliers:
            return False
        return True

    def get_metadata(self, name: str) -> DatasetMetadata:
        """取得數據集元數據"""
        if name in self._datasets:
            return self._datasets[name]

        if name in self._synthetic_configs:
            # 生成臨時元數據
            config = self._synthetic_configs[name]
            return DatasetMetadata(
                name=name,
                description=config.get("description", ""),
                dataset_type=config["type"],
                source=DatasetSource.SYNTHETIC,
            )

        raise KeyError(f"Dataset '{name}' not found")

    def search(
        self,
        query: str,
        limit: int = 10,
    ) -> List[str]:
        """
        搜尋數據集

        Args:
            query: 搜尋關鍵字
            limit: 最大結果數

        Returns:
            符合條件的數據集名稱
        """
        query_lower = query.lower()
        results = []

        # 搜尋已註冊的數據集
        for name, metadata in self._datasets.items():
            if self._matches_query(name, metadata, query_lower):
                results.append(name)

        # 搜尋合成數據集配置
        for name, config in self._synthetic_configs.items():
            desc = config.get("description", "").lower()
            type_value = (
                config.get("type", "").value.lower()
                if hasattr(config.get("type", ""), "value")
                else ""
            )
            if (
                query_lower in name.lower()
                or query_lower in desc
                or query_lower in type_value
            ):
                results.append(name)

        return sorted(set(results))[:limit]

    def _matches_query(self, name: str, metadata: DatasetMetadata, query: str) -> bool:
        """檢查是否匹配搜尋查詢"""
        return (
            query in name.lower()
            or query in metadata.description.lower()
            or query in metadata.dataset_type.value.lower()
            or any(query in tag.lower() for tag in metadata.tags)
        )

    def stats(self) -> Dict[str, Any]:
        """取得 registry 統計資訊"""
        type_counts = {}
        source_counts = {}

        for metadata in self._datasets.values():
            # 按類型統計
            type_name = metadata.dataset_type.value
            type_counts[type_name] = type_counts.get(type_name, 0) + 1

            # 按來源統計
            source_name = metadata.source.value
            source_counts[source_name] = source_counts.get(source_name, 0) + 1

        # 合成數據集統計
        for config in self._synthetic_configs.values():
            type_name = config["type"].value
            type_counts[type_name] = type_counts.get(type_name, 0) + 1
            source_counts["synthetic"] = source_counts.get("synthetic", 0) + 1

        return {
            "total_registered": len(self._datasets),
            "total_synthetic_configs": len(self._synthetic_configs),
            "by_type": type_counts,
            "by_source": source_counts,
        }

    def register_synthetic_config(
        self,
        name: str,
        dataset_type: Union[DatasetType, str],
        description: str = "",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """註冊新的合成數據集配置"""
        if isinstance(dataset_type, str):
            dataset_type = DatasetType(dataset_type)

        self._synthetic_configs[name] = {
            "type": dataset_type,
            "description": description,
            "config": config or {},
        }
        self._save_registry()
        logger.info(f"Registered synthetic config: {name}")


# 全域 registry 實例
_registry: Optional[DatasetRegistry] = None


def get_registry(data_dir: Optional[Path] = None) -> DatasetRegistry:
    """取得全域 registry 實例"""
    global _registry
    if _registry is None:
        _registry = DatasetRegistry(data_dir=data_dir)
    return _registry


# 便利函數
def get_dataset(name: str) -> LoadedDataset:
    """便利函數：取得數據集"""
    return get_registry().get(name)


def list_datasets(
    dataset_type: Optional[Union[DatasetType, str]] = None,
    source: Optional[Union[DatasetSource, str]] = None,
) -> List[str]:
    """便利函數：列出數據集"""
    return get_registry().list(dataset_type=dataset_type, source=source)


def search_datasets(query: str, limit: int = 10) -> List[str]:
    """便利函數：搜尋數據集"""
    return get_registry().search(query, limit)
