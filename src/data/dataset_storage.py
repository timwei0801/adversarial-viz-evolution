"""數據集儲存與載入

提供 JSON 和 Parquet 格式的數據集持久化功能。
支援增量儲存和批量載入。
"""

import json
import shutil
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from loguru import logger


class CustomJSONEncoder(json.JSONEncoder):
    """自定義 JSON encoder，處理 numpy、enum 和 Path 類型"""

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, Enum):
            return obj.value
        elif isinstance(obj, (datetime, pd.Timestamp)):
            return obj.isoformat()
        elif isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


from .dataset_generator import (  # noqa: E402
    DatasetStatistics,
    MisleadingChartSample,
    MisleadingDataset,
    SampleMetadata,
)


class DatasetStorage:
    """數據集儲存管理器"""

    METADATA_FILE = "metadata.json"
    STATISTICS_FILE = "statistics.json"
    SAMPLES_DIR = "samples"
    SPLITS_DIR = "splits"

    def __init__(self, base_dir: Union[str, Path] = "datasets"):
        """初始化儲存管理器

        Args:
            base_dir: 數據集根目錄
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        dataset: MisleadingDataset,
        name: str,
        format: str = "json",
        overwrite: bool = False,
    ) -> Path:
        """儲存數據集

        Args:
            dataset: 要儲存的數據集
            name: 數據集名稱
            format: 儲存格式 (json, parquet)
            overwrite: 是否覆蓋已存在的數據集

        Returns:
            數據集目錄路徑
        """
        dataset_dir = self.base_dir / name

        if dataset_dir.exists():
            if overwrite:
                logger.warning(f"Overwriting existing dataset: {name}")
                shutil.rmtree(dataset_dir)
            else:
                raise FileExistsError(
                    f"Dataset '{name}' already exists. Use overwrite=True to replace."
                )

        dataset_dir.mkdir(parents=True)
        samples_dir = dataset_dir / self.SAMPLES_DIR
        samples_dir.mkdir()

        logger.info(f"Saving dataset '{name}' with {len(dataset)} samples")

        # 儲存元數據
        metadata = {
            "name": name,
            "version": dataset.version,
            "created_at": dataset.created_at,
            "num_samples": len(dataset),
            "format": format,
            "has_splits": dataset.is_split,
        }
        self._save_json(dataset_dir / self.METADATA_FILE, metadata)

        # 儲存統計資訊
        if dataset.statistics:
            self._save_json(
                dataset_dir / self.STATISTICS_FILE,
                dataset.statistics.to_dict(),
            )

        # 儲存樣本
        if format == "json":
            self._save_samples_json(samples_dir, dataset.samples)
        elif format == "parquet":
            self._save_samples_parquet(samples_dir, dataset.samples)
        else:
            raise ValueError(f"Unsupported format: {format}")

        # 儲存分割資訊
        if dataset.is_split:
            splits_dir = dataset_dir / self.SPLITS_DIR
            splits_dir.mkdir()
            self._save_splits(splits_dir, dataset)

        logger.info(f"Dataset saved to {dataset_dir}")
        return dataset_dir

    def load(
        self,
        name: str,
        load_samples: bool = True,
    ) -> MisleadingDataset:
        """載入數據集

        Args:
            name: 數據集名稱
            load_samples: 是否載入樣本 (False 只載入元數據)

        Returns:
            載入的數據集
        """
        dataset_dir = self.base_dir / name

        if not dataset_dir.exists():
            raise FileNotFoundError(f"Dataset '{name}' not found")

        # 載入元數據
        metadata = self._load_json(dataset_dir / self.METADATA_FILE)
        format = metadata.get("format", "json")

        logger.info(f"Loading dataset '{name}' ({format} format)")

        # 載入樣本
        samples = []
        if load_samples:
            samples_dir = dataset_dir / self.SAMPLES_DIR
            if format == "json":
                samples = self._load_samples_json(samples_dir)
            elif format == "parquet":
                samples = self._load_samples_parquet(samples_dir)

        # 載入統計資訊
        statistics = None
        stats_file = dataset_dir / self.STATISTICS_FILE
        if stats_file.exists():
            stats_dict = self._load_json(stats_file)
            statistics = DatasetStatistics(**stats_dict)

        # 載入分割資訊
        train_indices = None
        val_indices = None
        test_indices = None

        splits_dir = dataset_dir / self.SPLITS_DIR
        if splits_dir.exists():
            train_indices = self._load_split_indices(splits_dir / "train.txt")
            val_indices = self._load_split_indices(splits_dir / "val.txt")
            test_indices = self._load_split_indices(splits_dir / "test.txt")

        dataset = MisleadingDataset(
            samples=samples,
            version=metadata["version"],
            created_at=metadata["created_at"],
            statistics=statistics,
            train_indices=train_indices,
            val_indices=val_indices,
            test_indices=test_indices,
        )

        logger.info(f"Loaded {len(samples)} samples from '{name}'")
        return dataset

    def list_datasets(self) -> List[Dict[str, Any]]:
        """列出所有數據集

        Returns:
            數據集元數據列表
        """
        datasets = []

        for path in self.base_dir.iterdir():
            if path.is_dir():
                metadata_file = path / self.METADATA_FILE
                if metadata_file.exists():
                    metadata = self._load_json(metadata_file)
                    metadata["path"] = str(path)
                    datasets.append(metadata)

        return sorted(datasets, key=lambda x: x.get("created_at", ""), reverse=True)

    def delete(self, name: str) -> bool:
        """刪除數據集

        Args:
            name: 數據集名稱

        Returns:
            是否成功刪除
        """
        dataset_dir = self.base_dir / name

        if not dataset_dir.exists():
            logger.warning(f"Dataset '{name}' not found")
            return False

        shutil.rmtree(dataset_dir)
        logger.info(f"Deleted dataset '{name}'")
        return True

    def export_to_single_file(
        self,
        name: str,
        output_path: Union[str, Path],
        format: str = "json",
    ) -> Path:
        """導出數據集為單一檔案

        Args:
            name: 數據集名稱
            output_path: 輸出路徑
            format: 輸出格式 (json, parquet, csv)

        Returns:
            輸出檔案路徑
        """
        dataset = self.load(name)
        output_path = Path(output_path)

        if format == "json":
            data = {
                "version": dataset.version,
                "created_at": dataset.created_at,
                "num_samples": len(dataset),
                "samples": [s.to_dict() for s in dataset.samples],
            }
            if dataset.statistics:
                data["statistics"] = dataset.statistics.to_dict()
            self._save_json(output_path, data)

        elif format == "parquet":
            # 轉換為 DataFrame
            records = []
            for sample in dataset.samples:
                record = {
                    "id": sample.id,
                    "misleader_types": json.dumps(sample.misleader_types),
                    "severity": sample.severity,
                    "original_config": json.dumps(sample.original_config),
                    "misleading_config": json.dumps(sample.misleading_config),
                    "data": json.dumps(sample.data),
                    "manipulation_details": json.dumps(sample.manipulation_details),
                }
                records.append(record)
            df = pd.DataFrame(records)
            df.to_parquet(output_path, index=False)

        elif format == "csv":
            # 簡化版 CSV (僅包含主要欄位)
            records = []
            for sample in dataset.samples:
                record = {
                    "id": sample.id,
                    "misleader_types": ",".join(sample.misleader_types),
                    "severity": sample.severity,
                    "chart_type": sample.original_config.get("chart_type", ""),
                }
                records.append(record)
            df = pd.DataFrame(records)
            df.to_csv(output_path, index=False)

        else:
            raise ValueError(f"Unsupported export format: {format}")

        logger.info(f"Exported dataset to {output_path}")
        return output_path

    # ===== Private Methods =====

    def _save_json(self, path: Path, data: Any) -> None:
        """儲存 JSON 檔案"""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, cls=CustomJSONEncoder)

    def _load_json(self, path: Path) -> Any:
        """載入 JSON 檔案"""
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_samples_json(
        self,
        samples_dir: Path,
        samples: List[MisleadingChartSample],
    ) -> None:
        """以 JSON 格式儲存樣本"""
        for sample in samples:
            sample_file = samples_dir / f"{sample.id}.json"
            self._save_json(sample_file, sample.to_dict())

    def _load_samples_json(self, samples_dir: Path) -> List[MisleadingChartSample]:
        """載入 JSON 格式樣本"""
        samples = []
        for sample_file in sorted(samples_dir.glob("*.json")):
            data = self._load_json(sample_file)
            sample = MisleadingChartSample.from_dict(data)
            samples.append(sample)
        return samples

    def _save_samples_parquet(
        self,
        samples_dir: Path,
        samples: List[MisleadingChartSample],
    ) -> None:
        """以 Parquet 格式儲存樣本"""
        records = []
        for sample in samples:
            record = {
                "id": sample.id,
                "misleader_types": json.dumps(
                    sample.misleader_types, cls=CustomJSONEncoder
                ),
                "severity": sample.severity,
                "original_config": json.dumps(
                    sample.original_config, cls=CustomJSONEncoder
                ),
                "misleading_config": json.dumps(
                    sample.misleading_config, cls=CustomJSONEncoder
                ),
                "data": json.dumps(sample.data, cls=CustomJSONEncoder),
                "manipulation_details": json.dumps(
                    sample.manipulation_details, cls=CustomJSONEncoder
                ),
                "generated_at": sample.metadata.generated_at,
                "generator_version": sample.metadata.generator_version,
                "seed": sample.metadata.seed,
                "generation_params": json.dumps(
                    sample.metadata.generation_params, cls=CustomJSONEncoder
                ),
            }
            records.append(record)

        df = pd.DataFrame(records)
        df.to_parquet(samples_dir / "samples.parquet", index=False)

    def _load_samples_parquet(self, samples_dir: Path) -> List[MisleadingChartSample]:
        """載入 Parquet 格式樣本"""
        parquet_file = samples_dir / "samples.parquet"
        if not parquet_file.exists():
            return []

        df = pd.read_parquet(parquet_file)
        samples = []

        for _, row in df.iterrows():
            metadata = SampleMetadata(
                generated_at=row["generated_at"],
                generator_version=row.get("generator_version", "1.0.0"),
                seed=row.get("seed"),
                generation_params=json.loads(row.get("generation_params", "{}")),
            )
            sample = MisleadingChartSample(
                id=row["id"],
                original_config=json.loads(row["original_config"]),
                misleading_config=json.loads(row["misleading_config"]),
                data=json.loads(row["data"]),
                misleader_types=json.loads(row["misleader_types"]),
                severity=row["severity"],
                manipulation_details=json.loads(row["manipulation_details"]),
                metadata=metadata,
            )
            samples.append(sample)

        return samples

    def _save_splits(self, splits_dir: Path, dataset: MisleadingDataset) -> None:
        """儲存分割索引"""
        if dataset.train_indices:
            self._save_split_indices(splits_dir / "train.txt", dataset.train_indices)
        if dataset.val_indices:
            self._save_split_indices(splits_dir / "val.txt", dataset.val_indices)
        if dataset.test_indices:
            self._save_split_indices(splits_dir / "test.txt", dataset.test_indices)

    def _save_split_indices(self, path: Path, indices: List[int]) -> None:
        """儲存分割索引到檔案"""
        with open(path, "w") as f:
            for idx in indices:
                f.write(f"{idx}\n")

    def _load_split_indices(self, path: Path) -> Optional[List[int]]:
        """載入分割索引"""
        if not path.exists():
            return None
        with open(path, "r") as f:
            return [int(line.strip()) for line in f if line.strip()]


# ===== Convenience Functions =====


def save_dataset(
    dataset: MisleadingDataset,
    name: str,
    base_dir: str = "datasets",
    format: str = "json",
) -> Path:
    """便利函數：儲存數據集"""
    storage = DatasetStorage(base_dir)
    return storage.save(dataset, name, format=format)


def load_dataset(
    name: str,
    base_dir: str = "datasets",
) -> MisleadingDataset:
    """便利函數：載入數據集"""
    storage = DatasetStorage(base_dir)
    return storage.load(name)
