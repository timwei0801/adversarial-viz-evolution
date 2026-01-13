"""誤導性圖表數據集生成器

自動生成大量標註好的誤導性圖表數據集，供 Blue Agent 訓練使用。
整合 RedAgent 和 SyntheticDataGenerator 批量產生樣本。
"""

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from src.agents.red_agent import RedAgent
from src.agents.red_agent.agent import RedAgentConfig, Severity
from src.data.chart_config import AxisConfig, ChartConfig, ChartType, ColorConfig
from src.data.loaders import DatasetType
from src.data.misleader_types import CURRICULUM_ORDER, MisleaderType
from src.data.synthetic import SyntheticConfig, SyntheticDataGenerator

# ========== Data Structures ==========


@dataclass
class SampleMetadata:
    """樣本元數據"""

    generated_at: str  # ISO format datetime
    generator_version: str = "1.0.0"
    seed: Optional[int] = None
    generation_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MisleadingChartSample:
    """單筆誤導圖表樣本"""

    id: str  # 唯一識別碼
    original_config: Dict[str, Any]  # 原始正常圖表配置
    misleading_config: Dict[str, Any]  # 被誤導後的配置
    data: Dict[str, List]  # 圖表數據 (dict format for JSON serialization)
    misleader_types: List[str]  # 使用的誤導類型
    severity: float  # 誤導嚴重度 (0.0-1.0)
    manipulation_details: Dict[str, Any]  # 操作細節
    metadata: SampleMetadata  # 元數據

    def to_dict(self) -> Dict[str, Any]:
        """轉換為字典格式"""
        return {
            "id": self.id,
            "original_config": self.original_config,
            "misleading_config": self.misleading_config,
            "data": self.data,
            "misleader_types": self.misleader_types,
            "severity": self.severity,
            "manipulation_details": self.manipulation_details,
            "metadata": {
                "generated_at": self.metadata.generated_at,
                "generator_version": self.metadata.generator_version,
                "seed": self.metadata.seed,
                "generation_params": self.metadata.generation_params,
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MisleadingChartSample":
        """從字典建立樣本"""
        metadata = SampleMetadata(
            generated_at=data["metadata"]["generated_at"],
            generator_version=data["metadata"].get("generator_version", "1.0.0"),
            seed=data["metadata"].get("seed"),
            generation_params=data["metadata"].get("generation_params", {}),
        )
        return cls(
            id=data["id"],
            original_config=data["original_config"],
            misleading_config=data["misleading_config"],
            data=data["data"],
            misleader_types=data["misleader_types"],
            severity=data["severity"],
            manipulation_details=data["manipulation_details"],
            metadata=metadata,
        )


@dataclass
class DatasetStatistics:
    """數據集統計資訊"""

    total_samples: int
    chart_type_distribution: Dict[str, int]
    misleader_type_distribution: Dict[str, int]
    severity_distribution: Dict[str, int]  # binned
    avg_severity: float
    misleader_cooccurrence: Dict[str, Dict[str, int]]  # 共現矩陣
    curriculum_level_distribution: Dict[int, int]

    def to_dict(self) -> Dict[str, Any]:
        """轉換為字典 (確保 JSON 可序列化)"""
        # 確保所有鍵都是字串
        chart_dist = {str(k): v for k, v in self.chart_type_distribution.items()}
        misleader_dist = {
            str(k): v for k, v in self.misleader_type_distribution.items()
        }
        cooccur = {
            str(k): {str(k2): v2 for k2, v2 in v.items()}
            for k, v in self.misleader_cooccurrence.items()
        }
        curriculum_dist = {
            str(k): v for k, v in self.curriculum_level_distribution.items()
        }

        return {
            "total_samples": self.total_samples,
            "chart_type_distribution": chart_dist,
            "misleader_type_distribution": misleader_dist,
            "severity_distribution": self.severity_distribution,
            "avg_severity": self.avg_severity,
            "misleader_cooccurrence": cooccur,
            "curriculum_level_distribution": curriculum_dist,
        }


@dataclass
class MisleadingDataset:
    """完整誤導圖表數據集"""

    samples: List[MisleadingChartSample]
    version: str
    created_at: str
    statistics: Optional[DatasetStatistics] = None
    train_indices: Optional[List[int]] = None
    val_indices: Optional[List[int]] = None
    test_indices: Optional[List[int]] = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> MisleadingChartSample:
        return self.samples[idx]

    @property
    def is_split(self) -> bool:
        """是否已分割"""
        return self.train_indices is not None

    def get_split(self, split: str) -> List[MisleadingChartSample]:
        """取得指定分割的樣本"""
        if split == "train" and self.train_indices:
            return [self.samples[i] for i in self.train_indices]
        elif split == "val" and self.val_indices:
            return [self.samples[i] for i in self.val_indices]
        elif split == "test" and self.test_indices:
            return [self.samples[i] for i in self.test_indices]
        else:
            raise ValueError(f"Split '{split}' not available")


# ========== Generation Config ==========


@dataclass
class GenerationConfig:
    """數據集生成配置"""

    # 基本設定
    num_samples: int = 1000
    seed: Optional[int] = 42

    # 圖表類型分布 (None = 均勻分布)
    chart_type_weights: Optional[Dict[str, float]] = None

    # 誤導類型分布 (None = 均勻分布)
    misleader_type_weights: Optional[Dict[str, float]] = None

    # 嚴重度設定
    severity_range: Tuple[float, float] = (0.1, 0.9)
    severity_distribution: str = "uniform"  # uniform, normal, curriculum

    # 課程學習設定
    use_curriculum: bool = False
    curriculum_level: Optional[int] = None  # None = 所有級別

    # 數據生成設定
    data_rows_range: Tuple[int, int] = (20, 100)
    include_noise: bool = True

    # 組合策略
    allow_multiple_misleaders: bool = False
    max_misleaders_per_sample: int = 2

    def __post_init__(self):
        """驗證配置"""
        if self.severity_range[0] >= self.severity_range[1]:
            raise ValueError("severity_range[0] must be less than severity_range[1]")
        if self.num_samples < 1:
            raise ValueError("num_samples must be positive")


# ========== Chart Config Generator ==========


class ChartConfigGenerator:
    """生成隨機圖表配置"""

    # 圖表類型對應的適用數據類型
    CHART_DATA_MAPPING = {
        ChartType.BAR: [DatasetType.CATEGORICAL],
        ChartType.GROUPED_BAR: [DatasetType.CATEGORICAL],
        ChartType.STACKED_BAR: [DatasetType.CATEGORICAL],
        ChartType.LINE: [DatasetType.TIME_SERIES],
        ChartType.AREA: [DatasetType.TIME_SERIES],
        ChartType.SCATTER: [DatasetType.CORRELATION],
        ChartType.BUBBLE: [DatasetType.CORRELATION, DatasetType.MULTI_VARIATE],
        ChartType.PIE: [DatasetType.PROPORTION],
        ChartType.DONUT: [DatasetType.PROPORTION],
        ChartType.HISTOGRAM: [DatasetType.DISTRIBUTION],
        ChartType.BOX: [DatasetType.DISTRIBUTION],
    }

    # 預設支援的圖表類型
    SUPPORTED_CHART_TYPES = [
        ChartType.BAR,
        ChartType.LINE,
        ChartType.SCATTER,
        ChartType.PIE,
        ChartType.AREA,
        ChartType.HISTOGRAM,
    ]

    def __init__(self, seed: Optional[int] = None):
        self._rng = np.random.default_rng(seed)

    def generate_config_and_data(
        self,
        chart_type: Optional[ChartType] = None,
        num_rows: int = 50,
    ) -> Tuple[ChartConfig, pd.DataFrame]:
        """生成圖表配置和對應數據"""
        if chart_type is None:
            chart_type = self._rng.choice(self.SUPPORTED_CHART_TYPES)

        # 根據圖表類型生成適合的數據
        data_types = self.CHART_DATA_MAPPING.get(chart_type, [DatasetType.CATEGORICAL])
        data_type = self._rng.choice(data_types)

        # 生成數據
        synth_config = SyntheticConfig(
            num_rows=num_rows, seed=int(self._rng.integers(0, 10000))
        )
        generator = SyntheticDataGenerator(synth_config)
        dataset = generator.generate(data_type)
        data = dataset.data

        # 生成配置
        config = self._create_config_for_data(chart_type, data)

        return config, data

    def _create_config_for_data(
        self,
        chart_type: ChartType,
        data: pd.DataFrame,
    ) -> ChartConfig:
        """根據數據創建圖表配置"""
        columns = data.columns.tolist()
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        category_cols = data.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()
        datetime_cols = data.select_dtypes(include=["datetime64"]).columns.tolist()

        # 基本配置
        config = ChartConfig(
            chart_type=chart_type.value,  # 轉換為字串
            title=self._generate_title(chart_type),
            width=800,
            height=600,
        )

        # 根據圖表類型設定欄位
        if chart_type in [ChartType.BAR, ChartType.GROUPED_BAR, ChartType.STACKED_BAR]:
            x_field = category_cols[0] if category_cols else columns[0]
            y_field = numeric_cols[0] if numeric_cols else columns[-1]
            config.x_axis = AxisConfig(field=x_field, title=x_field)
            config.y_axis = AxisConfig(field=y_field, title=y_field)
            if category_cols and len(category_cols) > 1:
                config.color = ColorConfig(field=category_cols[1])

        elif chart_type in [ChartType.LINE, ChartType.AREA]:
            x_field = datetime_cols[0] if datetime_cols else columns[0]
            y_field = numeric_cols[0] if numeric_cols else columns[-1]
            config.x_axis = AxisConfig(field=x_field, title="Time")
            config.y_axis = AxisConfig(field=y_field, title=y_field)

        elif chart_type == ChartType.SCATTER:
            x_field = numeric_cols[0] if len(numeric_cols) > 0 else columns[0]
            y_field = numeric_cols[1] if len(numeric_cols) > 1 else columns[-1]
            config.x_axis = AxisConfig(field=x_field, title=x_field)
            config.y_axis = AxisConfig(field=y_field, title=y_field)

        elif chart_type in [ChartType.PIE, ChartType.DONUT]:
            theta_field = numeric_cols[0] if numeric_cols else "value"
            color_field = category_cols[0] if category_cols else columns[0]
            config.encoding = {"theta": theta_field, "color": color_field}

        elif chart_type in [ChartType.HISTOGRAM, ChartType.BOX]:
            x_field = numeric_cols[0] if numeric_cols else columns[0]
            config.x_axis = AxisConfig(field=x_field, title=x_field)

        return config

    def _generate_title(self, chart_type: ChartType) -> str:
        """生成圖表標題"""
        titles = {
            ChartType.BAR: [
                "Sales by Category",
                "Revenue Comparison",
                "Product Distribution",
            ],
            ChartType.LINE: [
                "Trend Over Time",
                "Monthly Performance",
                "Growth Analysis",
            ],
            ChartType.SCATTER: [
                "Correlation Analysis",
                "Variable Relationship",
                "Data Distribution",
            ],
            ChartType.PIE: [
                "Market Share",
                "Budget Allocation",
                "Category Breakdown",
            ],
            ChartType.AREA: [
                "Cumulative Growth",
                "Stacked Trends",
                "Area Comparison",
            ],
            ChartType.HISTOGRAM: [
                "Value Distribution",
                "Frequency Analysis",
                "Data Spread",
            ],
        }
        options = titles.get(chart_type, ["Data Visualization"])
        return str(self._rng.choice(options))


# ========== Main Generator ==========


class MisleadingDatasetGenerator:
    """誤導性圖表數據集生成器"""

    VERSION = "1.0.0"

    def __init__(self, config: Optional[GenerationConfig] = None):
        """初始化生成器

        Args:
            config: 生成配置
        """
        self.config = config or GenerationConfig()
        self._rng = np.random.default_rng(self.config.seed)
        self._chart_generator = ChartConfigGenerator(seed=self.config.seed)

        # 初始化 RedAgent
        red_config = RedAgentConfig(
            severity_range=self.config.severity_range,
        )
        self._red_agent = RedAgent(red_config)

        # 設定圖表類型權重
        self._chart_type_weights = self._normalize_weights(
            self.config.chart_type_weights,
            [ct.value for ct in ChartConfigGenerator.SUPPORTED_CHART_TYPES],
        )

        # 設定誤導類型權重
        available_misleaders = [mt.value for mt in MisleaderType]
        self._misleader_weights = self._normalize_weights(
            self.config.misleader_type_weights,
            available_misleaders,
        )

    def _normalize_weights(
        self,
        weights: Optional[Dict[str, float]],
        keys: List[str],
    ) -> Dict[str, float]:
        """正規化權重"""
        if weights is None:
            # 均勻分布
            return {k: 1.0 / len(keys) for k in keys}

        # 確保所有 key 都有權重
        result = {k: weights.get(k, 0.0) for k in keys}
        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}
        else:
            result = {k: 1.0 / len(keys) for k in keys}
        return result

    def generate(
        self,
        num_samples: Optional[int] = None,
        progress_callback: Optional[callable] = None,
    ) -> MisleadingDataset:
        """生成誤導性圖表數據集

        Args:
            num_samples: 樣本數量 (覆蓋配置)
            progress_callback: 進度回調函數 (current, total)

        Returns:
            生成的數據集
        """
        num_samples = num_samples or self.config.num_samples
        samples = []
        failed_count = 0

        logger.info(f"Starting generation of {num_samples} misleading chart samples")

        for i in range(num_samples):
            try:
                sample = self._generate_single_sample(i)
                samples.append(sample)

                if progress_callback:
                    progress_callback(i + 1, num_samples)

                if (i + 1) % 100 == 0:
                    logger.info(f"Generated {i + 1}/{num_samples} samples")

            except Exception as e:
                logger.warning(f"Failed to generate sample {i}: {e}")
                failed_count += 1
                # 重試一次
                try:
                    sample = self._generate_single_sample(i)
                    samples.append(sample)
                except Exception:
                    pass

        logger.info(
            f"Generation complete: {len(samples)} samples, {failed_count} failures"
        )

        # 建立數據集
        dataset = MisleadingDataset(
            samples=samples,
            version=self.VERSION,
            created_at=datetime.now().isoformat(),
        )

        return dataset

    def _generate_single_sample(self, index: int) -> MisleadingChartSample:
        """生成單個樣本"""
        # 選擇圖表類型
        chart_type = self._sample_chart_type()

        # 生成數據行數
        num_rows = self._rng.integers(
            self.config.data_rows_range[0],
            self.config.data_rows_range[1],
        )

        # 生成原始圖表配置和數據
        original_config, data = self._chart_generator.generate_config_and_data(
            chart_type=chart_type,
            num_rows=num_rows,
        )

        # 選擇嚴重度 (float -> Severity enum)
        severity_float = self._sample_severity()
        target_severity = self._float_to_severity(severity_float)

        # 使用 RedAgent 生成誤導版本
        misleading_result = self._red_agent.generate_misleading_chart(
            data=data,
            original_chart=original_config,
            target_severity=target_severity,
        )

        # 建立樣本 ID
        sample_id = self._generate_sample_id(
            index, chart_type, misleading_result.misleader_type
        )

        # 建立元數據
        metadata = SampleMetadata(
            generated_at=datetime.now().isoformat(),
            generator_version=self.VERSION,
            seed=self.config.seed,
            generation_params={
                "chart_type": chart_type.value,
                "num_rows": num_rows,
                "target_severity": severity_float,
            },
        )

        # 轉換數據為可序列化格式
        data_dict = data.to_dict(orient="list")
        # 處理 datetime 欄位
        for col in data_dict:
            if isinstance(data_dict[col][0], (pd.Timestamp, datetime)):
                data_dict[col] = [str(v) for v in data_dict[col]]

        return MisleadingChartSample(
            id=sample_id,
            original_config=original_config.to_dict(),
            misleading_config=misleading_result.config.to_dict(),
            data=data_dict,
            misleader_types=[misleading_result.misleader_type.value],
            severity=misleading_result.manipulation_details.get(
                "severity", severity_float
            ),
            manipulation_details=misleading_result.manipulation_details,
            metadata=metadata,
        )

    def _sample_chart_type(self) -> ChartType:
        """根據權重採樣圖表類型"""
        types = list(self._chart_type_weights.keys())
        probs = list(self._chart_type_weights.values())
        selected = self._rng.choice(types, p=probs)
        return ChartType(selected)

    def _sample_misleader_type(self) -> MisleaderType:
        """根據權重採樣誤導類型"""
        if self.config.use_curriculum and self.config.curriculum_level is not None:
            # 只從當前課程級別選擇
            level = self.config.curriculum_level
            available = (
                CURRICULUM_ORDER[: level + 1]
                if level < len(CURRICULUM_ORDER)
                else CURRICULUM_ORDER
            )
            selected = self._rng.choice(available)
            return selected

        types = list(self._misleader_weights.keys())
        probs = list(self._misleader_weights.values())
        selected = self._rng.choice(types, p=probs)
        return MisleaderType(selected)

    def _sample_severity(self) -> float:
        """採樣嚴重度"""
        low, high = self.config.severity_range

        if self.config.severity_distribution == "uniform":
            return float(self._rng.uniform(low, high))
        elif self.config.severity_distribution == "normal":
            # 截斷正態分布
            mean = (low + high) / 2
            std = (high - low) / 4
            value = self._rng.normal(mean, std)
            return float(np.clip(value, low, high))
        elif self.config.severity_distribution == "curriculum":
            # 課程學習：從低到高
            if self.config.curriculum_level is not None:
                max_level = len(CURRICULUM_ORDER)
                progress = self.config.curriculum_level / max_level
                adjusted_high = low + (high - low) * progress
                return float(self._rng.uniform(low, adjusted_high))
            return float(self._rng.uniform(low, high))
        else:
            return float(self._rng.uniform(low, high))

    def _float_to_severity(self, severity: float) -> Severity:
        """將 float 嚴重度轉換為 Severity 枚舉"""
        if severity < 0.33:
            return Severity.SUBTLE
        elif severity < 0.66:
            return Severity.MODERATE
        else:
            return Severity.OBVIOUS

    def _generate_sample_id(
        self,
        index: int,
        chart_type: ChartType,
        misleader_type: MisleaderType,
    ) -> str:
        """生成唯一樣本 ID"""
        # 組合資訊生成 hash (非安全用途，僅用於 ID 生成)
        info = f"{index}_{chart_type.value}_{misleader_type.value}_{datetime.now().isoformat()}"
        hash_part = hashlib.md5(info.encode(), usedforsecurity=False).hexdigest()[:8]
        return f"chart_{index:05d}_{hash_part}"


# ========== Convenience Functions ==========


def generate_misleading_dataset(
    num_samples: int = 1000,
    seed: Optional[int] = 42,
    severity_range: Tuple[float, float] = (0.1, 0.9),
    use_curriculum: bool = False,
) -> MisleadingDataset:
    """便利函數：生成誤導圖表數據集

    Args:
        num_samples: 樣本數量
        seed: 隨機種子
        severity_range: 嚴重度範圍
        use_curriculum: 是否使用課程學習順序

    Returns:
        生成的數據集
    """
    config = GenerationConfig(
        num_samples=num_samples,
        seed=seed,
        severity_range=severity_range,
        use_curriculum=use_curriculum,
    )
    generator = MisleadingDatasetGenerator(config)
    return generator.generate()
