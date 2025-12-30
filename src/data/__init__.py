"""
Data Module

Contains data structures, chart configurations, misleader type definitions,
and data loading/processing utilities.
"""

from .chart_config import AnnotationConfig, AxisConfig, ChartConfig, ColorConfig

# Downloaders
from .downloaders import (
    BuiltinDatasetDownloader,
    DatasetDownloadManager,
    DownloadableDataset,
    KaggleDownloader,
    UCIDownloader,
    download_dataset,
    download_recommended_datasets,
    list_downloadable_datasets,
)

# Data loading
from .loaders import (
    BaseLoader,
    DataLoader,
    DatasetMetadata,
    DatasetSource,
    DatasetType,
    LoadedDataset,
    LocalLoader,
    list_datasets,
    load_dataset,
)

# Misleader types
from .misleader_types import MISLEADER_TAXONOMY, MisleaderCategory, MisleaderType

# Data preprocessing
from .preprocessing import (
    DataPreprocessor,
    ImputationMethod,
    OutlierMethod,
    PreprocessingConfig,
    ScalingMethod,
    clean_data,
    detect_outliers,
    fill_missing,
    get_data_summary,
    normalize_data,
)

# Data registry
from .registry import DatasetRegistry, get_dataset, get_registry, search_datasets

# Data splitting
from .splitting import (
    DataSplitter,
    SplitConfig,
    SplitResult,
    SplitStrategy,
    TimeSeriesSplitter,
    stratified_split,
    time_series_split,
    train_test_split,
    train_val_test_split,
)

# Synthetic data generation
from .synthetic import (
    MissingConfig,
    NoiseConfig,
    OutlierConfig,
    SeasonalityType,
    SyntheticConfig,
    SyntheticDataGenerator,
    TrendType,
    generate_categorical,
    generate_correlation,
    generate_proportion,
    generate_time_series,
)

__all__ = [
    # Chart config
    "ChartConfig",
    "AxisConfig",
    "ColorConfig",
    "AnnotationConfig",
    # Misleader types
    "MisleaderType",
    "MisleaderCategory",
    "MISLEADER_TAXONOMY",
    # Data loading
    "DataLoader",
    "BaseLoader",
    "LocalLoader",
    "LoadedDataset",
    "DatasetMetadata",
    "DatasetType",
    "DatasetSource",
    "load_dataset",
    "list_datasets",
    # Synthetic data
    "SyntheticDataGenerator",
    "SyntheticConfig",
    "NoiseConfig",
    "OutlierConfig",
    "MissingConfig",
    "TrendType",
    "SeasonalityType",
    "generate_time_series",
    "generate_categorical",
    "generate_correlation",
    "generate_proportion",
    # Registry
    "DatasetRegistry",
    "get_registry",
    "get_dataset",
    "search_datasets",
    # Preprocessing
    "DataPreprocessor",
    "PreprocessingConfig",
    "ScalingMethod",
    "ImputationMethod",
    "OutlierMethod",
    "clean_data",
    "normalize_data",
    "fill_missing",
    "detect_outliers",
    "get_data_summary",
    # Splitting
    "DataSplitter",
    "SplitConfig",
    "SplitResult",
    "SplitStrategy",
    "TimeSeriesSplitter",
    "train_test_split",
    "train_val_test_split",
    "stratified_split",
    "time_series_split",
    # Downloaders
    "DatasetDownloadManager",
    "UCIDownloader",
    "KaggleDownloader",
    "BuiltinDatasetDownloader",
    "DownloadableDataset",
    "download_dataset",
    "download_recommended_datasets",
    "list_downloadable_datasets",
]
