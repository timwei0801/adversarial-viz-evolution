"""數據模組測試

測試數據載入、合成、預處理和分割功能。
"""

import numpy as np
import pandas as pd
import pytest

from src.data import (  # Synthetic data; Preprocessing; Splitting; Registry
    DataPreprocessor,
    DatasetType,
    DataSplitter,
    ImputationMethod,
    MissingConfig,
    NoiseConfig,
    OutlierConfig,
    OutlierMethod,
    PreprocessingConfig,
    ScalingMethod,
    SeasonalityType,
    SplitConfig,
    SplitStrategy,
    SyntheticConfig,
    SyntheticDataGenerator,
    TimeSeriesSplitter,
    TrendType,
    clean_data,
    detect_outliers,
    fill_missing,
    generate_categorical,
    generate_correlation,
    generate_proportion,
    generate_time_series,
    get_data_summary,
    get_registry,
    normalize_data,
    stratified_split,
    time_series_split,
    train_test_split,
    train_val_test_split,
)


# ============================================================
# 合成數據生成器測試
# ============================================================
class TestSyntheticDataGenerator:
    """測試合成數據生成器"""

    def test_generate_time_series(self):
        """測試生成時間序列數據"""
        dataset = generate_time_series(num_rows=100)

        assert dataset.data is not None
        assert len(dataset.data) == 100
        assert "date" in dataset.data.columns
        assert "value" in dataset.data.columns
        assert dataset.metadata.dataset_type == DatasetType.TIME_SERIES

    def test_generate_time_series_with_trend(self):
        """測試生成帶趨勢的時間序列"""
        dataset = generate_time_series(
            num_rows=100,
            trend=TrendType.LINEAR_UP,
        )

        values = dataset.data["value"].values
        # 線性上升趨勢：後半段平均值應大於前半段
        assert np.mean(values[50:]) > np.mean(values[:50])

    def test_generate_time_series_with_seasonality(self):
        """測試生成帶季節性的時間序列"""
        dataset = generate_time_series(
            num_rows=100,
            seasonality=SeasonalityType.WEEKLY,
        )

        assert len(dataset.data) == 100
        assert dataset.metadata.dataset_type == DatasetType.TIME_SERIES

    def test_generate_categorical(self):
        """測試生成類別數據"""
        dataset = generate_categorical(num_rows=50, num_categories=5)

        assert len(dataset.data) == 50
        assert "category" in dataset.data.columns
        assert "value" in dataset.data.columns
        assert dataset.data["category"].nunique() <= 5
        assert dataset.metadata.dataset_type == DatasetType.CATEGORICAL

    def test_generate_correlation(self):
        """測試生成相關性數據"""
        dataset = generate_correlation(num_rows=100, correlation=0.8)

        assert len(dataset.data) == 100
        assert "x" in dataset.data.columns
        assert "y" in dataset.data.columns
        assert dataset.metadata.dataset_type == DatasetType.CORRELATION

        # 驗證相關性（允許一定誤差）
        corr = dataset.data["x"].corr(dataset.data["y"])
        assert 0.5 < corr < 1.0  # 應該是正相關

    def test_generate_proportion(self):
        """測試生成比例數據"""
        dataset = generate_proportion(num_categories=5)

        assert len(dataset.data) == 5
        assert "category" in dataset.data.columns
        assert "value" in dataset.data.columns
        assert dataset.metadata.dataset_type == DatasetType.PROPORTION

        # 驗證比例總和
        assert np.isclose(dataset.data["percentage"].sum(), 100.0)

    def test_generate_with_noise(self):
        """測試添加噪音"""
        config = SyntheticConfig(
            num_rows=100,
            noise=NoiseConfig(enabled=True, noise_level=0.1),
        )
        generator = SyntheticDataGenerator(config)
        dataset = generator.generate(DatasetType.TIME_SERIES)

        assert len(dataset.data) == 100

    def test_generate_with_outliers(self):
        """測試添加異常值"""
        config = SyntheticConfig(
            num_rows=100,
            outliers=OutlierConfig(enabled=True, outlier_ratio=0.1),
        )
        generator = SyntheticDataGenerator(config)
        dataset = generator.generate(DatasetType.TIME_SERIES)

        assert len(dataset.data) == 100
        assert dataset.metadata.has_outliers

    def test_generate_with_missing(self):
        """測試添加缺失值"""
        config = SyntheticConfig(
            num_rows=100,
            missing=MissingConfig(enabled=True, missing_ratio=0.1),
        )
        generator = SyntheticDataGenerator(config)
        dataset = generator.generate(DatasetType.CATEGORICAL)

        assert dataset.metadata.has_missing
        # 應該有一些缺失值
        assert dataset.data.isnull().any().any()


# ============================================================
# 數據預處理測試
# ============================================================
class TestDataPreprocessor:
    """測試數據預處理器"""

    @pytest.fixture
    def sample_data(self):
        """建立測試數據"""
        return pd.DataFrame(
            {
                "numeric1": [1.0, 2.0, np.nan, 4.0, 100.0],  # 有缺失值和異常值
                "numeric2": [10, 20, 30, 40, 50],
                "category": ["A", "B", "A", None, "B"],
            }
        )

    def test_handle_missing_mean(self, sample_data):
        """測試使用平均值填補缺失值"""
        config = PreprocessingConfig(imputation_method=ImputationMethod.MEAN)
        preprocessor = DataPreprocessor(config)
        result = preprocessor.fit_transform(sample_data)

        # 缺失值應該被填補
        assert not result["numeric1"].isnull().any()

    def test_handle_missing_median(self, sample_data):
        """測試使用中位數填補缺失值"""
        config = PreprocessingConfig(imputation_method=ImputationMethod.MEDIAN)
        preprocessor = DataPreprocessor(config)
        result = preprocessor.fit_transform(sample_data)

        assert not result["numeric1"].isnull().any()

    def test_handle_missing_drop(self, sample_data):
        """測試刪除缺失值"""
        config = PreprocessingConfig(imputation_method=ImputationMethod.DROP)
        preprocessor = DataPreprocessor(config)
        result = preprocessor.fit_transform(sample_data)

        assert not result.isnull().any().any()
        assert len(result) < len(sample_data)

    def test_handle_outliers_iqr(self, sample_data):
        """測試 IQR 異常值處理"""
        config = PreprocessingConfig(
            outlier_method=OutlierMethod.IQR,
            outlier_threshold=1.5,
        )
        preprocessor = DataPreprocessor(config)
        result = preprocessor.fit_transform(sample_data)

        # 100 應該被 clip
        assert result["numeric1"].max() < 100

    def test_scale_minmax(self, sample_data):
        """測試 MinMax 縮放"""
        config = PreprocessingConfig(
            scaling_method=ScalingMethod.MINMAX,
            imputation_method=ImputationMethod.MEAN,
        )
        preprocessor = DataPreprocessor(config)
        result = preprocessor.fit_transform(sample_data, columns=["numeric2"])

        # 應該在 [0, 1] 範圍內
        assert result["numeric2"].min() >= 0
        assert result["numeric2"].max() <= 1

    def test_scale_standard(self, sample_data):
        """測試標準化縮放"""
        config = PreprocessingConfig(
            scaling_method=ScalingMethod.STANDARD,
            imputation_method=ImputationMethod.MEAN,
        )
        preprocessor = DataPreprocessor(config)
        result = preprocessor.fit_transform(sample_data, columns=["numeric2"])

        # 平均值應接近 0，標準差接近 1
        assert np.isclose(result["numeric2"].mean(), 0, atol=0.1)
        assert np.isclose(result["numeric2"].std(), 1, atol=0.1)

    def test_remove_duplicates(self):
        """測試移除重複行"""
        data = pd.DataFrame(
            {
                "a": [1, 1, 2, 3],
                "b": [1, 1, 2, 3],
            }
        )
        config = PreprocessingConfig(remove_duplicates=True)
        preprocessor = DataPreprocessor(config)
        result = preprocessor.fit_transform(data)

        assert len(result) == 3

    def test_convenience_functions(self, sample_data):
        """測試便利函數"""
        # clean_data
        cleaned = clean_data(sample_data.copy(), drop_missing=False)
        assert not cleaned["numeric1"].isnull().any()

        # normalize_data
        normalized = normalize_data(sample_data[["numeric2"]].copy(), method="minmax")
        assert normalized["numeric2"].min() >= 0
        assert normalized["numeric2"].max() <= 1

        # fill_missing
        filled = fill_missing(sample_data.copy(), method="mean")
        assert not filled["numeric1"].isnull().any()

    def test_detect_outliers(self, sample_data):
        """測試異常值檢測"""
        outliers = detect_outliers(sample_data, method="iqr", columns=["numeric1"])

        # 100 應該被檢測為異常值
        assert outliers["numeric1"].iloc[4]  # index 4 是 100

    def test_get_data_summary(self, sample_data):
        """測試數據摘要"""
        summary = get_data_summary(sample_data)

        assert "shape" in summary
        assert "columns" in summary
        assert "missing_counts" in summary
        assert summary["shape"] == (5, 3)


# ============================================================
# 數據分割測試
# ============================================================
class TestDataSplitter:
    """測試數據分割器"""

    @pytest.fixture
    def sample_data(self):
        """建立測試數據"""
        return pd.DataFrame(
            {
                "feature": range(100),
                "label": ["A"] * 50 + ["B"] * 50,
                "group": [f"g{i // 10}" for i in range(100)],
            }
        )

    def test_random_split(self, sample_data):
        """測試隨機分割"""
        config = SplitConfig(
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            strategy=SplitStrategy.RANDOM,
            random_state=42,
        )
        splitter = DataSplitter(config)
        result = splitter.split(sample_data)

        assert len(result.train) == 70
        assert len(result.val) == 15
        assert len(result.test) == 15

    def test_sequential_split(self, sample_data):
        """測試順序分割"""
        config = SplitConfig(
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            strategy=SplitStrategy.SEQUENTIAL,
        )
        splitter = DataSplitter(config)
        result = splitter.split(sample_data)

        # 順序分割：訓練集應該包含較小的 feature 值
        assert result.train["feature"].max() < result.test["feature"].min()

    def test_stratified_split(self, sample_data):
        """測試分層分割"""
        config = SplitConfig(
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            strategy=SplitStrategy.STRATIFIED,
            stratify_column="label",
            random_state=42,
        )
        splitter = DataSplitter(config)
        result = splitter.split(sample_data)

        # 每個分割中的類別比例應該相近
        train_ratio = result.train["label"].value_counts(normalize=True)
        test_ratio = result.test["label"].value_counts(normalize=True)

        assert np.isclose(train_ratio["A"], 0.5, atol=0.1)
        assert np.isclose(test_ratio["A"], 0.5, atol=0.1)

    def test_group_split(self, sample_data):
        """測試群組分割"""
        config = SplitConfig(
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            strategy=SplitStrategy.GROUP,
            group_column="group",
            random_state=42,
        )
        splitter = DataSplitter(config)
        result = splitter.split(sample_data)

        # 同一群組的數據不應同時出現在訓練集和測試集
        train_groups = set(result.train["group"].unique())
        test_groups = set(result.test["group"].unique())

        assert train_groups.isdisjoint(test_groups)

    def test_convenience_functions(self, sample_data):
        """測試便利函數"""
        # train_test_split
        train, test = train_test_split(sample_data, test_ratio=0.2, random_state=42)
        assert len(train) == 80
        assert len(test) == 20

        # train_val_test_split
        train, val, test = train_val_test_split(
            sample_data,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            random_state=42,
        )
        assert len(train) == 70
        assert len(val) == 15
        assert len(test) == 15

        # stratified_split
        train, val, test = stratified_split(
            sample_data, stratify_column="label", random_state=42
        )
        assert len(train) + len(val) + len(test) == 100

        # time_series_split
        train, val, test = time_series_split(sample_data)
        assert len(train) + len(val) + len(test) == 100


class TestTimeSeriesSplitter:
    """測試時間序列分割器"""

    @pytest.fixture
    def sample_data(self):
        """建立測試數據"""
        return pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=100),
                "value": range(100),
            }
        )

    def test_time_series_cv(self, sample_data):
        """測試時間序列交叉驗證"""
        splitter = TimeSeriesSplitter(n_splits=5)
        splits = splitter.split(sample_data)

        assert len(splits) == 5

        # 每個分割中，訓練集的最後一個索引應該小於測試集的第一個索引
        for train_idx, test_idx in splits:
            assert train_idx.max() < test_idx.min()

    def test_expanding_window(self, sample_data):
        """測試擴展窗口分割"""
        splitter = TimeSeriesSplitter(test_size=10)
        splits = splitter.expanding_window_split(
            sample_data,
            initial_train_size=50,
            step_size=10,
        )

        assert len(splits) > 0

        # 訓練集應該逐漸擴大
        train_sizes = [len(train_idx) for train_idx, _ in splits]
        assert train_sizes == sorted(train_sizes)

    def test_sliding_window(self, sample_data):
        """測試滑動窗口分割"""
        splitter = TimeSeriesSplitter(test_size=10)
        splits = splitter.sliding_window_split(
            sample_data,
            window_size=30,
            step_size=10,
        )

        assert len(splits) > 0

        # 所有訓練集大小應該相同
        train_sizes = [len(train_idx) for train_idx, _ in splits]
        assert len(set(train_sizes)) == 1


# ============================================================
# Registry 測試
# ============================================================
class TestDatasetRegistry:
    """測試數據集 Registry"""

    def test_list_synthetic_datasets(self):
        """測試列出合成數據集"""
        registry = get_registry()
        datasets = registry.list()

        # 應該有預定義的合成數據集
        assert len(datasets) > 0
        assert "ts_linear_trend" in datasets
        assert "cat_5_categories" in datasets

    def test_get_synthetic_dataset(self):
        """測試取得合成數據集"""
        registry = get_registry()
        dataset = registry.get("ts_linear_trend")

        assert dataset.data is not None
        assert dataset.metadata.name == "ts_linear_trend"

    def test_search_datasets(self):
        """測試搜尋數據集"""
        registry = get_registry()
        results = registry.search("time")

        assert len(results) > 0

    def test_registry_stats(self):
        """測試 Registry 統計"""
        registry = get_registry()
        stats = registry.stats()

        assert "total_synthetic_configs" in stats
        assert "by_type" in stats
        assert stats["total_synthetic_configs"] > 0
