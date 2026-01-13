"""Tests for Misleading Dataset Generator (Issue #7)

Tests the dataset generation, storage, and analysis functionality.
"""

import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.data.chart_config import ChartType
from src.data.dataset_generator import (
    ChartConfigGenerator,
    DatasetStatistics,
    GenerationConfig,
    MisleadingChartSample,
    MisleadingDataset,
    MisleadingDatasetGenerator,
    SampleMetadata,
    generate_misleading_dataset,
)
from src.data.dataset_statistics import (
    DatasetAnalyzer,
    DatasetSplitter,
    analyze_dataset,
    split_dataset,
)
from src.data.dataset_storage import DatasetStorage

# ========== Test SampleMetadata ==========


class TestSampleMetadata:
    """Tests for SampleMetadata dataclass."""

    def test_creation(self):
        """Test basic creation."""
        metadata = SampleMetadata(
            generated_at="2025-01-13T10:00:00",
            generator_version="1.0.0",
            seed=42,
        )
        assert metadata.generated_at == "2025-01-13T10:00:00"
        assert metadata.generator_version == "1.0.0"
        assert metadata.seed == 42


# ========== Test MisleadingChartSample ==========


class TestMisleadingChartSample:
    """Tests for MisleadingChartSample dataclass."""

    @pytest.fixture
    def sample_data(self):
        """Create sample test data."""
        return {
            "id": "chart_00001_abc12345",
            "original_config": {"chart_type": "bar", "title": "Test"},
            "misleading_config": {"chart_type": "bar", "title": "Misleading Test"},
            "data": {"category": ["A", "B"], "value": [10, 20]},
            "misleader_types": ["truncated_axis"],
            "severity": 0.7,
            "manipulation_details": {"truncation_ratio": 0.5},
            "metadata": {
                "generated_at": "2025-01-13T10:00:00",
                "generator_version": "1.0.0",
                "seed": 42,
                "generation_params": {},
            },
        }

    def test_from_dict(self, sample_data):
        """Test creating sample from dictionary."""
        sample = MisleadingChartSample.from_dict(sample_data)

        assert sample.id == "chart_00001_abc12345"
        assert sample.severity == 0.7
        assert "truncated_axis" in sample.misleader_types
        assert sample.metadata.seed == 42

    def test_to_dict(self, sample_data):
        """Test converting sample to dictionary."""
        sample = MisleadingChartSample.from_dict(sample_data)
        result = sample.to_dict()

        assert result["id"] == sample_data["id"]
        assert result["severity"] == sample_data["severity"]
        assert result["misleader_types"] == sample_data["misleader_types"]

    def test_roundtrip(self, sample_data):
        """Test from_dict -> to_dict roundtrip."""
        sample = MisleadingChartSample.from_dict(sample_data)
        result = sample.to_dict()
        sample2 = MisleadingChartSample.from_dict(result)

        assert sample.id == sample2.id
        assert sample.severity == sample2.severity


# ========== Test GenerationConfig ==========


class TestGenerationConfig:
    """Tests for GenerationConfig dataclass."""

    def test_default_config(self):
        """Test default configuration."""
        config = GenerationConfig()

        assert config.num_samples == 1000
        assert config.seed == 42
        assert config.severity_range == (0.1, 0.9)

    def test_custom_config(self):
        """Test custom configuration."""
        config = GenerationConfig(
            num_samples=500,
            seed=123,
            severity_range=(0.2, 0.8),
            use_curriculum=True,
        )

        assert config.num_samples == 500
        assert config.seed == 123
        assert config.use_curriculum is True

    def test_invalid_severity_range(self):
        """Test that invalid severity range raises error."""
        with pytest.raises(ValueError):
            GenerationConfig(severity_range=(0.9, 0.1))

    def test_invalid_num_samples(self):
        """Test that invalid num_samples raises error."""
        with pytest.raises(ValueError):
            GenerationConfig(num_samples=0)


# ========== Test ChartConfigGenerator ==========


class TestChartConfigGenerator:
    """Tests for ChartConfigGenerator."""

    def test_generate_config_and_data(self):
        """Test generating chart config and data."""
        generator = ChartConfigGenerator(seed=42)
        config, data = generator.generate_config_and_data(
            chart_type=ChartType.BAR,
            num_rows=30,
        )

        assert config.chart_type == ChartType.BAR.value  # 比較字串
        assert isinstance(data, pd.DataFrame)
        assert len(data) > 0

    def test_generate_different_chart_types(self):
        """Test generating different chart types."""
        generator = ChartConfigGenerator(seed=42)

        for chart_type in [ChartType.BAR, ChartType.LINE, ChartType.PIE]:
            config, data = generator.generate_config_and_data(
                chart_type=chart_type,
                num_rows=20,
            )
            assert config.chart_type == chart_type.value  # 比較字串

    def test_random_chart_type_selection(self):
        """Test random chart type selection."""
        generator = ChartConfigGenerator(seed=42)
        config, data = generator.generate_config_and_data(num_rows=20)

        # chart_type 是字串，需要轉換比較
        supported_values = [
            ct.value for ct in ChartConfigGenerator.SUPPORTED_CHART_TYPES
        ]
        assert config.chart_type in supported_values


# ========== Test MisleadingDatasetGenerator ==========


class TestMisleadingDatasetGenerator:
    """Tests for MisleadingDatasetGenerator."""

    def test_initialization(self):
        """Test generator initialization."""
        config = GenerationConfig(num_samples=10, seed=42)
        generator = MisleadingDatasetGenerator(config)

        assert generator.config.num_samples == 10

    def test_generate_small_dataset(self):
        """Test generating a small dataset."""
        config = GenerationConfig(num_samples=5, seed=42)
        generator = MisleadingDatasetGenerator(config)
        dataset = generator.generate()

        assert len(dataset) == 5
        assert isinstance(dataset, MisleadingDataset)

    def test_dataset_sample_structure(self):
        """Test structure of generated samples."""
        config = GenerationConfig(num_samples=3, seed=42)
        generator = MisleadingDatasetGenerator(config)
        dataset = generator.generate()

        for sample in dataset.samples:
            assert sample.id is not None
            assert 0.0 <= sample.severity <= 1.0
            assert len(sample.misleader_types) > 0
            assert isinstance(sample.original_config, dict)
            assert isinstance(sample.misleading_config, dict)

    def test_severity_range(self):
        """Test that severity is within range."""
        config = GenerationConfig(
            num_samples=10,
            seed=42,
            severity_range=(0.3, 0.7),
        )
        generator = MisleadingDatasetGenerator(config)
        dataset = generator.generate()

        for sample in dataset.samples:
            assert 0.3 <= sample.severity <= 0.7

    def test_progress_callback(self):
        """Test progress callback."""
        progress_values = []

        def callback(current, total):
            progress_values.append((current, total))

        config = GenerationConfig(num_samples=5, seed=42)
        generator = MisleadingDatasetGenerator(config)
        generator.generate(progress_callback=callback)

        assert len(progress_values) == 5
        assert progress_values[-1] == (5, 5)


# ========== Test DatasetStatistics ==========


class TestDatasetStatistics:
    """Tests for DatasetStatistics."""

    def test_to_dict(self):
        """Test converting statistics to dictionary."""
        stats = DatasetStatistics(
            total_samples=100,
            chart_type_distribution={"bar": 50, "line": 50},
            misleader_type_distribution={"truncated_axis": 100},
            severity_distribution={"0.0-0.1": 10, "0.1-0.2": 90},
            avg_severity=0.5,
            misleader_cooccurrence={},
            curriculum_level_distribution={0: 100},
        )

        result = stats.to_dict()
        assert result["total_samples"] == 100
        assert result["avg_severity"] == 0.5


# ========== Test DatasetAnalyzer ==========


class TestDatasetAnalyzer:
    """Tests for DatasetAnalyzer."""

    @pytest.fixture
    def small_dataset(self):
        """Create a small test dataset."""
        config = GenerationConfig(num_samples=10, seed=42)
        generator = MisleadingDatasetGenerator(config)
        return generator.generate()

    def test_analyze(self, small_dataset):
        """Test dataset analysis."""
        analyzer = DatasetAnalyzer(small_dataset)
        stats = analyzer.analyze()

        assert stats.total_samples == 10
        assert stats.avg_severity > 0
        assert len(stats.chart_type_distribution) > 0

    def test_get_summary(self, small_dataset):
        """Test getting summary report."""
        analyzer = DatasetAnalyzer(small_dataset)
        summary = analyzer.get_summary()

        assert "Total Samples" in summary
        assert "Chart Type Distribution" in summary

    def test_check_balance(self, small_dataset):
        """Test balance checking."""
        analyzer = DatasetAnalyzer(small_dataset)
        analyzer.analyze()
        result = analyzer.check_balance()

        assert "is_balanced" in result
        assert "issues" in result

    def test_get_samples_by_severity(self, small_dataset):
        """Test filtering by severity."""
        analyzer = DatasetAnalyzer(small_dataset)
        samples = analyzer.get_samples_by_severity(min_severity=0.5)

        for sample in samples:
            assert sample.severity >= 0.5


# ========== Test DatasetSplitter ==========


class TestDatasetSplitter:
    """Tests for DatasetSplitter."""

    @pytest.fixture
    def dataset(self):
        """Create test dataset."""
        config = GenerationConfig(num_samples=20, seed=42)
        generator = MisleadingDatasetGenerator(config)
        return generator.generate()

    def test_random_split(self, dataset):
        """Test random splitting."""
        splitter = DatasetSplitter(
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
        )
        result = splitter.split(dataset)

        assert result.is_split
        assert len(result.train_indices) > 0
        assert len(result.val_indices) > 0
        assert len(result.test_indices) > 0

        # Check no overlap
        all_indices = (
            set(result.train_indices)
            | set(result.val_indices)
            | set(result.test_indices)
        )
        assert len(all_indices) == len(dataset)

    def test_stratified_split(self, dataset):
        """Test stratified splitting."""
        splitter = DatasetSplitter(
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
            stratify_by="severity",
        )
        result = splitter.split(dataset)

        assert result.is_split

    def test_invalid_ratios(self):
        """Test that invalid ratios raise error."""
        with pytest.raises(ValueError):
            DatasetSplitter(train_ratio=0.5, val_ratio=0.5, test_ratio=0.5)

    def test_get_split(self, dataset):
        """Test getting split samples."""
        splitter = DatasetSplitter(seed=42)
        result = splitter.split(dataset)

        train_samples = result.get_split("train")
        assert len(train_samples) == len(result.train_indices)


# ========== Test DatasetStorage ==========


class TestDatasetStorage:
    """Tests for DatasetStorage."""

    @pytest.fixture
    def dataset(self):
        """Create test dataset."""
        config = GenerationConfig(num_samples=5, seed=42)
        generator = MisleadingDatasetGenerator(config)
        return generator.generate()

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir

    def test_save_and_load_json(self, dataset, temp_dir):
        """Test saving and loading in JSON format."""
        storage = DatasetStorage(temp_dir)
        storage.save(dataset, "test_dataset", format="json")

        loaded = storage.load("test_dataset")
        assert len(loaded) == len(dataset)
        assert loaded.samples[0].id == dataset.samples[0].id

    def test_save_and_load_parquet(self, dataset, temp_dir):
        """Test saving and loading in Parquet format."""
        pytest.importorskip("pyarrow")  # Skip if pyarrow not installed
        storage = DatasetStorage(temp_dir)
        storage.save(dataset, "test_parquet", format="parquet")

        loaded = storage.load("test_parquet")
        assert len(loaded) == len(dataset)

    def test_list_datasets(self, dataset, temp_dir):
        """Test listing datasets."""
        storage = DatasetStorage(temp_dir)
        storage.save(dataset, "dataset1", format="json")
        storage.save(dataset, "dataset2", format="json")

        datasets = storage.list_datasets()
        names = [d["name"] for d in datasets]
        assert "dataset1" in names
        assert "dataset2" in names

    def test_delete_dataset(self, dataset, temp_dir):
        """Test deleting dataset."""
        storage = DatasetStorage(temp_dir)
        storage.save(dataset, "to_delete", format="json")

        assert storage.delete("to_delete")
        assert not Path(temp_dir, "to_delete").exists()

    def test_export_to_single_file(self, dataset, temp_dir):
        """Test exporting to single file."""
        storage = DatasetStorage(temp_dir)
        storage.save(dataset, "export_test", format="json")

        output_path = Path(temp_dir) / "exported.json"
        storage.export_to_single_file("export_test", output_path, format="json")

        assert output_path.exists()
        with open(output_path) as f:
            data = json.load(f)
        assert data["num_samples"] == len(dataset)

    def test_save_with_splits(self, dataset, temp_dir):
        """Test saving dataset with splits."""
        splitter = DatasetSplitter(seed=42)
        splitter.split(dataset)

        storage = DatasetStorage(temp_dir)
        storage.save(dataset, "split_dataset", format="json")

        loaded = storage.load("split_dataset")
        assert loaded.is_split
        assert len(loaded.train_indices) > 0

    def test_overwrite_protection(self, dataset, temp_dir):
        """Test overwrite protection."""
        storage = DatasetStorage(temp_dir)
        storage.save(dataset, "protected", format="json")

        with pytest.raises(FileExistsError):
            storage.save(dataset, "protected", format="json")

    def test_overwrite_allowed(self, dataset, temp_dir):
        """Test overwrite when allowed."""
        storage = DatasetStorage(temp_dir)
        storage.save(dataset, "overwritable", format="json")
        storage.save(dataset, "overwritable", format="json", overwrite=True)

        # Should not raise


# ========== Test Convenience Functions ==========


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_generate_misleading_dataset(self):
        """Test convenience function for generation."""
        dataset = generate_misleading_dataset(num_samples=5, seed=42)

        assert len(dataset) == 5
        assert isinstance(dataset, MisleadingDataset)

    def test_analyze_dataset_function(self):
        """Test convenience function for analysis."""
        dataset = generate_misleading_dataset(num_samples=10, seed=42)
        stats = analyze_dataset(dataset)

        assert stats.total_samples == 10

    def test_split_dataset_function(self):
        """Test convenience function for splitting."""
        dataset = generate_misleading_dataset(num_samples=20, seed=42)
        result = split_dataset(dataset, seed=42)

        assert result.is_split


# ========== Integration Tests ==========


class TestIntegration:
    """Integration tests for the full pipeline."""

    def test_full_pipeline(self):
        """Test the complete generation -> analyze -> split -> save -> load pipeline."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Generate
            dataset = generate_misleading_dataset(num_samples=10, seed=42)
            assert len(dataset) == 10

            # Analyze
            stats = analyze_dataset(dataset)
            assert stats.total_samples == 10

            # Split
            dataset = split_dataset(dataset, seed=42)
            assert dataset.is_split

            # Save
            storage = DatasetStorage(tmpdir)
            storage.save(dataset, "pipeline_test", format="json")

            # Load
            loaded = storage.load("pipeline_test")
            assert len(loaded) == 10
            assert loaded.is_split
            assert loaded.statistics is not None

    def test_curriculum_learning_generation(self):
        """Test curriculum-based generation."""
        config = GenerationConfig(
            num_samples=10,
            seed=42,
            use_curriculum=True,
            curriculum_level=3,
        )
        generator = MisleadingDatasetGenerator(config)
        dataset = generator.generate()

        assert len(dataset) == 10
