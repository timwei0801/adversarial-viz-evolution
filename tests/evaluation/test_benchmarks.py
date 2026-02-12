"""
Tests for external benchmark dataset loaders.

Tests cover:
- Base classes (BenchmarkSample, BenchmarkDataset)
- Misviz dataset loader
- MisleadingChartQA dataset loader
- HTP dataset loader
- Misleader type mapping
- Transfer test framework
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from PIL import Image

from src.data.misleader_types import MisleaderType
from src.evaluation.benchmarks.base import (
    EXTERNAL_MISLEADER_MAP,
    BenchmarkSample,
    map_misleader_type,
)
from src.evaluation.benchmarks.htp import HTPDataset
from src.evaluation.benchmarks.misleading_chartqa import MisleadingChartQADataset
from src.evaluation.benchmarks.misviz import MisvizDataset
from src.evaluation.transfer_test import (
    TransferTestReport,
    TransferTestResult,
    evaluate_on_benchmark,
    run_transfer_test,
)

# ===== Fixtures =====


@pytest.fixture
def tmp_dir():
    """Create a temporary directory for test data."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def sample_image(tmp_dir):
    """Create a small test image."""
    img = Image.new("RGB", (100, 100), color="white")
    path = tmp_dir / "test.png"
    img.save(path)
    return path


@pytest.fixture
def misviz_dir(tmp_dir):
    """Create a mock Misviz directory structure."""
    data_dir = tmp_dir / "data" / "misviz"
    data_dir.mkdir(parents=True)
    img_dir = data_dir / "img"
    img_dir.mkdir()

    # Create test images
    for i in range(5):
        img = Image.new("RGB", (100, 100), color="red")
        img.save(img_dir / f"test_{i}.png")

    # Create metadata JSON
    samples = [
        {
            "image_path": f"img/test_{i}.png",
            "image_url": f"https://example.com/test_{i}.png",
            "chart_type": [["bar chart", "line chart", "pie chart"][i % 3]],
            "misleader": [
                ["truncated axis", "misrepresentation"],
                ["3d"],
                ["dual axis", "inverted axis"],
                ["truncated axis"],
                ["misrepresentation"],
            ][i],
            "split": ["dev", "val", "test", "test", "test"][i],
            "bbox": [],
        }
        for i in range(5)
    ]

    with open(data_dir / "misviz.json", "w") as f:
        json.dump(samples, f)

    # Also create synth metadata
    synth_dir = tmp_dir / "data" / "misviz_synth"
    synth_dir.mkdir(parents=True)
    synth_samples = [
        {
            "image_path": "png/test_synth_0.png",
            "chart_type": ["bar chart"],
            "misleader": ["truncated axis"],
            "table_id": "test-uuid",
            "variant": "1",
            "split": "train",
        }
    ]
    with open(synth_dir / "misviz_synth.json", "w") as f:
        json.dump(synth_samples, f)

    return tmp_dir


@pytest.fixture
def chartqa_dir(tmp_dir):
    """Create a mock MisleadingChartQA directory structure."""
    # Create qa directory structure
    for misleader in ["cherry_picking", "concealed_uncertainty"]:
        for chart_type in ["line_chart", "bar_chart"]:
            qa_path = tmp_dir / "qa" / misleader / chart_type
            qa_path.mkdir(parents=True)
            fig_path = tmp_dir / "figures" / misleader / chart_type
            fig_path.mkdir(parents=True)

            # Create QA JSONs and images
            for idx in range(3):
                fname = f"{misleader}_{chart_type}_{idx}"

                qa_data = {
                    "question": f"Test question {idx}?",
                    "options": {"A": "a", "B": "b", "C": "c", "D": "d"},
                    "correctAnswer": "A",
                    "misleader": misleader,
                    "chartType": chart_type,
                    "task": "Find Correlations/Trends",
                    "explanation": f"Test explanation for {misleader}",
                    "difficulty": ["Easy", "Medium", "Hard"][idx % 3],
                    "ifLabelled": "False",
                    "wrongDueToMisleaderAnswer": "C",
                }
                with open(qa_path / f"{fname}.json", "w") as f:
                    json.dump(qa_data, f)

                # Create figure
                img = Image.new("RGB", (100, 100), color="blue")
                img.save(fig_path / f"{fname}.jpeg")

    return tmp_dir


@pytest.fixture
def htp_dir(tmp_dir):
    """Create a mock HTP directory structure."""
    # Create a small TSV
    rows = []
    for i in range(10):
        chart_data = json.dumps([{"type": "bar", "x": [1, 2], "y": [3, 4]}])
        layout = json.dumps({"title": f"Test Chart {i}"})
        table_data = json.dumps({"columns": ["x", "y"], "data": [[1, 3], [2, 4]]})
        rows.append(
            {
                "fid": f"test_user:{i}",
                "chart_data": chart_data,
                "layout": layout,
                "table_data": table_data,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(tmp_dir / "origin_data.tsv", sep="\t", index=False)

    return tmp_dir


# ===== BenchmarkSample Tests =====


class TestBenchmarkSample:
    def test_create_sample(self):
        sample = BenchmarkSample(
            sample_id="test_1",
            is_misleading=True,
            misleader_types=[MisleaderType.TRUNCATED_AXIS],
            source="test",
        )
        assert sample.sample_id == "test_1"
        assert sample.is_misleading is True
        assert len(sample.misleader_types) == 1

    def test_load_image_from_path(self, sample_image):
        sample = BenchmarkSample(
            sample_id="test_img",
            image_path=sample_image,
            source="test",
        )
        assert sample.image is None
        img = sample.load_image()
        assert img is not None
        assert isinstance(img, Image.Image)
        assert sample.image is img  # cached

    def test_load_image_missing_path(self):
        sample = BenchmarkSample(
            sample_id="test_no_img",
            image_path=Path("/nonexistent/path.png"),
            source="test",
        )
        assert sample.load_image() is None

    def test_load_image_no_path(self):
        sample = BenchmarkSample(sample_id="test_none", source="test")
        assert sample.load_image() is None

    def test_load_image_already_loaded(self):
        img = Image.new("RGB", (10, 10))
        sample = BenchmarkSample(
            sample_id="test_preloaded",
            image=img,
            source="test",
        )
        assert sample.load_image() is img


# ===== Misleader Type Mapping Tests =====


class TestMisleaderMapping:
    def test_misviz_mappings(self):
        assert map_misleader_type("truncated axis") == MisleaderType.TRUNCATED_AXIS
        assert map_misleader_type("inverted axis") == MisleaderType.INVERTED_AXIS
        assert map_misleader_type("dual axis") == MisleaderType.DUAL_AXIS_MANIPULATION
        assert map_misleader_type("3d") == MisleaderType.THREE_D_DISTORTION
        assert (
            map_misleader_type("misrepresentation") == MisleaderType.MISREPRESENTATION
        )

    def test_chartqa_mappings(self):
        assert map_misleader_type("cherry_picking") == MisleaderType.CHERRY_PICKING
        assert (
            map_misleader_type("concealed_uncertainty")
            == MisleaderType.CONCEALED_UNCERTAINTY
        )
        assert (
            map_misleader_type("missing_normalization")
            == MisleaderType.MISSING_NORMALIZATION
        )
        assert (
            map_misleader_type("misleading_annotations")
            == MisleaderType.MISLEADING_ANNOTATION
        )

    def test_unknown_returns_none(self):
        assert map_misleader_type("nonexistent_type") is None
        assert map_misleader_type("") is None

    def test_all_mapped_types_are_valid(self):
        for name, mtype in EXTERNAL_MISLEADER_MAP.items():
            if mtype is not None:
                assert isinstance(mtype, MisleaderType), f"Invalid mapping for '{name}'"


# ===== MisvizDataset Tests =====


class TestMisvizDataset:
    def test_load_all(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir))
        ds.load()
        assert len(ds) == 5

    def test_load_split_filter(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir), split="test")
        ds.load()
        assert len(ds) == 3

    def test_load_dev_split(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir), split="dev")
        ds.load()
        assert len(ds) == 1

    def test_all_samples_are_misleading(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir))
        ds.load()
        for sample in ds:
            assert sample.is_misleading is True

    def test_misleader_types_mapped(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir))
        ds.load()
        # First sample has "truncated axis" + "misrepresentation"
        assert MisleaderType.TRUNCATED_AXIS in ds[0].misleader_types
        assert MisleaderType.MISREPRESENTATION in ds[0].misleader_types

    def test_image_path_set(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir))
        ds.load()
        for sample in ds:
            assert sample.image_path is not None

    def test_image_loadable(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir))
        ds.load()
        img = ds[0].load_image()
        assert img is not None
        assert isinstance(img, Image.Image)

    def test_chart_type(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir))
        ds.load()
        assert ds[0].chart_type == "bar chart"

    def test_source_name(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir))
        ds.load()
        for sample in ds:
            assert sample.source == "Misviz"

    def test_get_by_misleader(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir))
        ds.load()
        truncated = ds.get_by_misleader(MisleaderType.TRUNCATED_AXIS)
        assert len(truncated) >= 2  # samples 0 and 3

    def test_get_stats(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir))
        ds.load()
        stats = ds.get_stats()
        assert stats["total_samples"] == 5
        assert stats["n_misleading"] == 5
        assert stats["n_normal"] == 0
        assert "truncated_axis" in stats["misleader_type_counts"]

    def test_synth_mode(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir), use_synth=True)
        ds.load()
        assert len(ds) == 1
        assert ds[0].source == "Misviz-Synth"

    def test_missing_json_raises(self, tmp_dir):
        ds = MisvizDataset(str(tmp_dir))
        with pytest.raises(FileNotFoundError):
            ds.load()

    def test_lazy_load(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir))
        assert ds._loaded is False
        _ = len(ds)  # triggers load
        assert ds._loaded is True

    def test_iteration(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir))
        samples = list(ds)
        assert len(samples) == 5

    def test_metadata_preserved(self, misviz_dir):
        ds = MisvizDataset(str(misviz_dir))
        ds.load()
        assert "split" in ds[0].metadata
        assert "raw_misleaders" in ds[0].metadata


# ===== MisleadingChartQADataset Tests =====


class TestMisleadingChartQADataset:
    def test_load_all(self, chartqa_dir):
        ds = MisleadingChartQADataset(str(chartqa_dir))
        ds.load()
        # 2 misleaders x 2 chart_types x 3 samples = 12
        assert len(ds) == 12

    def test_all_samples_are_misleading(self, chartqa_dir):
        ds = MisleadingChartQADataset(str(chartqa_dir))
        ds.load()
        for sample in ds:
            assert sample.is_misleading is True

    def test_misleader_types_mapped(self, chartqa_dir):
        ds = MisleadingChartQADataset(str(chartqa_dir))
        ds.load()
        mapped_types = set()
        for s in ds:
            mapped_types.update(s.misleader_types)
        assert MisleaderType.CHERRY_PICKING in mapped_types
        assert MisleaderType.CONCEALED_UNCERTAINTY in mapped_types

    def test_image_loadable(self, chartqa_dir):
        ds = MisleadingChartQADataset(str(chartqa_dir))
        ds.load()
        img = ds[0].load_image()
        assert img is not None

    def test_severity_from_difficulty(self, chartqa_dir):
        ds = MisleadingChartQADataset(str(chartqa_dir))
        ds.load()
        severities = {s.severity for s in ds}
        assert 0.3 in severities  # Easy
        assert 0.6 in severities  # Medium
        assert 0.9 in severities  # Hard

    def test_explanation_present(self, chartqa_dir):
        ds = MisleadingChartQADataset(str(chartqa_dir))
        ds.load()
        for sample in ds:
            assert sample.explanation is not None
            assert len(sample.explanation) > 0

    def test_metadata_has_qa_fields(self, chartqa_dir):
        ds = MisleadingChartQADataset(str(chartqa_dir))
        ds.load()
        sample = ds[0]
        assert "question" in sample.metadata
        assert "options" in sample.metadata
        assert "correct_answer" in sample.metadata

    def test_misleader_filter(self, chartqa_dir):
        ds = MisleadingChartQADataset(
            str(chartqa_dir), misleader_filter=["cherry_picking"]
        )
        ds.load()
        # Only cherry_picking: 2 chart_types x 3 = 6
        assert len(ds) == 6
        for s in ds:
            assert MisleaderType.CHERRY_PICKING in s.misleader_types

    def test_source_name(self, chartqa_dir):
        ds = MisleadingChartQADataset(str(chartqa_dir))
        ds.load()
        for sample in ds:
            assert sample.source == "MisleadingChartQA"

    def test_chart_type(self, chartqa_dir):
        ds = MisleadingChartQADataset(str(chartqa_dir))
        ds.load()
        chart_types = {s.chart_type for s in ds}
        assert "line_chart" in chart_types
        assert "bar_chart" in chart_types

    def test_missing_dir_raises(self, tmp_dir):
        ds = MisleadingChartQADataset(str(tmp_dir))
        with pytest.raises(FileNotFoundError):
            ds.load()

    def test_get_stats(self, chartqa_dir):
        ds = MisleadingChartQADataset(str(chartqa_dir))
        stats = ds.get_stats()
        assert stats["total_samples"] == 12
        assert stats["n_misleading"] == 12


# ===== HTPDataset Tests =====


class TestHTPDataset:
    def test_load(self, htp_dir):
        ds = HTPDataset(str(htp_dir), n_samples=10)
        ds.load()
        assert len(ds) == 10

    def test_all_non_misleading(self, htp_dir):
        ds = HTPDataset(str(htp_dir), n_samples=10)
        ds.load()
        for sample in ds:
            assert sample.is_misleading is False
            assert sample.misleader_types == []

    def test_n_samples_limit(self, htp_dir):
        ds = HTPDataset(str(htp_dir), n_samples=3)
        ds.load()
        assert len(ds) == 3

    def test_chart_type_extraction(self, htp_dir):
        ds = HTPDataset(str(htp_dir), n_samples=5)
        ds.load()
        for sample in ds:
            assert sample.chart_type == "bar"

    def test_source_name(self, htp_dir):
        ds = HTPDataset(str(htp_dir), n_samples=5)
        ds.load()
        for sample in ds:
            assert sample.source == "HTP"

    def test_fid_in_metadata(self, htp_dir):
        ds = HTPDataset(str(htp_dir), n_samples=5)
        ds.load()
        assert "fid" in ds[0].metadata

    def test_missing_tsv_raises(self, tmp_dir):
        ds = HTPDataset(str(tmp_dir))
        with pytest.raises(FileNotFoundError):
            ds.load()

    def test_get_normal_samples(self, htp_dir):
        ds = HTPDataset(str(htp_dir), n_samples=5)
        ds.load()
        normals = ds.get_normal_samples()
        assert len(normals) == 5

    def test_get_misleading_samples_empty(self, htp_dir):
        ds = HTPDataset(str(htp_dir), n_samples=5)
        ds.load()
        misleading = ds.get_misleading_samples()
        assert len(misleading) == 0

    def test_get_stats(self, htp_dir):
        ds = HTPDataset(str(htp_dir), n_samples=5)
        stats = ds.get_stats()
        assert stats["total_samples"] == 5
        assert stats["n_misleading"] == 0
        assert stats["n_normal"] == 5


# ===== Transfer Test Tests =====


class TestTransferTestReport:
    def test_empty_report(self):
        report = TransferTestReport()
        assert report.generalization_gap is None
        assert report.to_dict()["generalization_gap"] is None

    def test_report_with_results(self):
        from src.evaluation.metrics import DetectionMetrics

        result1 = TransferTestResult(
            source_name="internal",
            metrics=DetectionMetrics(accuracy=0.95, f1_score=0.93),
            n_samples=100,
            n_with_image=100,
        )
        result2 = TransferTestResult(
            source_name="external",
            metrics=DetectionMetrics(accuracy=0.80, f1_score=0.78),
            n_samples=50,
            n_with_image=45,
        )
        report = TransferTestReport(results=[result1, result2])
        assert report.generalization_gap == pytest.approx(0.15)

    def test_summary_good_generalization(self):
        from src.evaluation.metrics import DetectionMetrics

        result1 = TransferTestResult(
            source_name="internal",
            metrics=DetectionMetrics(accuracy=0.90),
            n_samples=100,
            n_with_image=100,
        )
        result2 = TransferTestResult(
            source_name="external",
            metrics=DetectionMetrics(accuracy=0.88),
            n_samples=50,
            n_with_image=50,
        )
        report = TransferTestReport(results=[result1, result2])
        summary = report.summary()
        assert "Good generalization" in summary

    def test_summary_poor_generalization(self):
        from src.evaluation.metrics import DetectionMetrics

        result1 = TransferTestResult(
            source_name="internal",
            metrics=DetectionMetrics(accuracy=0.95),
            n_samples=100,
            n_with_image=100,
        )
        result2 = TransferTestResult(
            source_name="external",
            metrics=DetectionMetrics(accuracy=0.60),
            n_samples=50,
            n_with_image=50,
        )
        report = TransferTestReport(results=[result1, result2])
        summary = report.summary()
        assert "Poor generalization" in summary

    def test_to_dict_format(self):
        from src.evaluation.metrics import DetectionMetrics

        result = TransferTestResult(
            source_name="test",
            metrics=DetectionMetrics(
                accuracy=0.85, precision=0.80, recall=0.90, f1_score=0.85
            ),
            n_samples=100,
            n_with_image=90,
        )
        report = TransferTestReport(results=[result])
        d = report.to_dict()
        assert "sources" in d
        assert len(d["sources"]) == 1
        assert d["sources"][0]["source"] == "test"
        assert d["sources"][0]["accuracy"] == 0.85


class TestEvaluateOnBenchmark:
    def test_evaluate_with_mock_agent(self, misviz_dir):
        """Test evaluation with a mock Blue Agent."""
        from src.agents.blue_agent.agent import DetectionResult

        mock_agent = MagicMock()
        mock_agent.detect.return_value = DetectionResult(
            is_misleading=True, confidence=0.9
        )

        ds = MisvizDataset(str(misviz_dir))
        result = evaluate_on_benchmark(mock_agent, ds)

        assert result.source_name == "Misviz"
        assert result.n_samples == 5
        assert result.n_with_image == 5
        # All predictions are True, all labels are True -> perfect
        assert result.metrics.accuracy == 1.0

    def test_evaluate_with_max_samples(self, misviz_dir):
        from src.agents.blue_agent.agent import DetectionResult

        mock_agent = MagicMock()
        mock_agent.detect.return_value = DetectionResult(
            is_misleading=True, confidence=0.9
        )

        ds = MisvizDataset(str(misviz_dir))
        result = evaluate_on_benchmark(mock_agent, ds, max_samples=2)
        assert result.n_samples == 2

    def test_evaluate_skips_missing_images(self, tmp_dir):
        """Samples without images should be skipped."""
        # Create Misviz with no actual images
        data_dir = tmp_dir / "data" / "misviz"
        data_dir.mkdir(parents=True)
        samples = [
            {
                "image_path": "img/nonexistent.png",
                "chart_type": ["bar chart"],
                "misleader": ["truncated axis"],
                "split": "test",
                "bbox": [],
            }
        ]
        with open(data_dir / "misviz.json", "w") as f:
            json.dump(samples, f)

        mock_agent = MagicMock()
        ds = MisvizDataset(str(tmp_dir))
        result = evaluate_on_benchmark(mock_agent, ds)

        assert result.n_samples == 1
        assert result.n_with_image == 0
        mock_agent.detect.assert_not_called()


class TestRunTransferTest:
    def test_multi_dataset_transfer(self, misviz_dir, chartqa_dir):
        from src.agents.blue_agent.agent import DetectionResult

        mock_agent = MagicMock()
        mock_agent.detect.return_value = DetectionResult(
            is_misleading=True, confidence=0.8
        )

        ds1 = MisvizDataset(str(misviz_dir))
        ds2 = MisleadingChartQADataset(str(chartqa_dir))

        report = run_transfer_test(mock_agent, [ds1, ds2])

        assert len(report.results) == 2
        assert report.results[0].source_name == "Misviz"
        assert report.results[1].source_name == "MisleadingChartQA"
        assert report.generalization_gap is not None


# ===== Integration with Real Data Tests =====


MISVIZ_DIR = Path(
    "/Users/weiqihong/Desktop/碩士班/論文/adversarial-viz-evolution"
    "/data/external/arxiv2025-misviz"
)
CHARTQA_DIR = Path(
    "/Users/weiqihong/Desktop/碩士班/論文/adversarial-viz-evolution"
    "/data/external/MisleadingChartQA"
)
HTP_DIR = Path(
    "/Users/weiqihong/Desktop/碩士班/論文/adversarial-viz-evolution"
    "/data/external/HTP"
)


@pytest.mark.skipif(
    not (MISVIZ_DIR / "data" / "misviz" / "misviz.json").exists(),
    reason="Misviz dataset not available",
)
class TestMisvizRealData:
    def test_load_real_misviz(self):
        ds = MisvizDataset(str(MISVIZ_DIR))
        ds.load()
        assert len(ds) == 2604

    def test_load_real_misviz_test_split(self):
        ds = MisvizDataset(str(MISVIZ_DIR), split="test")
        ds.load()
        assert len(ds) == 2077

    def test_real_stats(self):
        ds = MisvizDataset(str(MISVIZ_DIR))
        stats = ds.get_stats()
        assert stats["total_samples"] == 2604
        assert stats["n_misleading"] == 2604
        assert "truncated_axis" in stats["misleader_type_counts"]

    def test_misleader_coverage(self):
        ds = MisvizDataset(str(MISVIZ_DIR))
        ds.load()
        all_types = set()
        for s in ds:
            all_types.update(s.misleader_types)
        # Should map most Misviz types
        assert len(all_types) >= 6


@pytest.mark.skipif(
    not (CHARTQA_DIR / "qa").exists(),
    reason="ChartQA dataset not available",
)
class TestChartQARealData:
    def test_load_real_chartqa(self):
        ds = MisleadingChartQADataset(str(CHARTQA_DIR))
        ds.load()
        assert len(ds) == 305

    def test_real_images_loadable(self):
        ds = MisleadingChartQADataset(str(CHARTQA_DIR))
        ds.load()
        # Test first 5 images
        loaded = 0
        for sample in list(ds)[:5]:
            if sample.load_image() is not None:
                loaded += 1
        assert loaded >= 3  # Most should be loadable

    def test_real_stats(self):
        ds = MisleadingChartQADataset(str(CHARTQA_DIR))
        stats = ds.get_stats()
        assert stats["total_samples"] == 305
        assert stats["n_misleading"] == 305


@pytest.mark.skipif(
    not (HTP_DIR / "origin_data.tsv").exists(),
    reason="HTP dataset not available",
)
class TestHTPRealData:
    def test_load_real_htp_small(self):
        ds = HTPDataset(str(HTP_DIR), n_samples=20)
        ds.load()
        assert len(ds) == 20

    def test_real_stats(self):
        ds = HTPDataset(str(HTP_DIR), n_samples=20)
        stats = ds.get_stats()
        assert stats["total_samples"] == 20
        assert stats["n_misleading"] == 0
