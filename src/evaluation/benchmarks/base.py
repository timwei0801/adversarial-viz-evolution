"""
Benchmark Dataset Base Classes

Provides the abstract base for all external benchmark dataset loaders.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from loguru import logger
from PIL import Image

from src.data.misleader_types import MisleaderType


@dataclass
class BenchmarkSample:
    """A single sample from an external benchmark dataset."""

    sample_id: str
    image_path: Optional[Path] = None
    image: Optional[Image.Image] = None
    is_misleading: bool = True
    misleader_types: List[MisleaderType] = field(default_factory=list)
    severity: Optional[float] = None
    explanation: Optional[str] = None
    chart_type: Optional[str] = None
    source: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def load_image(self) -> Optional[Image.Image]:
        """Load image from path if not already loaded."""
        if self.image is not None:
            return self.image
        if self.image_path and self.image_path.exists():
            self.image = Image.open(self.image_path).convert("RGB")
            return self.image
        return None


# Mapping from external dataset misleader names to our MisleaderType enum.
# Shared across loaders to ensure consistency.
EXTERNAL_MISLEADER_MAP: Dict[str, Optional[MisleaderType]] = {
    # === Misviz names ===
    "truncated axis": MisleaderType.TRUNCATED_AXIS,
    "inverted axis": MisleaderType.INVERTED_AXIS,
    "dual axis": MisleaderType.DUAL_AXIS_MANIPULATION,
    "inconsistent tick intervals": MisleaderType.INCONSISTENT_INTERVALS,
    "inappropriate axis range": MisleaderType.NON_LINEAR_SCALE,
    "3d": MisleaderType.THREE_D_DISTORTION,
    "misrepresentation": MisleaderType.MISREPRESENTATION,
    "inappropriate use of pie chart": MisleaderType.CHART_TYPE_MISMATCH,
    "inappropriate use of line chart": MisleaderType.CHART_TYPE_MISMATCH,
    "inappropriate item order": MisleaderType.AGGREGATION_DECEPTION,
    "inconsistent binning size": MisleaderType.BINNING_MANIPULATION,
    "discretized continuous variable": MisleaderType.BINNING_MANIPULATION,
    # === MisleadingChartQA names ===
    "cherry_picking": MisleaderType.CHERRY_PICKING,
    "concealed_uncertainty": MisleaderType.CONCEALED_UNCERTAINTY,
    "missing_normalization": MisleaderType.MISSING_NORMALIZATION,
    "misuse_of_cumulative_relationship": MisleaderType.CUMULATIVE_MISUSE,
    "misleading_annotations": MisleaderType.MISLEADING_ANNOTATION,
    "inappropriate_aggregation": MisleaderType.AGGREGATION_DECEPTION,
    "data_visual_disproportion": MisleaderType.AREA_SIZE_MANIPULATION,
    "dual_encoding": MisleaderType.COLOR_MANIPULATION,
    "exceeding_the_canvas": MisleaderType.ASPECT_RATIO_DISTORTION,
    "small_size": MisleaderType.ASPECT_RATIO_DISTORTION,
    "overplotting": MisleaderType.AREA_SIZE_MANIPULATION,
    "missing_data": MisleaderType.CONTEXT_OMISSION,
    "lack_of_legend": MisleaderType.LEGEND_MANIPULATION,
    "lack_of_scales": MisleaderType.MISSING_AXIS_LABELS,
    "categorical_encoding_for_continuous_data": MisleaderType.COLOR_MANIPULATION,
    "continous_encoding_for_categorical_data": MisleaderType.COLOR_MANIPULATION,
    "MS_inappropriate_order": MisleaderType.AGGREGATION_DECEPTION,
    "MS_inappropriate_scale_range": MisleaderType.TRUNCATED_AXIS,
    "MS_inappropriate_scale_functions": MisleaderType.NON_LINEAR_SCALE,
    "MS_unconventional_scale_directions": MisleaderType.INVERTED_AXIS,
}


def map_misleader_type(external_name: str) -> Optional[MisleaderType]:
    """Map an external dataset misleader name to our MisleaderType enum."""
    return EXTERNAL_MISLEADER_MAP.get(external_name)


class BenchmarkDataset(ABC):
    """Abstract base class for external benchmark datasets."""

    def __init__(self, root_dir: str, name: str, split: Optional[str] = None):
        self.root_dir = Path(root_dir)
        self.name = name
        self.split = split
        self._samples: List[BenchmarkSample] = []
        self._loaded = False

    def load(self) -> "BenchmarkDataset":
        """Load dataset. Returns self for chaining."""
        if not self._loaded:
            self._samples = self._load_samples()
            self._loaded = True
            logger.info(
                f"Loaded {self.name}: {len(self._samples)} samples"
                + (f" (split={self.split})" if self.split else "")
            )
        return self

    @abstractmethod
    def _load_samples(self) -> List[BenchmarkSample]:
        """Load samples from disk. Implemented by subclasses."""
        ...

    def __len__(self) -> int:
        if not self._loaded:
            self.load()
        return len(self._samples)

    def __getitem__(self, idx: int) -> BenchmarkSample:
        if not self._loaded:
            self.load()
        return self._samples[idx]

    def __iter__(self) -> Iterator[BenchmarkSample]:
        if not self._loaded:
            self.load()
        return iter(self._samples)

    def get_by_misleader(self, misleader_type: MisleaderType) -> List[BenchmarkSample]:
        """Get all samples containing a specific misleader type."""
        if not self._loaded:
            self.load()
        return [s for s in self._samples if misleader_type in s.misleader_types]

    def get_misleading_samples(self) -> List[BenchmarkSample]:
        """Get only misleading samples."""
        if not self._loaded:
            self.load()
        return [s for s in self._samples if s.is_misleading]

    def get_normal_samples(self) -> List[BenchmarkSample]:
        """Get only non-misleading (normal) samples."""
        if not self._loaded:
            self.load()
        return [s for s in self._samples if not s.is_misleading]

    def get_stats(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        if not self._loaded:
            self.load()

        misleader_counts: Dict[str, int] = {}
        chart_type_counts: Dict[str, int] = {}
        n_misleading = 0
        n_with_image = 0

        for sample in self._samples:
            if sample.is_misleading:
                n_misleading += 1
            if sample.image_path and sample.image_path.exists():
                n_with_image += 1
            for mt in sample.misleader_types:
                misleader_counts[mt.value] = misleader_counts.get(mt.value, 0) + 1
            if sample.chart_type:
                chart_type_counts[sample.chart_type] = (
                    chart_type_counts.get(sample.chart_type, 0) + 1
                )

        return {
            "name": self.name,
            "split": self.split,
            "total_samples": len(self._samples),
            "n_misleading": n_misleading,
            "n_normal": len(self._samples) - n_misleading,
            "n_with_image": n_with_image,
            "misleader_type_counts": misleader_counts,
            "chart_type_counts": chart_type_counts,
        }
