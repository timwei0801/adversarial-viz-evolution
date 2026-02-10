"""
HTP (Hard-to-Perceive) Dataset Loader

Loads charts from the HTP dataset as non-misleading (normal) samples,
providing negative examples for evaluating Blue Agent's false positive rate.

The HTP dataset contains 92,522 Plotly chart screenshots with their
configurations, but WITHOUT misleading labels — they are general-purpose
charts from real Plotly usage.
"""

import json
import tarfile
from typing import List, Optional

import pandas as pd
from loguru import logger

from .base import BenchmarkDataset, BenchmarkSample


class HTPDataset(BenchmarkDataset):
    """
    Loader for HTP charts as non-misleading baseline samples.

    Directory structure expected:
        root_dir/
        ├── origin_data.tsv    # chart configs (large: 4.7GB)
        ├── image.tar          # chart images (3.5GB tar)
        ├── image/             # extracted images (after tar -xf)
        └── README.md

    Since the TSV is very large, this loader reads only a configurable
    number of rows (n_samples) and supports chunked reading.

    Args:
        root_dir: Path to the HTP directory
        n_samples: Maximum number of samples to load
        image_extracted: Whether images have been extracted from tar
    """

    def __init__(
        self,
        root_dir: str,
        n_samples: int = 500,
        image_extracted: bool = False,
    ):
        super().__init__(root_dir, "HTP", split=None)
        self.n_samples = n_samples
        self.image_extracted = image_extracted

    def _load_samples(self) -> List[BenchmarkSample]:
        tsv_path = self.root_dir / "origin_data.tsv"

        if not tsv_path.exists():
            raise FileNotFoundError(f"HTP data not found: {tsv_path}")

        logger.info(f"Loading HTP dataset (n_samples={self.n_samples})...")

        # Read TSV in chunks since the file is very large (4.7GB)
        samples: List[BenchmarkSample] = []
        try:
            df = pd.read_csv(
                tsv_path,
                sep="\t",
                nrows=self.n_samples,
                on_bad_lines="skip",
            )
        except Exception as e:
            logger.error(f"Failed to read HTP TSV: {e}")
            return []

        image_dir = self.root_dir / "image"

        for idx, row in df.iterrows():
            fid = str(row.get("fid", f"unknown_{idx}"))

            # Parse chart type from layout JSON
            chart_type = self._extract_chart_type(row)

            # Image path
            image_path = image_dir / f"default_{fid}.png"
            if not self.image_extracted:
                image_path = None

            sample = BenchmarkSample(
                sample_id=f"htp_{fid}",
                image_path=image_path,
                is_misleading=False,  # HTP = normal charts (no misleading labels)
                misleader_types=[],
                chart_type=chart_type,
                source="HTP",
                metadata={
                    "fid": fid,
                    "has_chart_data": pd.notna(row.get("chart_data")),
                    "has_layout": pd.notna(row.get("layout")),
                    "has_table_data": pd.notna(row.get("table_data")),
                },
            )
            samples.append(sample)

        return samples

    def _extract_chart_type(self, row: pd.Series) -> Optional[str]:
        """Try to extract chart type from Plotly trace config."""
        chart_data_str = row.get("chart_data")
        if pd.isna(chart_data_str):
            return None
        try:
            traces = json.loads(str(chart_data_str))
            if isinstance(traces, list) and traces:
                return traces[0].get("type", "unknown")
            elif isinstance(traces, dict):
                return traces.get("type", "unknown")
        except (json.JSONDecodeError, TypeError):
            pass
        return None

    def extract_images(self, max_images: Optional[int] = None) -> int:
        """
        Extract images from tar file.

        Args:
            max_images: Maximum number of images to extract. None for all.

        Returns:
            Number of images extracted.
        """
        tar_path = self.root_dir / "image.tar"
        if not tar_path.exists():
            logger.error(f"image.tar not found at {tar_path}")
            return 0

        image_dir = self.root_dir / "image"
        image_dir.mkdir(exist_ok=True)

        count = 0
        with tarfile.open(tar_path, "r") as tar:
            for member in tar:
                if max_images and count >= max_images:
                    break
                if member.isfile() and member.name.endswith(".png"):
                    tar.extract(member, self.root_dir)
                    count += 1

        self.image_extracted = True
        logger.info(f"Extracted {count} images to {image_dir}")
        return count
