"""
Misviz Benchmark Dataset Loader

Loads the Misviz dataset (Tonglet et al., 2025) containing
2,604 real-world misleading chart images with multi-label annotations.

Reference: https://github.com/UKPLab/arxiv2025-misviz
"""

import json
from typing import List, Optional

from loguru import logger

from .base import BenchmarkDataset, BenchmarkSample, map_misleader_type


class MisvizDataset(BenchmarkDataset):
    """
    Loader for the Misviz real-world misleading chart dataset.

    Directory structure expected:
        root_dir/
        ├── data/
        │   ├── misviz/
        │   │   ├── misviz.json        # metadata
        │   │   └── img/               # downloaded images (optional)
        │   └── misviz_synth/
        │       └── misviz_synth.json   # synthetic metadata
        └── README.md

    Args:
        root_dir: Path to the arxiv2025-misviz directory
        split: One of "dev", "val", "test", or None for all
        use_synth: If True, load synthetic dataset instead
    """

    def __init__(
        self,
        root_dir: str,
        split: Optional[str] = None,
        use_synth: bool = False,
    ):
        name = "Misviz-Synth" if use_synth else "Misviz"
        super().__init__(root_dir, name, split)
        self.use_synth = use_synth

    def _load_samples(self) -> List[BenchmarkSample]:
        if self.use_synth:
            json_path = self.root_dir / "data" / "misviz_synth" / "misviz_synth.json"
        else:
            json_path = self.root_dir / "data" / "misviz" / "misviz.json"

        if not json_path.exists():
            raise FileNotFoundError(f"Misviz metadata not found: {json_path}")

        with open(json_path) as f:
            raw_data = json.load(f)

        samples: List[BenchmarkSample] = []

        for idx, item in enumerate(raw_data):
            # Filter by split if specified
            item_split = item.get("split")
            if self.split and item_split != self.split:
                continue

            # Map misleader types
            misleader_types = []
            raw_misleaders = item.get("misleader", [])
            unmapped = []
            for m in raw_misleaders:
                mapped = map_misleader_type(m)
                if mapped:
                    misleader_types.append(mapped)
                else:
                    unmapped.append(m)

            if unmapped:
                logger.debug(
                    f"Misviz sample {idx}: unmapped misleader types: {unmapped}"
                )

            # Resolve image path
            rel_image_path = item.get("image_path", "")
            if self.use_synth:
                image_path = self.root_dir / "data" / "misviz_synth" / rel_image_path
            else:
                image_path = self.root_dir / "data" / "misviz" / rel_image_path

            # Chart type normalization
            chart_types = item.get("chart_type", [])
            chart_type = chart_types[0] if chart_types else None

            sample = BenchmarkSample(
                sample_id=f"misviz_{idx}",
                image_path=image_path,
                # A chart is misleading iff it carries >=1 misleader annotation.
                # Misviz(-synth) ships ~30% normal charts with an empty
                # ``misleader`` list; the old hard-coded ``True`` mislabelled
                # every negative as positive, making FPR/BalAcc uncomputable.
                # Use the RAW annotation list (not the post-map list) so a
                # misleading chart whose type happens to be unmapped is never
                # silently relabelled "normal". On Misviz real+synth test all
                # annotation strings map, so this equals len(misleader_types)>0.
                is_misleading=len(raw_misleaders) > 0,
                misleader_types=misleader_types,
                chart_type=chart_type,
                source=self.name,
                metadata={
                    "split": item_split,
                    "raw_misleaders": raw_misleaders,
                    "image_url": item.get("image_url"),
                    "wayback_image_url": item.get("wayback_image_url"),
                    "bbox": item.get("bbox", []),
                },
            )
            samples.append(sample)

        return samples
