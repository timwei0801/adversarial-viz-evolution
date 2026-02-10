"""
Misleading ChartQA Benchmark Dataset Loader

Loads the Misleading ChartQA dataset (Chen et al., 2025) containing
305 samples across 20 misleading types with QA annotations.

Reference: https://github.com/CinderD/MisleadingChartQA
"""

import json
import os
from typing import List, Optional

from loguru import logger

from .base import BenchmarkDataset, BenchmarkSample, map_misleader_type


class MisleadingChartQADataset(BenchmarkDataset):
    """
    Loader for the Misleading ChartQA dataset.

    Directory structure expected:
        root_dir/
        ├── qa/
        │   ├── cherry_picking/
        │   │   ├── line_chart/
        │   │   │   └── cherry_picking_line_chart_2.json
        │   │   └── scatter_plot/
        │   └── ... (20 misleader type dirs)
        ├── figures/
        │   ├── cherry_picking/
        │   │   ├── line_chart/
        │   │   │   └── cherry_picking_line_chart_2.jpeg
        │   │   └── scatter_plot/
        │   └── ...
        ├── data/           # underlying CSV data
        └── README.md

    Args:
        root_dir: Path to the MisleadingChartQA directory
        misleader_filter: If set, only load specific misleader types
    """

    def __init__(
        self,
        root_dir: str,
        misleader_filter: Optional[List[str]] = None,
    ):
        super().__init__(root_dir, "MisleadingChartQA", split=None)
        self.misleader_filter = misleader_filter

    def _load_samples(self) -> List[BenchmarkSample]:
        qa_dir = self.root_dir / "qa"
        figures_dir = self.root_dir / "figures"

        if not qa_dir.exists():
            raise FileNotFoundError(f"ChartQA qa directory not found: {qa_dir}")

        samples: List[BenchmarkSample] = []

        for misleader_dir in sorted(os.listdir(qa_dir)):
            if misleader_dir.startswith("."):
                continue

            misleader_path = qa_dir / misleader_dir
            if not misleader_path.is_dir():
                continue

            # Apply filter
            if self.misleader_filter and misleader_dir not in self.misleader_filter:
                continue

            for chart_type_dir in sorted(os.listdir(misleader_path)):
                if chart_type_dir.startswith("."):
                    continue

                chart_type_path = misleader_path / chart_type_dir
                if not chart_type_path.is_dir():
                    continue

                for fname in sorted(os.listdir(chart_type_path)):
                    if not fname.endswith(".json"):
                        continue

                    json_path = chart_type_path / fname
                    try:
                        with open(json_path) as f:
                            qa_data = json.load(f)
                    except (json.JSONDecodeError, IOError) as e:
                        logger.warning(f"Failed to load {json_path}: {e}")
                        continue

                    # Map misleader type
                    raw_misleader = qa_data.get("misleader", misleader_dir)
                    mapped = map_misleader_type(raw_misleader)
                    if not mapped:
                        mapped = map_misleader_type(misleader_dir)

                    misleader_types = [mapped] if mapped else []
                    if not mapped:
                        logger.debug(
                            f"ChartQA: unmapped misleader '{raw_misleader}' "
                            f"/ dir '{misleader_dir}'"
                        )

                    # Resolve image path
                    stem = fname.replace(".json", "")
                    image_path = (
                        figures_dir / misleader_dir / chart_type_dir / f"{stem}.jpeg"
                    )

                    # Difficulty to severity mapping
                    difficulty = qa_data.get("difficulty", "Medium")
                    severity_map = {"Easy": 0.3, "Medium": 0.6, "Hard": 0.9}
                    severity = severity_map.get(difficulty, 0.6)

                    sample = BenchmarkSample(
                        sample_id=f"chartqa_{stem}",
                        image_path=image_path,
                        is_misleading=True,
                        misleader_types=misleader_types,
                        severity=severity,
                        explanation=qa_data.get("explanation"),
                        chart_type=chart_type_dir,
                        source=self.name,
                        metadata={
                            "question": qa_data.get("question"),
                            "options": qa_data.get("options"),
                            "correct_answer": qa_data.get("correctAnswer"),
                            "wrong_due_to_misleader": qa_data.get(
                                "wrongDueToMisleaderAnswer"
                            ),
                            "task": qa_data.get("task"),
                            "difficulty": difficulty,
                            "is_labelled": qa_data.get("ifLabelled"),
                            "raw_misleader": raw_misleader,
                        },
                    )
                    samples.append(sample)

        return samples
