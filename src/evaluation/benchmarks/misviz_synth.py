"""Misviz-synth benchmark loader (Tonglet et al. 2025, arXiv:2508.21675).

The Misviz-synth corpus contains 57,665 matplotlib-rendered chart images
with 12-class multi-label misleader annotations. We use the ``test`` split
(n=2343: 850 valid + 1493 misleading) as the W1 OOD evaluation benchmark.

Critical alignment with this project's Red Agent training:
- Misviz-synth renders with matplotlib → same renderer as Red attacks
  (no P3 renderer-shift confound at the benchmark level).
- This project's Red training is fully self-contained synthetic data
  (no Statista, no WikiTableQuestions); LOW leakage risk verdict from
  W1.0 check 2026-05-22. See docs/analysis/2026-05-22-w1-0-leakage-check.md.

Mapping from Misviz's 12 strings to our MisleaderType enum is centralised
in src/evaluation/benchmarks/base.py::EXTERNAL_MISLEADER_MAP (shared with
the MisleadingChartQA loader).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from loguru import logger

from .base import BenchmarkDataset, BenchmarkSample, map_misleader_type


# Misviz mapping confidence — for thesis-quality per-type reporting. Mapping
# itself lives in base.EXTERNAL_MISLEADER_MAP; this dict only annotates the
# semantic match strength so we can disclose it in the W1 report.
MISVIZ_MAPPING_CONFIDENCE = {
    "truncated axis": "HIGH",
    "inverted axis": "HIGH",
    "dual axis": "HIGH",
    "3d": "HIGH",
    "inconsistent tick intervals": "HIGH",
    "inconsistent binning size": "HIGH",
    "misrepresentation": "HIGH",
    "discretized continuous variable": "MEDIUM",  # mapped → BINNING_MANIPULATION
    "inappropriate use of line chart": "MEDIUM",  # → CHART_TYPE_MISMATCH
    "inappropriate use of pie chart": "MEDIUM",   # → CHART_TYPE_MISMATCH
    "inappropriate axis range": "MEDIUM",         # → NON_LINEAR_SCALE
    "inappropriate item order": "LOW",            # → AGGREGATION_DECEPTION
}


class MisvizSynthDataset(BenchmarkDataset):
    """Loader for the Misviz-synth dataset (matplotlib synthetic charts).

    Directory layout expected:
        root_dir/
        ├── arxiv2025-misviz/                          # cloned github repo
        │   └── data/misviz_synth/misviz_synth.json    # manifest (~38 MB)
        └── extracted/                                  # 7z-extracted images
            ├── png/                                    # all chart .png files
            ├── data_tables/
            ├── axis_data/
            └── code_snippets/

    Args:
        root_dir: Path to data/external/Misviz/ directory.
        split:    Which split to load ("test", "val", "dev", "train_small",
                  or "train"). Default "test".
        max_samples: Optional cap (for smoke tests). None loads full split.
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "test",
        max_samples: Optional[int] = None,
    ):
        super().__init__(root_dir, "MisvizSynth", split=split)
        self.max_samples = max_samples
        self.manifest_path = (
            self.root_dir
            / "arxiv2025-misviz"
            / "data"
            / "misviz_synth"
            / "misviz_synth.json"
        )
        self.image_root = self.root_dir / "extracted"

    def _load_samples(self) -> List[BenchmarkSample]:
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Misviz-synth manifest not found at {self.manifest_path}. "
                "Did you clone https://github.com/UKPLab/arxiv2025-misviz to "
                "data/external/Misviz/arxiv2025-misviz/?"
            )
        with open(self.manifest_path) as f:
            records = json.load(f)

        samples: List[BenchmarkSample] = []
        skipped_no_image = 0
        skipped_wrong_split = 0
        unknown_misleaders: dict = {}

        for r in records:
            if r.get("split") != self.split:
                skipped_wrong_split += 1
                continue
            image_rel = r.get("image_path", "")
            image_abs = self.image_root / image_rel
            if not image_abs.exists():
                skipped_no_image += 1
                continue

            raw_misleaders = r.get("misleader") or []
            mapped_types: List = []
            for ms in raw_misleaders:
                mt = map_misleader_type(ms)
                if mt is not None:
                    mapped_types.append(mt)
                else:
                    unknown_misleaders[ms] = unknown_misleaders.get(ms, 0) + 1

            chart_types = r.get("chart_type") or []
            chart_type_str = chart_types[0] if chart_types else None

            sample = BenchmarkSample(
                sample_id=f"misviz_synth_{r['table_id']}_v{r.get('variant', 0)}",
                image_path=image_abs,
                is_misleading=bool(raw_misleaders),
                misleader_types=mapped_types,
                severity=0.7 if raw_misleaders else 0.0,
                chart_type=chart_type_str,
                source="MisvizSynth",
                metadata={
                    "table_id": r["table_id"],
                    "variant": r.get("variant"),
                    "raw_misleader": raw_misleaders,
                    "split": r["split"],
                },
            )
            samples.append(sample)
            if self.max_samples and len(samples) >= self.max_samples:
                break

        if unknown_misleaders:
            logger.warning(
                f"Misviz-synth: unmapped misleader strings (will not score "
                f"per-type): {dict(sorted(unknown_misleaders.items(), key=lambda kv: -kv[1])[:5])}"
            )
        logger.info(
            f"Misviz-synth {self.split}: loaded {len(samples)}, "
            f"skipped {skipped_no_image} (missing image), "
            f"{skipped_wrong_split} other splits"
        )
        return samples
