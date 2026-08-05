"""Misviz real-data pool loader (Step A of red-combo evolution).

Replaces the 4 toy generators in ``downloaders.py`` (sample_sales / sample_stock
/ sample_scatter / sample_pie) with a pool of **real** data tables sourced from
the Misviz-synth dataset (``data_tables/*.csv``, CC-BY-SA 4.0).

Each Misviz ``data_tables`` CSV is the *underlying numeric table* for one chart.
We index them, characterise each for diversity, and expose **diversity-balanced
stratified sampling** so the Red agent sees varied numeric ranges, distribution
shapes, chart-type fits, and point counts — not the 4 fixed seed=42 toys.

Design choices
--------------
- **Clean baselines.** By default we keep only the ``NO_MISLEADER`` tables
  (empty ``misleader`` list) so the underlying data is *not pre-distorted* — our
  own manipulators (Step B) introduce the misleading. The misleader-tagged
  tables are still indexable via ``clean_only=False``.
- **Renderer-supported chart types only.** ``map`` (choropleth) is excluded;
  we keep line / scatter / bar / pie.
- **Compatible output.** :meth:`MisvizDataPool.sample` returns a plain
  ``pandas.DataFrame`` — a drop-in for the trainer's ``dataset.sample(...)``
  per-epoch call (Step D wiring). :meth:`sample_table` additionally returns the
  row metadata.

This module is the *loader* only — wiring it into the GRPO training loop is
Step D and is intentionally NOT done here.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pandas as pd
from loguru import logger

from src.data.baseline_chart import normalize_chart_type

# ---------------------------------------------------------------------------
# Locations
# ---------------------------------------------------------------------------

# Canonical extracted Misviz-synth root (verified present, ~57.6k CSVs).
DEFAULT_MISVIZ_ROOT = Path("data/external/Misviz/extracted/data/misviz_synth")
# Where the per-table index cache is written.
DEFAULT_INDEX_CACHE = Path("data/processed/misviz_pool_index.jsonl")

# Chart types our matplotlib renderer + manipulators support.
USABLE_CHART_TYPES = {"line", "scatter", "bar", "pie"}


# ---------------------------------------------------------------------------
# Diversity bucketing
# ---------------------------------------------------------------------------


def npoints_bucket(n: int) -> str:
    if n < 6:
        return "tiny(<6)"
    if n <= 15:
        return "small(6-15)"
    if n <= 40:
        return "medium(16-40)"
    if n <= 100:
        return "large(41-100)"
    return "xlarge(>100)"


def magnitude_bucket(vrange: float) -> str:
    """Order-of-magnitude bucket of the primary value column's range."""
    if vrange <= 0 or not math.isfinite(vrange):
        return "degenerate(~0)"
    e = math.log10(vrange)
    if e < 0:
        return "<1"
    if e < 1:
        return "1-10"
    if e < 2:
        return "10-100"
    if e < 3:
        return "100-1k"
    if e < 5:
        return "1k-100k"
    return ">100k"


def shape_bucket(cv: Optional[float]) -> str:
    """Coefficient-of-variation bucket = how spread the primary value is."""
    if cv is None or not math.isfinite(cv):
        return "unknown"
    cv = abs(cv)
    if cv < 0.2:
        return "flat(cv<0.2)"
    if cv < 0.6:
        return "moderate(0.2-0.6)"
    if cv < 1.5:
        return "spread(0.6-1.5)"
    return "high(>1.5)"


# ---------------------------------------------------------------------------
# Per-table metadata
# ---------------------------------------------------------------------------


@dataclass
class TableMeta:
    table_id: str
    csv_path: str  # path relative to the misviz root's vis_output/
    abs_path: str  # resolved absolute path
    chart_type: str  # canonical (bar/line/scatter/pie)
    split: str
    misleader: List[str]
    n_rows: int
    n_cols: int
    n_value: int  # non-year numeric columns
    n_categorical: int
    n_year: int
    n_datetime: int
    primary_col: Optional[str]
    vmin: Optional[float]
    vmax: Optional[float]
    vrange: Optional[float]
    vmean: Optional[float]
    cv: Optional[float]
    has_negative: bool
    npoints_bucket: str
    magnitude_bucket: str
    shape_bucket: str
    multivariate: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Drop CSV index artefacts and fully-empty columns."""
    drop = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if drop:
        df = df.drop(columns=drop)
    df = df.dropna(axis=1, how="all")
    return df


def characterize(
    df: pd.DataFrame,
    *,
    table_id: str,
    csv_path: str,
    abs_path: str,
    chart_type: str,
    split: str,
    misleader: List[str],
) -> Optional[TableMeta]:
    """Compute the diversity metadata for one (already-loaded) table."""
    from src.data.baseline_chart import (  # local: avoid cycle at import
        infer_column_roles,
    )

    if df is None or df.empty or df.shape[1] == 0:
        return None
    roles = infer_column_roles(df)
    value_cols = roles["value"]
    primary = value_cols[0] if value_cols else None

    vmin = vmax = vrange = vmean = cv = None
    has_neg = False
    if primary is not None:
        col = df[primary].dropna().astype(float)
        if not col.empty:
            vmin, vmax = float(col.min()), float(col.max())
            vrange = vmax - vmin
            vmean = float(col.mean())
            std = float(col.std()) if len(col) > 1 else 0.0
            cv = (
                (std / abs(vmean))
                if vmean not in (0.0, None) and abs(vmean) > 1e-9
                else None
            )
            has_neg = bool(vmin < 0)

    return TableMeta(
        table_id=table_id,
        csv_path=csv_path,
        abs_path=abs_path,
        chart_type=chart_type,
        split=split,
        misleader=misleader,
        n_rows=int(df.shape[0]),
        n_cols=int(df.shape[1]),
        n_value=len(value_cols),
        n_categorical=len(roles["categorical"]),
        n_year=len(roles["year"]),
        n_datetime=len(roles["datetime"]),
        primary_col=primary,
        vmin=vmin,
        vmax=vmax,
        vrange=vrange,
        vmean=vmean,
        cv=cv,
        has_negative=has_neg,
        npoints_bucket=npoints_bucket(int(df.shape[0])),
        magnitude_bucket=magnitude_bucket(vrange if vrange is not None else 0.0),
        shape_bucket=shape_bucket(cv),
        multivariate=len(value_cols) >= 2,
    )


class MisvizDataPool:
    """A diversity-balanced pool of real Misviz data tables."""

    def __init__(
        self,
        root: Path = DEFAULT_MISVIZ_ROOT,
        *,
        chart_types: Optional[set] = None,
        clean_only: bool = True,
        splits: Optional[set] = None,
        index_cache: Path = DEFAULT_INDEX_CACHE,
    ) -> None:
        self.root = Path(root)
        self.vis_output = self.root / "vis_output"
        self.catalog_json = self.root / "misviz_synth.json"
        self.chart_types = set(chart_types) if chart_types else set(USABLE_CHART_TYPES)
        self.clean_only = clean_only
        self.splits = set(splits) if splits else None  # None = all splits
        self.index_cache = Path(index_cache)
        self.index: List[TableMeta] = []

    # ------------------------------------------------------------------ index
    def _catalog_records(self) -> List[Dict[str, Any]]:
        with open(self.catalog_json) as fh:
            return json.load(fh)

    def _eligible(self, rec: Dict[str, Any]) -> bool:
        cts = rec.get("chart_type") or []
        ct = normalize_chart_type(cts[0]) if cts else None
        if ct not in self.chart_types:
            return False
        if self.clean_only and (rec.get("misleader") or []):
            return False
        if self.splits is not None and rec.get("split") not in self.splits:
            return False
        return True

    def build_index(
        self,
        *,
        per_type_cap: Optional[int] = None,
        force: bool = False,
        seed: int = 0,
        progress_every: int = 5000,
        dedup_by_table_id: bool = True,
    ) -> List[TableMeta]:
        """Characterise eligible tables and cache the index.

        ``per_type_cap`` bounds how many tables per chart type to characterise
        (None = all eligible). The cache is reused unless ``force``.

        ``dedup_by_table_id`` (default True): the Misviz catalog ships many
        *variants* of the same source ``table_id`` (e.g. one bubble source has
        100+ near-identical snapshots). Each variant is a distinct CSV, but
        keeping them all over-represents prolific sources. Since this pool
        prioritises DIVERSITY over quantity, we keep one variant per
        ``table_id`` — ~10.7k unique sources instead of ~19.4k variants.
        """
        if not force and self.index_cache.exists():
            self.load_index()
            if self.index:
                return self.index

        records = self._catalog_records()
        eligible = [r for r in records if self._eligible(r)]
        rng = random.Random(seed)
        rng.shuffle(eligible)

        per_type_count: Dict[str, int] = {}
        seen_table_ids: set = set()
        metas: List[TableMeta] = []
        n_read = 0
        n_fail = 0
        n_dup = 0
        for rec in eligible:
            if dedup_by_table_id:
                tid = rec.get("table_id")
                if tid in seen_table_ids:
                    n_dup += 1
                    continue
            ct = normalize_chart_type((rec.get("chart_type") or [None])[0])
            if per_type_cap is not None and per_type_count.get(ct, 0) >= per_type_cap:
                continue
            rel = rec.get("table_data_path")
            if not rel:
                continue
            abs_path = self.vis_output / rel
            if not abs_path.exists():
                n_fail += 1
                continue
            try:
                df = _clean_frame(pd.read_csv(abs_path))
            except Exception:
                n_fail += 1
                continue
            meta = characterize(
                df,
                table_id=rec.get("table_id", abs_path.stem),
                csv_path=rel,
                abs_path=str(abs_path),
                chart_type=ct,
                split=rec.get("split", "?"),
                misleader=list(rec.get("misleader") or []),
            )
            if meta is None:
                n_fail += 1
                continue
            metas.append(meta)
            if dedup_by_table_id and rec.get("table_id") is not None:
                seen_table_ids.add(rec.get("table_id"))
            per_type_count[ct] = per_type_count.get(ct, 0) + 1
            n_read += 1
            if progress_every and n_read % progress_every == 0:
                logger.info(f"[data_pool] characterised {n_read} tables...")

        self.index = metas
        self._save_index()
        logger.info(
            f"[data_pool] index built: {len(metas)} tables "
            f"(eligible={len(eligible)}, variants_deduped={n_dup}, failed={n_fail})"
        )
        return self.index

    def _save_index(self) -> None:
        self.index_cache.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_cache, "w") as fh:
            for m in self.index:
                fh.write(json.dumps(m.to_dict()) + "\n")

    def load_index(self) -> List[TableMeta]:
        self.index = []
        if not self.index_cache.exists():
            return self.index
        with open(self.index_cache) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    self.index.append(TableMeta(**json.loads(line)))
        return self.index

    def __len__(self) -> int:
        return len(self.index)

    # ------------------------------------------------------------- diversity
    def diversity_stats(self) -> Dict[str, Any]:
        """Distribution summaries proving the pool is diverse (GATE A)."""
        from collections import Counter

        def counter(attr: str) -> Dict[str, int]:
            return dict(Counter(getattr(m, attr) for m in self.index).most_common())

        ranges = [m.vrange for m in self.index if m.vrange is not None]
        rows = [m.n_rows for m in self.index]
        return {
            "n_tables": len(self.index),
            "by_chart_type": counter("chart_type"),
            "by_npoints_bucket": counter("npoints_bucket"),
            "by_magnitude_bucket": counter("magnitude_bucket"),
            "by_shape_bucket": counter("shape_bucket"),
            "by_split": counter("split"),
            "multivariate_share": round(
                sum(1 for m in self.index if m.multivariate) / max(1, len(self.index)),
                4,
            ),
            "has_negative_share": round(
                sum(1 for m in self.index if m.has_negative) / max(1, len(self.index)),
                4,
            ),
            "n_rows": {
                "min": min(rows) if rows else None,
                "max": max(rows) if rows else None,
                "mean": round(sum(rows) / len(rows), 2) if rows else None,
            },
            "value_range": {
                "min": min(ranges) if ranges else None,
                "max": max(ranges) if ranges else None,
            },
        }

    # ---------------------------------------------------------------- sampling
    def _strata_key(self, m: TableMeta) -> Tuple[str, str, str]:
        return (m.chart_type, m.npoints_bucket, m.magnitude_bucket)

    def sample_tables(
        self,
        n: int = 1,
        *,
        balanced: bool = True,
        seed: Optional[int] = None,
        chart_type: Optional[str] = None,
    ) -> List[Tuple[pd.DataFrame, TableMeta]]:
        """Return up to ``n`` (DataFrame, TableMeta) pairs.

        When ``balanced`` (default), draw round-robin across diversity strata so
        the sample spans chart types / point counts / magnitudes rather than
        over-representing the dominant bucket. CSVs are read lazily and a read
        failure is skipped while we keep drawing from the (full) candidate order
        — so a few corrupt CSVs don't silently shrink the result below ``n``.
        Returns fewer than ``n`` only if the candidate pool is genuinely
        exhausted.
        """
        if not self.index:
            self.load_index()
        if not self.index:
            raise RuntimeError("data pool index is empty — call build_index() first")

        pool = [
            m for m in self.index if (chart_type is None or m.chart_type == chart_type)
        ]
        if not pool:
            raise RuntimeError(f"no tables for chart_type={chart_type!r}")

        candidates = self._candidate_order(pool, balanced=balanced, seed=seed)

        out: List[Tuple[pd.DataFrame, TableMeta]] = []
        for m in candidates:
            if len(out) >= n:
                break
            try:
                df = _clean_frame(pd.read_csv(m.abs_path))
            except Exception:
                continue  # skip unreadable CSV, keep drawing
            out.append((df, m))
        return out

    def _candidate_order(
        self, pool: List[TableMeta], *, balanced: bool, seed: Optional[int]
    ) -> List[TableMeta]:
        """Full draw order over ``pool`` (every item once, no repeats). Balanced
        = round-robin across diversity strata; else a plain shuffle."""
        rng = random.Random(seed)
        if not balanced:
            order = list(pool)
            rng.shuffle(order)
            return order
        strata: Dict[Tuple[str, str, str], List[TableMeta]] = {}
        for m in pool:
            strata.setdefault(self._strata_key(m), []).append(m)
        for lst in strata.values():
            rng.shuffle(lst)
        keys = list(strata.keys())
        rng.shuffle(keys)
        order: List[TableMeta] = []
        # round-robin one item per stratum per pass until all strata exhausted
        while keys:
            still: List[Tuple[str, str, str]] = []
            for k in keys:
                bucket = strata[k]
                if bucket:
                    order.append(bucket.pop())
                    if bucket:
                        still.append(k)
            keys = still
        return order

    def sample_table(
        self, *, seed: Optional[int] = None, chart_type: Optional[str] = None
    ) -> Tuple[pd.DataFrame, TableMeta]:
        """Return a single (DataFrame, TableMeta)."""
        pairs = self.sample_tables(1, seed=seed, chart_type=chart_type)
        if not pairs:
            raise RuntimeError("failed to sample a table")
        return pairs[0]

    def sample(self, *, seed: Optional[int] = None) -> pd.DataFrame:
        """Drop-in for the trainer's ``dataset.sample(...)``: returns one real
        data table as a DataFrame (Step D wires this in place of the toy
        ``dataset.sample(min(100, len(dataset)))`` call)."""
        df, _ = self.sample_table(seed=seed)
        return df

    def iter_tables(
        self, *, chart_type: Optional[str] = None, limit: Optional[int] = None
    ) -> Iterator[Tuple[pd.DataFrame, TableMeta]]:
        """Iterate tables (lazy CSV reads) — used by the validation bench."""
        if not self.index:
            self.load_index()
        n = 0
        for m in self.index:
            if chart_type is not None and m.chart_type != chart_type:
                continue
            try:
                df = _clean_frame(pd.read_csv(m.abs_path))
            except Exception:
                continue
            yield df, m
            n += 1
            if limit is not None and n >= limit:
                return
