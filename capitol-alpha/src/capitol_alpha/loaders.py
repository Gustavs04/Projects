"""Discovery, loading, caching and schema validation of raw Quiver exports.

Quiver's web exports are .xlsx files; reading the two large ones with openpyxl
takes ~30 s each, so the first read is cached to parquet in data/interim.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .config import DATASET_PATTERNS, SETTINGS, Paths

# Columns each dataset must contain (as exported by Quiver in 2026).
REQUIRED_COLUMNS: dict[str, set[str]] = {
    "congress": {
        "Ticker", "Traded", "Transaction", "Trade_Size_USD", "Name", "BioGuideID",
        "Filed", "Party", "Chamber", "excess_return",
    },
    "lobbying": {"Date", "Amount", "Ticker", "Issue", "Specific_Issue", "Client", "Registrant"},
    "contracts": {"Ticker", "Date", "Description", "Agency", "Amount"},
    "wsb": {"Ticker", "Mentions", "Sentiment", "Calls", "Puts"},
    "fear_greed": {"Date", "Index"},
    "patents": {"Ticker"},  # schema is detected flexibly in patents.py
}


class DatasetNotFound(FileNotFoundError):
    pass


def find_dataset_file(name: str, paths: Paths | None = None) -> Path:
    """Return the newest file in data/raw matching the dataset's glob pattern."""
    paths = paths or SETTINGS.paths
    pattern = DATASET_PATTERNS[name]
    candidates = [
        p for p in paths.raw.glob(pattern)
        if p.suffix.lower() in {".xlsx", ".xls", ".csv", ".parquet"}
    ]
    if not candidates:
        raise DatasetNotFound(
            f"No file matching '{pattern}' (.xlsx/.csv/.parquet) in {paths.raw}. "
            f"Export the '{name}' dataset from Quiver and drop it there."
        )
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _cache_path(src: Path, paths: Paths) -> Path:
    stat = src.stat()
    key = hashlib.md5(f"{src.name}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:10]
    return paths.interim / f"{src.stem}.{key}.parquet"


def read_any(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {path}")


def load_raw(name: str, paths: Paths | None = None, use_cache: bool = True) -> pd.DataFrame:
    """Load one raw dataset, validating its schema. Cached as parquet."""
    paths = (paths or SETTINGS.paths).ensure()
    src = find_dataset_file(name, paths)
    cache = _cache_path(src, paths)
    if use_cache and cache.exists():
        df = pd.read_parquet(cache)
    else:
        df = read_any(src)
        # Object columns with mixed types break parquet; coerce to string.
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].astype("string")
        if use_cache:
            for old in paths.interim.glob(f"{src.stem}.*.parquet"):
                old.unlink()
            df.to_parquet(cache, index=False)
    validate_columns(name, df)
    return df


def validate_columns(name: str, df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS[name] - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset '{name}' is missing required columns {sorted(missing)}; "
            f"found {sorted(df.columns)}"
        )


def available_datasets(paths: Paths | None = None) -> dict[str, Path]:
    out = {}
    for name in DATASET_PATTERNS:
        try:
            out[name] = find_dataset_file(name, paths)
        except DatasetNotFound:
            continue
    return out
