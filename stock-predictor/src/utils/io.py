"""IO helpers for the stock predictor project."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

LOGGER = logging.getLogger(__name__)


def ensure_directory(path: str | Path) -> Path:
    """Create directory if missing and return Path."""
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def read_json(path: str | Path) -> Dict[str, Any]:
    """Read JSON file as dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, data: Dict[str, Any]) -> None:
    """Write dictionary to JSON file."""
    ensure_directory(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def read_symbols_file(symbols_file: str | Path) -> List[str]:
    """Read newline separated ticker symbols."""
    with open(symbols_file, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def write_parquet(path: str | Path, frame: pd.DataFrame, row_group_size: int = 50000) -> None:
    """Write dataframe to parquet using pyarrow for chunked storage."""
    ensure_directory(Path(path).parent)
    table = pa.Table.from_pandas(frame)
    pq.write_table(table, str(path), row_group_size=row_group_size)


def read_parquet_in_batches(path: str | Path, batch_size: int = 100000) -> Generator[pd.DataFrame, None, None]:
    """Stream parquet file in record batches to keep memory bounded."""
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=batch_size):
        yield batch.to_pandas()


def concat_batches(batches: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate batches into a single dataframe."""
    return pd.concat(list(batches), axis=0, ignore_index=True)


def safe_dataframe_sort(df: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    """Sort dataframe defensively, ignoring missing columns."""
    missing = [col for col in by if col not in df.columns]
    if missing:
        LOGGER.warning("Skipping sort; missing columns: %s", missing)
        return df
    return df.sort_values(by=by).reset_index(drop=True)
