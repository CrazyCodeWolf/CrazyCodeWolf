"""Time-based splitting utilities with embargo."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd

from src.utils import time as time_utils

LOGGER = logging.getLogger(__name__)


@dataclass
class TimeSplit:
    symbol: str
    train_start: datetime
    train_end: datetime
    val_start: datetime
    val_end: datetime
    embargo_hours: int

    def as_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "val_start": self.val_start,
            "val_end": self.val_end,
            "embargo_hours": self.embargo_hours,
        }


def compute_per_symbol_split(
    df: pd.DataFrame,
    train_fraction: float,
    embargo_hours: int,
) -> TimeSplit:
    """Compute a single train/validation split per symbol with embargo."""
    if df.empty:
        raise ValueError("Cannot compute split for empty dataframe.")
    df = df.sort_values("ts")
    cutoffs = time_utils.infer_cutoffs(df["ts"], train_fraction=train_fraction, embargo_hours=embargo_hours)
    train_start = df["ts"].min().to_pydatetime()
    val_end = df["ts"].max().to_pydatetime()
    symbol = df["symbol"].iloc[0]
    split = TimeSplit(
        symbol=symbol,
        train_start=train_start,
        train_end=cutoffs.train_end,
        val_start=cutoffs.val_start,
        val_end=val_end,
        embargo_hours=embargo_hours,
    )
    LOGGER.debug("Computed split %s", split)
    return split


def apply_split_labels(df: pd.DataFrame, split: TimeSplit) -> pd.DataFrame:
    """Label rows in dataframe as train/val/test respecting embargo."""
    df = df.copy()
    df["split"] = np.where(
        df["ts"] <= split.train_end,
        "train",
        np.where((df["ts"] >= split.val_start) & (df["ts"] <= split.val_end), "val", "test"),
    )
    embargo_delta = pd.Timedelta(hours=split.embargo_hours)
    embargo_start = split.train_end
    embargo_end = split.val_start
    mask_embargo = (df["ts"] > embargo_start) & (df["ts"] < embargo_end + embargo_delta)
    df.loc[mask_embargo, "split"] = "embargo"
    return df


def generate_walkforward_windows(
    df: pd.DataFrame,
    num_windows: int,
    train_fraction: float,
    embargo_hours: int,
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Generate walk-forward train/validation windows."""
    df = df.sort_values("ts").reset_index(drop=True)
    timestamps = df["ts"].unique()
    if len(timestamps) < 2:
        raise ValueError("Insufficient timestamps for walk-forward splitting.")

    windows = []
    total_points = len(timestamps)
    step = max(1, (total_points - 1) // num_windows)
    for idx in range(step, total_points, step):
        cutoff_series = pd.Series(timestamps[: idx + 1])
        cutoffs = time_utils.infer_cutoffs(cutoff_series, train_fraction=train_fraction, embargo_hours=embargo_hours)
        train_mask = (df["ts"] >= timestamps[0]) & (df["ts"] <= cutoffs.train_end)
        val_mask = (df["ts"] >= cutoffs.val_start) & (df["ts"] <= cutoffs.val_end)
        train_df = df.loc[train_mask].copy()
        val_df = df.loc[val_mask].copy()
        if train_df.empty or val_df.empty:
            continue
        windows.append((train_df, val_df))
        if len(windows) >= num_windows:
            break
    if not windows:
        raise ValueError("Failed to generate walk-forward windows; adjust parameters.")
    return windows
