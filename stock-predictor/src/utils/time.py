"""Utility helpers for timezone handling and temporal cutoffs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Tuple

import pandas as pd
import pytz


UTC = timezone.utc


def utc_now() -> datetime:
    """Return the current time in UTC with tzinfo set."""
    return datetime.now(tz=UTC)


def ensure_timezone(ts: datetime, tz: str | None = "UTC") -> datetime:
    """Ensure a timestamp is timezone aware in the requested zone."""
    if ts.tzinfo is None:
        target_tz = pytz.timezone(tz or "UTC")
        return target_tz.localize(ts)
    return ts.astimezone(pytz.timezone(tz or "UTC"))


def floor_to_interval(ts: datetime, interval: timedelta) -> datetime:
    """Floor a timestamp to the closest interval boundary."""
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    delta = ts - epoch
    floored = delta - timedelta(seconds=delta.total_seconds() % interval.total_seconds())
    return (epoch + floored).astimezone(ts.tzinfo or UTC)


@dataclass(frozen=True)
class Cutoffs:
    """Training/validation/test cutoffs with embargo handling."""

    train_end: datetime
    val_start: datetime
    val_end: datetime
    test_start: datetime | None = None

    def embargo(self, hours: int) -> "Cutoffs":
        """Add embargo between splits."""
        delta = timedelta(hours=hours)
        return Cutoffs(
            train_end=self.train_end - delta,
            val_start=self.val_start + delta,
            val_end=self.val_end - delta,
            test_start=self.test_start + delta if self.test_start else None,
        )


def trading_sessions_between(
    start: datetime,
    end: datetime,
    freq: str = "1D",
    tz: str = "UTC",
) -> Iterable[datetime]:
    """Yield trading session boundaries between two timestamps."""
    start = ensure_timezone(start, tz)
    end = ensure_timezone(end, tz)
    sessions = pd.date_range(start=start, end=end, freq=freq, inclusive="both")
    for session in sessions:
        yield session.to_pydatetime()


def embargo_intervals(
    timestamps: Iterable[pd.Timestamp], embargo_hours: int
) -> Iterable[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Yield embargo intervals given timestamps."""
    embargo_delta = pd.Timedelta(hours=embargo_hours)
    for ts in timestamps:
        start = ts
        end = ts + embargo_delta
        yield start, end


def infer_cutoffs(series: pd.Series, train_fraction: float, embargo_hours: int) -> Cutoffs:
    """Compute time cutoffs with embargo respecting train fraction."""
    if series.empty:
        raise ValueError("Cannot infer cutoffs for empty series.")
    sorted_series = series.sort_values()
    split_idx = int(len(sorted_series) * train_fraction)
    split_idx = max(1, min(split_idx, len(sorted_series) - 1))
    train_end = sorted_series.iloc[split_idx - 1].to_pydatetime()
    val_start = sorted_series.iloc[split_idx].to_pydatetime()
    val_end = sorted_series.iloc[-1].to_pydatetime()
    cutoffs = Cutoffs(train_end=train_end, val_start=val_start, val_end=val_end)
    return cutoffs.embargo(embargo_hours)
