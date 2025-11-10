"""Feature engineering utilities for technical indicators and transforms."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


def compute_log_returns(df: pd.DataFrame, windows: Sequence[int]) -> pd.DataFrame:
    """Compute log returns for specified windows."""
    df = df.copy()
    df["log_close"] = np.log(df["close"].replace(0, np.nan)).replace(-np.inf, np.nan)
    for window in windows:
        df[f"log_ret_{window}"] = df["log_close"].diff(window)
    return df


def compute_momentum(df: pd.DataFrame, windows: Sequence[int]) -> pd.DataFrame:
    """Compute momentum features."""
    df = df.copy()
    for window in windows:
        df[f"momentum_{window}"] = df["close"].pct_change(periods=window)
    return df


def compute_rolling_volatility(df: pd.DataFrame, windows: Sequence[int]) -> pd.DataFrame:
    """Compute rolling volatility based on log returns."""
    df = df.copy()
    log_ret = np.log(df["close"]).diff()
    for window in windows:
        df[f"volatility_{window}"] = log_ret.rolling(window=window, min_periods=window).std()
    return df


def compute_realised_volatility(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Realised volatility using squared log returns."""
    df = df.copy()
    log_ret = np.log(df["close"]).diff()
    df[f"realised_vol_{window}"] = log_ret.pow(2).rolling(window=window, min_periods=window).sum().pow(0.5)
    return df


def compute_rsi(df: pd.DataFrame, period: int) -> pd.DataFrame:
    """Relative Strength Index."""
    df = df.copy()
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    df[f"rsi_{period}"] = 100 - (100 / (1 + rs))
    return df


def compute_macd(df: pd.DataFrame, fast: int, slow: int, signal: int) -> pd.DataFrame:
    """Moving Average Convergence Divergence."""
    df = df.copy()
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    df[f"macd_{fast}_{slow}"] = macd
    df[f"macd_signal_{signal}"] = signal_line
    df["macd_hist"] = macd - signal_line
    return df


def compute_bollinger_bands(df: pd.DataFrame, window: int, num_std: float) -> pd.DataFrame:
    """Bollinger band deviation features."""
    df = df.copy()
    rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()
    rolling_std = df["close"].rolling(window=window, min_periods=window).std()
    upper = rolling_mean + num_std * rolling_std
    lower = rolling_mean - num_std * rolling_std
    df[f"bollinger_z_{window}"] = (df["close"] - rolling_mean) / (rolling_std + 1e-9)
    df[f"bollinger_upper_{window}"] = upper
    df[f"bollinger_lower_{window}"] = lower
    return df


def compute_adx(df: pd.DataFrame, period: int) -> pd.DataFrame:
    """Average Directional Index."""
    df = df.copy()
    high = df["high"]
    low = df["low"]
    close = df["close"]
    plus_dm = (high.diff().clip(lower=0)).where((high.diff() > low.diff()), 0.0)
    minus_dm = (low.diff().abs().clip(lower=0)).where((low.diff().abs() > high.diff()), 0.0)
    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=period, min_periods=period).mean()
    plus_di = 100 * (plus_dm.rolling(window=period, min_periods=period).sum() / (atr + 1e-9))
    minus_di = 100 * (minus_dm.rolling(window=period, min_periods=period).sum() / (atr + 1e-9))
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9)) * 100
    adx = dx.rolling(window=period, min_periods=period).mean()
    df[f"adx_{period}"] = adx
    df[f"plus_di_{period}"] = plus_di
    df[f"minus_di_{period}"] = minus_di
    return df


def compute_on_balance_volume(df: pd.DataFrame) -> pd.DataFrame:
    """On-balance volume with cumulative sum of volume weighted direction."""
    df = df.copy()
    direction = np.sign(df["close"].diff().fillna(0))
    df["obv"] = (direction * df["volume"]).cumsum()
    return df


def compute_fourier_terms(df: pd.DataFrame, periods: Sequence[int], max_k: int) -> pd.DataFrame:
    """Add Fourier seasonal terms for the time index."""
    df = df.copy()
    ts_seconds = df["ts"].astype("int64") // 10**9
    for period in periods:
        for k in range(1, max_k + 1):
            df[f"fourier_sin_{period}_{k}"] = np.sin(2 * math.pi * k * ts_seconds / period)
            df[f"fourier_cos_{period}_{k}"] = np.cos(2 * math.pi * k * ts_seconds / period)
    return df


def compute_calendar_features(df: pd.DataFrame, include_fomc: bool = True, include_options_expiry: bool = True) -> pd.DataFrame:
    """Calendar-based categorical and cyclical features."""
    df = df.copy()
    df["day_of_week"] = df["ts"].dt.dayofweek
    df["day_of_month"] = df["ts"].dt.day
    df["week_of_year"] = df["ts"].dt.isocalendar().week.astype(int)
    df["month"] = df["ts"].dt.month
    df["quarter"] = df["ts"].dt.quarter
    df["is_month_end"] = df["ts"].dt.is_month_end.astype(int)
    if include_fomc:
        fomc_dates = _fomc_schedule(df["ts"].dt.year.min(), df["ts"].dt.year.max())
        df["is_fomc"] = df["ts"].dt.floor("D").isin(fomc_dates).astype(int)
    if include_options_expiry:
        df["is_options_expiry"] = df["ts"].apply(_is_third_friday).astype(int)
    return df


def _fomc_schedule(start_year: int, end_year: int) -> set:
    """Toy FOMC schedule placeholder (approximate)."""
    fomc_dates = set()
    for year in range(start_year, end_year + 1):
        for month in [1, 3, 5, 6, 7, 9, 11, 12]:
            fomc_dates.add(pd.Timestamp(year=year, month=month, day=15))
    return fomc_dates


def _is_third_friday(ts: pd.Timestamp) -> bool:
    """Return True if timestamp corresponds to third Friday of the month."""
    cal = ts.to_pydatetime()
    if cal.weekday() != 4:  # Friday
        return False
    first_day = cal.replace(day=1)
    first_friday = first_day
    while first_friday.weekday() != 4:
        first_friday = first_friday.replace(day=first_friday.day + 1)
    third_friday = first_friday.replace(day=first_friday.day + 14)
    return cal.date() == third_friday.date()


def add_lag_features(df: pd.DataFrame, feature_columns: Sequence[str], lags: Sequence[int]) -> pd.DataFrame:
    """Create lagged versions of selected feature columns."""
    df = df.copy()
    for col in feature_columns:
        for lag in lags:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)
    return df


def clip_and_fill(df: pd.DataFrame, lower: float, upper: float, method: str = "ffill") -> pd.DataFrame:
    """Quantile clip numeric columns and fill missing values."""
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    quantiles = df[numeric_cols].quantile([lower, upper])
    lower_values = quantiles.loc[lower]
    upper_values = quantiles.loc[upper]
    df[numeric_cols] = df[numeric_cols].clip(lower=lower_values, upper=upper_values, axis=1)
    if method == "ffill":
        df[numeric_cols] = df[numeric_cols].ffill().bfill()
    elif method == "bfill":
        df[numeric_cols] = df[numeric_cols].bfill().ffill()
    else:
        df[numeric_cols] = df[numeric_cols].fillna(0)
    return df
