"""Feature build orchestration using indicator primitives."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.features import indicators, stl

LOGGER = logging.getLogger(__name__)


@dataclass
class FeatureBuildConfig:
    log_return_windows: Sequence[int]
    momentum_windows: Sequence[int]
    volatility_windows: Sequence[int]
    realised_vol_window: int
    rsi_period: int
    macd: Dict[str, int]
    bollinger: Dict[str, float]
    adx_period: int
    obv_window: int
    fourier: Dict[str, Sequence[int]]
    lags: Sequence[int]
    quantile_clip: Dict[str, float]
    fill_method: str
    horizons_hours: Dict[str, Sequence[int]]
    stl_config: Dict[str, int | bool]


class FeatureBuilder:
    """Construct features, labels, and manifests."""

    def __init__(self, config: FeatureBuildConfig):
        self.config = config

    def build(
        self,
        price_df: pd.DataFrame,
        symbol: str,
        dropna: bool = True,
    ) -> Tuple[pd.DataFrame, List[str], Dict[str, List[str]]]:
        """Generate features and labels for a single symbol."""
        if price_df.empty:
            raise ValueError(f"No prices provided for symbol {symbol}")
        df = price_df.sort_values("ts").reset_index(drop=True).copy()
        df["ts"] = pd.to_datetime(df["ts"], utc=True)

        df = indicators.compute_log_returns(df, self.config.log_return_windows)
        df = indicators.compute_momentum(df, self.config.momentum_windows)
        df = indicators.compute_rolling_volatility(df, self.config.volatility_windows)
        df = indicators.compute_realised_volatility(df, self.config.realised_vol_window)
        df = indicators.compute_rsi(df, self.config.rsi_period)
        df = indicators.compute_macd(df, self.config.macd["fast"], self.config.macd["slow"], self.config.macd["signal"])
        df = indicators.compute_bollinger_bands(
            df,
            window=int(self.config.bollinger["window"]),
            num_std=float(self.config.bollinger["num_std"]),
        )
        df = indicators.compute_adx(df, self.config.adx_period)
        df = indicators.compute_on_balance_volume(df)
        df = indicators.compute_fourier_terms(df, self.config.fourier["periods"], self.config.fourier["max_k"])
        df = indicators.compute_calendar_features(
            df,
            include_fomc=True,
            include_options_expiry=True,
        )

        stl_config = stl.STLConfig(
            period=int(self.config.stl_config["period"]),
            seasonal=int(self.config.stl_config["seasonal"]),
            trend=int(self.config.stl_config["trend"]),
            robust=bool(self.config.stl_config.get("robust", True)),
        )
        stl_components = stl.stl_decompose(df["close"], stl_config)
        for key, series in stl_components.items():
            df[key] = series

        # Drop helper column
        if "log_close" in df.columns:
            df.drop(columns=["log_close"], inplace=True)

        feature_columns = [col for col in df.columns if col not in {"symbol", "ts"}]
        df = indicators.add_lag_features(df, feature_columns=feature_columns, lags=self.config.lags)

        df = indicators.clip_and_fill(
            df,
            lower=self.config.quantile_clip["lower"],
            upper=self.config.quantile_clip["upper"],
            method=self.config.fill_method,
        )

        label_columns: Dict[str, List[str]] = {"classification": [], "regression": []}
        df = self._append_labels(df, label_columns)

        df["symbol"] = symbol
        if dropna:
            df = df.dropna().reset_index(drop=True)
        else:
            df = df.reset_index(drop=True)

        feature_columns = [
            col
            for col in df.columns
            if not col.startswith("label_") and col not in {"symbol", "ts"} and not col.startswith("target_")
        ]
        return df, feature_columns, label_columns

    def _append_labels(self, df: pd.DataFrame, label_columns: Dict[str, List[str]]) -> pd.DataFrame:
        """Add classification and regression targets."""
        df = df.copy()
        log_close = np.log(df["close"].replace(0, np.nan))
        for horizon in self.config.horizons_hours["classification"]:
            shift_steps = horizon  # assuming hourly data; generalised to horizon units
            future_log = log_close.shift(-shift_steps)
            label = (future_log - log_close) > 0
            col_name = f"label_a_{horizon}h"
            df[col_name] = label.astype(int)
            label_columns["classification"].append(col_name)
        for horizon in self.config.horizons_hours["regression"]:
            shift_steps = horizon
            future_log = log_close.shift(-shift_steps)
            target = future_log - log_close
            col_name = f"label_b_{horizon}h"
            df[col_name] = target
            label_columns["regression"].append(col_name)
        return df


def save_feature_manifest(path: str | Path, feature_columns: Sequence[str], label_columns: Dict[str, List[str]]) -> None:
    """Persist feature manifest to disk."""
    manifest = {
        "features": list(feature_columns),
        "labels": {key: list(vals) for key, vals in label_columns.items()},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(manifest, indent=2, sort_keys=True))


def load_feature_manifest(path: str | Path) -> Dict[str, List[str]]:
    """Load feature manifest from disk."""
    data = json.loads(Path(path).read_text())
    return {"features": data["features"], "labels": data["labels"]}
