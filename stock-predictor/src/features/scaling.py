"""Scaling utilities ensuring train-only fitting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler


@dataclass
class ScalingConfig:
    type: str = "robust"
    quantiles: Sequence[float] = (0.25, 0.75)


class PerSymbolScaler:
    """Store a scikit-learn scaler per symbol and feature set."""

    def __init__(self, config: ScalingConfig):
        self.config = config
        self.scalers: Dict[str, RobustScaler | StandardScaler] = {}
        self.fitted_symbols: set[str] = set()

    def _make_scaler(self):
        if self.config.type == "robust":
            q1, q3 = self.config.quantiles
            return RobustScaler(with_centering=True, quantile_range=(q1 * 100, q3 * 100))
        if self.config.type == "standard":
            return StandardScaler()
        raise ValueError(f"Unsupported scaler type {self.config.type}")

    def fit(self, symbol: str, df: pd.DataFrame, feature_columns: Sequence[str]) -> None:
        """Fit scaler on training data only."""
        scaler = self._make_scaler()
        scaler.fit(df[feature_columns])
        self.scalers[symbol] = scaler
        self.fitted_symbols.add(symbol)

    def transform(self, symbol: str, df: pd.DataFrame, feature_columns: Sequence[str]) -> pd.DataFrame:
        """Transform data with pre-fitted scaler, raising if unfitted."""
        if symbol not in self.scalers:
            raise ValueError(f"No scaler fitted for symbol {symbol}")
        df = df.copy()
        df.loc[:, feature_columns] = self.scalers[symbol].transform(df[feature_columns])
        return df

    def fit_transform(self, symbol: str, df: pd.DataFrame, feature_columns: Sequence[str]) -> pd.DataFrame:
        self.fit(symbol, df, feature_columns)
        return self.transform(symbol, df, feature_columns)

    def to_disk(self, path: str | Path) -> None:
        """Persist scalers to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"config": self.config.__dict__, "scalers": self.scalers}, path)

    @classmethod
    def from_disk(cls, path: str | Path) -> "PerSymbolScaler":
        payload = joblib.load(path)
        config = ScalingConfig(**payload["config"])
        instance = cls(config)
        instance.scalers = payload["scalers"]
        instance.fitted_symbols = set(instance.scalers.keys())
        return instance
