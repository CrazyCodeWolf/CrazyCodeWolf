"""STL decomposition utilities for seasonal components."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

LOGGER = logging.getLogger(__name__)


@dataclass
class STLConfig:
    period: int
    seasonal: int
    trend: int
    robust: bool = True


def stl_decompose(series: pd.Series, config: STLConfig) -> Dict[str, pd.Series]:
    """Apply STL decomposition to a price series."""
    if series.isnull().all():
        raise ValueError("Series for STL decomposition is entirely null.")
    series = series.interpolate(limit_direction="both")
    stl = STL(
        series,
        period=config.period,
        seasonal=config.seasonal,
        trend=config.trend,
        robust=config.robust,
    )
    result = stl.fit()
    return {
        "stl_trend": result.trend,
        "stl_seasonal": result.seasonal,
        "stl_resid": result.resid,
    }
