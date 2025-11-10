"""Fetch latest unseen data for inference."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Iterable, Optional

import pandas as pd

from src.data.ingest import PriceVendor, YFinanceVendor
from src.data.repository import MarketRepository
from src.utils import time as time_utils

LOGGER = logging.getLogger(__name__)


class LatestDataFetcher:
    """Fetch the most recent, unseen market data for testing/prediction."""

    def __init__(
        self,
        repository: MarketRepository,
        vendor: Optional[PriceVendor] = None,
        horizon_days: int = 30,
    ):
        self.repository = repository
        self.vendor = vendor or YFinanceVendor()
        self.horizon_days = horizon_days

    def fetch_and_store_holdout(self, symbols: Iterable[str], as_of: Optional[datetime] = None) -> None:
        """Fetch latest OHLCV for symbols beyond last seen timestamp and store in holdout table."""
        as_of = time_utils.ensure_timezone(as_of or time_utils.utc_now())
        for symbol in symbols:
            last_ts = self.repository.last_price_timestamp(symbol)
            start = last_ts + timedelta(seconds=1) if last_ts else as_of - timedelta(days=self.horizon_days)
            start = time_utils.ensure_timezone(start)
            end = as_of
            LOGGER.info("Fetching latest data for %s between %s and %s", symbol, start, end)
            df = self.vendor.fetch(symbol, start, end)
            if df.empty:
                LOGGER.warning("No new data for %s", symbol)
                continue
            df = df[df["ts"] > last_ts] if last_ts else df
            if df.empty:
                LOGGER.debug("Filtered out all data for %s; already ingested.", symbol)
                continue
            df["fetched_at"] = as_of
            self.repository.upsert_holdout(df)

    def load_holdout(self, symbol: str) -> pd.DataFrame:
        """Return holdout dataframe for downstream prediction pipeline."""
        return self.repository.fetch_holdout(symbol)
