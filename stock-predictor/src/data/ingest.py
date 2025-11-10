"""Historical data ingestion module."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Iterable, Optional

import pandas as pd

from src.data.repository import MarketRepository
from src.utils import time as time_utils

LOGGER = logging.getLogger(__name__)


class PriceVendor:
    """Abstract price vendor for fetching historical data."""

    def fetch(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        raise NotImplementedError


class YFinanceVendor(PriceVendor):
    """yfinance-backed vendor implementation."""

    def __init__(self, tz: str = "UTC"):
        self.tz = tz

    def fetch(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        import yfinance as yf

        start = time_utils.ensure_timezone(start, "UTC")
        end = time_utils.ensure_timezone(end, "UTC")
        df = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=False)
        if df.empty:
            return df
        df = df.rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
        df = df[["open", "high", "low", "close", "volume"]].reset_index().rename(columns={"Date": "ts"})
        df["symbol"] = symbol
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df


class HistoricalIngestor:
    """Coordinate price ingestion into DuckDB."""

    def __init__(
        self,
        repository: MarketRepository,
        vendor: Optional[PriceVendor] = None,
        max_workers: int = 8,
        vendor_name: str = "yfinance",
        default_tz: str = "UTC",
    ):
        self.repository = repository
        self.vendor = vendor or YFinanceVendor()
        self.max_workers = max_workers
        self.vendor_name = vendor_name
        self.default_tz = default_tz

    def ingest(
        self,
        symbols: Iterable[str],
        end: datetime,
        start: Optional[datetime] = None,
        chunk_days: int = 365,
    ) -> None:
        """Download historical prices and persist them."""
        end = time_utils.ensure_timezone(end)
        start = time_utils.ensure_timezone(start or datetime(2000, 1, 1, tzinfo=time_utils.UTC))
        LOGGER.info("Starting ingest for %s symbols between %s and %s", len(list(symbols)), start, end)
        tasks = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for symbol in symbols:
                tasks.append(
                    executor.submit(self._fetch_symbol, symbol=symbol, start=start, end=end, chunk_days=chunk_days)
                )
            for future in as_completed(tasks):
                symbol, df = future.result()
                if df.empty:
                    LOGGER.warning("No data fetched for %s", symbol)
                    continue
                self.repository.upsert_prices(df)
                self.repository.upsert_meta(
                    symbol=symbol,
                    first_ts=df["ts"].min().to_pydatetime(),
                    last_ts=df["ts"].max().to_pydatetime(),
                    vendor=self.vendor_name,
                    tz=self.default_tz,
                )
        LOGGER.info("Ingest complete.")

    def _fetch_symbol(
        self, symbol: str, start: datetime, end: datetime, chunk_days: int
    ) -> tuple[str, pd.DataFrame]:
        """Fetch symbol data in chunks to avoid server limits."""
        frames = []
        chunk_start = start
        while chunk_start < end:
            chunk_end = min(chunk_start + pd.Timedelta(days=chunk_days), end)
            LOGGER.debug("Fetching %s from %s to %s", symbol, chunk_start, chunk_end)
            df = self.vendor.fetch(symbol, chunk_start, chunk_end)
            if not df.empty:
                frames.append(df)
            chunk_start = chunk_end
        if not frames:
            return symbol, pd.DataFrame(
                columns=["symbol", "ts", "open", "high", "low", "close", "volume"],
            )
        combined = pd.concat(frames, axis=0, ignore_index=True)
        combined = combined.drop_duplicates(subset=["symbol", "ts"]).sort_values(["symbol", "ts"])
        combined = combined[combined["ts"] <= end]
        return symbol, combined
