"""Repository layer encapsulating DuckDB interactions."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence

import duckdb
import pandas as pd

from src.data import schema
from src.utils import io as io_utils

LOGGER = logging.getLogger(__name__)


@dataclass
class PriceRecord:
    symbol: str
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class MarketRepository:
    """CRUD abstraction over DuckDB for prices, features, meta, and artifacts."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        schema.initialise(db_path)

    @contextmanager
    def _conn(self):
        conn = schema.connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------------ Prices
    def upsert_prices(self, df: pd.DataFrame) -> None:
        """Upsert OHLCV price records."""
        expected_cols = {"symbol", "ts", "open", "high", "low", "close", "volume"}
        missing = expected_cols.difference(df.columns)
        if missing:
            raise ValueError(f"Missing required columns for prices: {missing}")
        df = io_utils.safe_dataframe_sort(df, ["symbol", "ts"])
        with self._conn() as conn:
            conn.register("price_df", df)
            conn.execute(
                """
                INSERT OR REPLACE INTO prices
                SELECT symbol, ts, open, high, low, close, volume FROM price_df
                """
            )

    def fetch_prices(
        self,
        symbols: Sequence[str],
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch price data for symbols within optional bounds."""
        with self._conn() as conn:
            query = "SELECT * FROM prices WHERE symbol IN $symbols"
            params: Dict[str, object] = {"symbols": list(symbols)}
            if start:
                query += " AND ts >= $start"
                params["start"] = start
            if end:
                query += " AND ts <= $end"
                params["end"] = end
            query += " ORDER BY symbol, ts"
            result = conn.execute(query, params).fetch_df()
        return result

    def last_price_timestamp(self, symbol: str) -> Optional[datetime]:
        """Return latest available timestamp for a symbol."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT MAX(ts) FROM prices WHERE symbol = ?", [symbol]
            ).fetchone()
        return row[0] if row and row[0] else None

    # ------------------------------------------------------------------ Meta
    def upsert_meta(self, symbol: str, first_ts: datetime, last_ts: datetime, vendor: str, tz: str) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO meta (symbol, first_ts, last_ts, vendor, tz)
                VALUES (?, ?, ?, ?, ?)
                """,
                [symbol, first_ts, last_ts, vendor, tz],
            )

    def get_meta(self, symbol: str) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT symbol, first_ts, last_ts, vendor, tz FROM meta WHERE symbol = ?", [symbol]
            ).fetchone()
        if not row:
            return None
        return {"symbol": row[0], "first_ts": row[1], "last_ts": row[2], "vendor": row[3], "tz": row[4]}

    # ------------------------------------------------------------------ Features
    def upsert_features(self, df: pd.DataFrame, feature_columns: Sequence[str]) -> None:
        """Store per-symbol feature maps as JSON to keep schema flexible."""
        expected_cols = {"symbol", "ts"}
        missing = expected_cols.difference(df.columns)
        if missing:
            raise ValueError(f"Missing required columns for features: {missing}")
        payload = df.loc[:, ["symbol", "ts"] + list(feature_columns)].copy()
        payload["feature_map"] = payload[feature_columns].to_dict(orient="records")
        payload = payload[["symbol", "ts", "feature_map"]]
        with self._conn() as conn:
            conn.register("feature_df", payload)
            conn.execute(
                """
                INSERT OR REPLACE INTO features (symbol, ts, feature_map)
                SELECT symbol, ts, feature_map FROM feature_df
                """
            )

    def fetch_features(
        self,
        symbols: Sequence[str],
        feature_columns: Optional[Sequence[str]] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch feature JSON and expand to dataframe."""
        with self._conn() as conn:
            query = "SELECT symbol, ts, feature_map FROM features WHERE symbol IN $symbols"
            params: Dict[str, object] = {"symbols": list(symbols)}
            if start:
                query += " AND ts >= $start"
                params["start"] = start
            if end:
                query += " AND ts <= $end"
                params["end"] = end
            query += " ORDER BY symbol, ts"
            frame = conn.execute(query, params).fetch_df()
        if frame.empty:
            return frame
        expanded = pd.concat(
            [
                pd.json_normalize(frame.loc[idx, "feature_map"]).assign(
                    symbol=frame.loc[idx, "symbol"], ts=frame.loc[idx, "ts"]
                )
                for idx in frame.index
            ],
            axis=0,
            ignore_index=True,
        )
        if feature_columns:
            missing = [col for col in feature_columns if col not in expanded.columns]
            if missing:
                LOGGER.warning("Requested feature columns missing in DB: %s", missing)
        cols = ["symbol", "ts"] + [c for c in expanded.columns if c not in {"symbol", "ts"}]
        expanded = expanded.loc[:, cols]
        return expanded

    # ------------------------------------------------------------------ Splits
    def upsert_split(self, symbol: str, cutoff_train: datetime, cutoff_val: datetime, embargo_hours: int) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO splits (symbol, cutoff_train, cutoff_val, embargo_hours)
                VALUES (?, ?, ?, ?)
                """,
                [symbol, cutoff_train, cutoff_val, embargo_hours],
            )

    def fetch_split(self, symbol: str) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT cutoff_train, cutoff_val, embargo_hours FROM splits WHERE symbol = ?",
                [symbol],
            ).fetchone()
        if not row:
            return None
        return {"cutoff_train": row[0], "cutoff_val": row[1], "embargo_hours": row[2]}

    # ------------------------------------------------------------------ Artifacts
    def record_artifact(self, name: str, path: str, version: str, meta: dict) -> None:
        with self._conn() as conn:
            schema.record_artifact(conn, name, path, version, meta)

    def get_artifact(self, name: str, version: Optional[str] = None) -> Optional[dict]:
        with self._conn() as conn:
            return schema.get_artifact(conn, name, version)

    # ------------------------------------------------------------------ Holdout
    def upsert_holdout(self, df: pd.DataFrame) -> None:
        expected_cols = {"symbol", "ts", "open", "high", "low", "close", "volume", "fetched_at"}
        missing = expected_cols.difference(df.columns)
        if missing:
            raise ValueError(f"Missing required columns for holdout upsert: {missing}")
        with self._conn() as conn:
            conn.register("holdout_df", df)
            conn.execute(
                """
                INSERT OR REPLACE INTO holdout
                SELECT symbol, ts, open, high, low, close, volume, fetched_at FROM holdout_df
                """
            )

    def fetch_holdout(self, symbol: str) -> pd.DataFrame:
        with self._conn() as conn:
            return conn.execute(
                "SELECT * FROM holdout WHERE symbol = ? ORDER BY ts", [symbol]
            ).fetch_df()

    # ------------------------------------------------------------------ Utilities
    def list_symbols(self) -> List[str]:
        with self._conn() as conn:
            rows = conn.execute("SELECT DISTINCT symbol FROM prices ORDER BY symbol").fetchall()
        return [row[0] for row in rows]
