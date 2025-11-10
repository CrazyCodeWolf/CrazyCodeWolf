"""DuckDB schema management for the stock predictor."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import duckdb

LOGGER = logging.getLogger(__name__)


SCHEMA_VERSION = 1

CREATE_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS prices (
        symbol TEXT,
        ts TIMESTAMP,
        open DOUBLE,
        high DOUBLE,
        low DOUBLE,
        close DOUBLE,
        volume DOUBLE,
        PRIMARY KEY (symbol, ts)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS features (
        symbol TEXT,
        ts TIMESTAMP,
        feature_map JSON,
        PRIMARY KEY (symbol, ts)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS meta (
        symbol TEXT,
        first_ts TIMESTAMP,
        last_ts TIMESTAMP,
        vendor TEXT,
        tz TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS splits (
        symbol TEXT,
        cutoff_train TIMESTAMP,
        cutoff_val TIMESTAMP,
        embargo_hours INT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS artifacts (
        name TEXT,
        path TEXT,
        version TEXT,
        created TIMESTAMP,
        meta JSON
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS holdout (
        symbol TEXT,
        ts TIMESTAMP,
        open DOUBLE,
        high DOUBLE,
        low DOUBLE,
        close DOUBLE,
        volume DOUBLE,
        fetched_at TIMESTAMP,
        PRIMARY KEY (symbol, ts)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS schema_meta (
        version INT,
        applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """,
]


def connect(database: str) -> duckdb.DuckDBPyConnection:
    """Connect to DuckDB database, creating parent directory if necessary."""
    db_path = Path(database)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))


def initialise(database: str) -> None:
    """Ensure schema exists and record schema version."""
    conn = connect(database)
    try:
        for statement in CREATE_STATEMENTS:
            conn.execute(statement)
        version = conn.execute("SELECT MAX(version) FROM schema_meta").fetchone()
        if not version or version[0] is None or version[0] < SCHEMA_VERSION:
            LOGGER.info("Updating schema version to %s", SCHEMA_VERSION)
            conn.execute("INSERT INTO schema_meta (version) VALUES (?)", [SCHEMA_VERSION])
    finally:
        conn.close()


def record_artifact(conn: duckdb.DuckDBPyConnection, name: str, path: str, version: str, meta: dict) -> None:
    """Insert or update an artifact entry."""
    conn.execute(
        """
        INSERT INTO artifacts (name, path, version, created, meta)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP, ?)
        """,
        [name, path, version, json.dumps(meta)],
    )


def get_artifact(conn: duckdb.DuckDBPyConnection, name: str, version: Optional[str] = None) -> Optional[dict]:
    """Retrieve artifact metadata."""
    if version:
        query = "SELECT name, path, version, created, meta FROM artifacts WHERE name = ? AND version = ? ORDER BY created DESC LIMIT 1"
        params = [name, version]
    else:
        query = "SELECT name, path, version, created, meta FROM artifacts WHERE name = ? ORDER BY created DESC LIMIT 1"
        params = [name]
    row = conn.execute(query, params).fetchone()
    if not row:
        return None
    return {
        "name": row[0],
        "path": row[1],
        "version": row[2],
        "created": row[3],
        "meta": json.loads(row[4]),
    }
