"""Typer CLI exposing core pipeline commands."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from omegaconf import OmegaConf

from src.data.ingest import HistoricalIngestor
from src.data.repository import MarketRepository
from src.features.build import FeatureBuildConfig, FeatureBuilder, save_feature_manifest
from src.features.scaling import PerSymbolScaler, ScalingConfig
from src.pipelines import evaluate as evaluate_pipeline
from src.pipelines import predict as predict_pipeline
from src.pipelines import refine_batch as refine_pipeline
from src.pipelines import train_batch as train_pipeline
from src.utils import io as io_utils
from src.utils import logging as logging_utils
from src.utils.seeds import set_all_seeds

app = typer.Typer(help="Stock predictor CLI")


def _load_configs(
    config_path: str = "configs/default.yaml",
    data_config_path: str = "configs/data.yaml",
):
    base_conf = OmegaConf.load(config_path)
    data_conf = OmegaConf.load(data_config_path)
    set_all_seeds(base_conf.seed)
    logging_utils.configure_logging(base_conf.logging.level, base_conf.logging.rich)
    logging_utils.init_mlflow(base_conf.mlflow.tracking_uri, base_conf.mlflow.experiment_name)
    return base_conf, data_conf


@app.command("ingest")
def ingest_command(
    symbols_file: Path = typer.Option(..., exists=True, readable=True),
    end: str = typer.Option(..., help="Cutoff date YYYY-MM-DD"),
    start: Optional[str] = typer.Option(None, help="Optional start date YYYY-MM-DD"),
    config_path: str = "configs/default.yaml",
    data_config_path: str = "configs/data.yaml",
) -> None:
    """Download historical data and populate DuckDB."""
    base_conf, data_conf = _load_configs(config_path, data_config_path)
    repo = MarketRepository(base_conf.data.duckdb_path)
    symbols = io_utils.read_symbols_file(symbols_file)
    ingestor = HistoricalIngestor(
        repository=repo,
        max_workers=data_conf.ingestion.max_workers,
        vendor_name=data_conf.ingestion.vendor,
    )
    start_dt = datetime.strptime(start, "%Y-%m-%d") if start else datetime.strptime(data_conf.ingestion.start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    ingestor.ingest(symbols, end=end_dt, start=start_dt, chunk_days=data_conf.ingestion.chunk_days)


@app.command("featurize")
def featurize_command(
    symbols_file: Path = typer.Option(..., exists=True, readable=True),
    config_path: str = "configs/default.yaml",
    data_config_path: str = "configs/data.yaml",
) -> None:
    """Build and persist features for provided symbols."""
    base_conf, data_conf = _load_configs(config_path, data_config_path)
    repo = MarketRepository(base_conf.data.duckdb_path)
    symbols = io_utils.read_symbols_file(symbols_file)
    feature_builder = FeatureBuilder(
        FeatureBuildConfig(
            log_return_windows=data_conf.features.log_return_windows,
            momentum_windows=data_conf.features.momentum_windows,
            volatility_windows=data_conf.features.volatility_windows,
            realised_vol_window=data_conf.features.realized_vol_window,
            rsi_period=data_conf.features.rsi_period,
            macd=data_conf.features.macd,
            bollinger=data_conf.features.bollinger,
            adx_period=data_conf.features.adx_period,
            obv_window=data_conf.features.obv_window,
            fourier=data_conf.features.fourier,
            lags=data_conf.features.lags,
            quantile_clip=data_conf.features.quantile_clip,
            fill_method=data_conf.features.fill_method,
            horizons_hours=data_conf.features.horizons_hours,
            stl_config=data_conf.features.stl,
        )
    )
    scaler = PerSymbolScaler(
        ScalingConfig(
            type=data_conf.scaling.type,
            quantiles=data_conf.scaling.quantiles,
        )
    )
    manifest_path = Path(base_conf.data.manifest_path)
    feature_manifest = []
    label_manifest = {}
    for symbol in symbols:
        prices = repo.fetch_prices([symbol])
        if prices.empty:
            continue
        feature_df, feature_cols, label_cols = feature_builder.build(prices, symbol)
        if feature_df.empty:
            continue
        scaler.fit(symbol, feature_df, feature_cols)
        feature_df = scaler.transform(symbol, feature_df, feature_cols)
        if not feature_manifest:
            feature_manifest = feature_cols
            label_manifest = label_cols
            save_feature_manifest(manifest_path, feature_manifest, label_manifest)
        repo.upsert_features(feature_df, feature_manifest)
        io_utils.write_parquet(Path(base_conf.data.feature_store_path) / f"{symbol}.parquet", feature_df)
    scaler.to_disk(Path(base_conf.data.artifacts_path) / "scaler_precompute.joblib")


@app.command("train-batch")
def train_batch_command(
    batch_index: int = typer.Option(..., help="Batch index (1-based)"),
) -> None:
    """Train Model A and Model B on specified batch."""
    metrics = train_pipeline.train_batch(batch_index=batch_index)
    typer.echo(json.dumps(metrics, indent=2))


@app.command("refine-batch")
def refine_batch_command(
    batch_index: int = typer.Option(...),
    warm_start_from: str = typer.Option(..., help="Artifact version to warm start from (e.g., v1)"),
) -> None:
    """Fine-tune models on a subsequent batch."""
    metrics = refine_pipeline.refine_batch(batch_index=batch_index, warm_start_from=warm_start_from)
    typer.echo(json.dumps(metrics, indent=2))


@app.command("evaluate")
def evaluate_command(
    on: str = typer.Option("nasdaq", help="Evaluation scope: nasdaq | all"),
    start: Optional[str] = typer.Option(None),
    end: Optional[str] = typer.Option(None),
    version: Optional[str] = typer.Option(None, help="Artifact version (e.g., v2)"),
) -> None:
    """Run holdout evaluation and backtest."""
    metrics = evaluate_pipeline.evaluate(on=on, start=start, end=end, artifact_version=version)
    typer.echo(json.dumps(metrics, indent=2))


@app.command("predict")
def predict_command(
    symbol: str = typer.Option(...),
    horizon: str = typer.Option("1d"),
    version: Optional[str] = typer.Option(None),
    fetch_latest: bool = typer.Option(True, help="Fetch unseen data before predicting"),
) -> None:
    """Fetch latest unseen data and output predictions."""
    result = predict_pipeline.predict(
        symbol=symbol,
        horizon=horizon,
        artifact_version=version,
        fetch_latest=fetch_latest,
    )
    typer.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    app()
