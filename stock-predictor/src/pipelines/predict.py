"""Inference pipeline for individual symbols."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from omegaconf import OmegaConf

from src.data.fetch_latest import LatestDataFetcher
from src.data.repository import MarketRepository
from src.features.build import FeatureBuildConfig, FeatureBuilder, load_feature_manifest
from src.features.scaling import PerSymbolScaler
from src.models.model_a_direction import ModelADirection
from src.models.model_b_price import ModelBPrice
from src.utils import logging as logging_utils
from src.utils.seeds import set_all_seeds

LOGGER = logging.getLogger(__name__)


def predict(
    symbol: str,
    horizon: str = "1d",
    config_path: str = "configs/default.yaml",
    data_config_path: str = "configs/data.yaml",
    model_a_config_path: str = "configs/model_a.yaml",
    model_b_config_path: str = "configs/model_b.yaml",
    artifact_version: Optional[str] = None,
    fetch_latest: bool = True,
) -> Dict[str, float]:
    """Produce predictions for a single symbol using latest unseen data."""
    base_conf = OmegaConf.load(config_path)
    data_conf = OmegaConf.load(data_config_path)
    _ = (model_a_config_path, model_b_config_path)

    set_all_seeds(base_conf.seed)
    logging_utils.configure_logging(base_conf.logging.level, base_conf.logging.rich)
    logging_utils.init_mlflow(base_conf.mlflow.tracking_uri, base_conf.mlflow.experiment_name)

    repo = MarketRepository(base_conf.data.duckdb_path)
    fetcher = LatestDataFetcher(repo)
    if fetch_latest:
        fetcher.fetch_and_store_holdout([symbol])
    holdout = fetcher.load_holdout(symbol)
    if holdout.empty:
        raise RuntimeError(f"No holdout data available for {symbol}.")

    manifest = load_feature_manifest(base_conf.data.manifest_path)
    feature_manifest = manifest["features"]
    label_manifest = manifest["labels"]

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
    features_df, _, _ = feature_builder.build(holdout, symbol, dropna=False)
    features_df = features_df.fillna(method="ffill").fillna(method="bfill")
    features_df = features_df.tail(1).reset_index(drop=True)

    artifact = repo.get_artifact("model_batch", artifact_version)
    if not artifact:
        raise ValueError("Model artifacts missing for prediction.")
    version = artifact["version"]
    batch_idx = int(version.replace("v", ""))
    scaler_path = Path(base_conf.data.artifacts_path) / f"scaler_batch_{batch_idx}.joblib"
    scaler = PerSymbolScaler.from_disk(scaler_path)
    if symbol in scaler.scalers:
        features_df = scaler.transform(symbol, features_df, feature_manifest)
    else:
        LOGGER.warning("Scaler missing for %s, using raw features.", symbol)

    for col in feature_manifest:
        if col not in features_df.columns:
            features_df[col] = 0.0

    model_dir = Path(artifact["path"])
    model_a = ModelADirection.load(model_dir / "model_a", device=base_conf.device)
    model_b = ModelBPrice.load(model_dir / "model_b", device=base_conf.device)

    teacher_outputs = model_a.predict_proba(features_df, feature_manifest)
    prediction_df, predictions = model_b.predict(
        features_df,
        feature_manifest,
        teacher_outputs,
        label_manifest["regression"],
    )

    horizon_key = f"label_b_{horizon}"
    if horizon_key not in label_manifest["regression"]:
        raise ValueError(f"Horizon {horizon} not available in regression outputs.")

    result = {
        "symbol": symbol,
        "timestamp": features_df["ts"].iloc[-1].isoformat(),
        "prob_up": float(teacher_outputs[f"prob_{horizon}"].iloc[-1]) if f"prob_{horizon}" in teacher_outputs else None,
        "logit": float(teacher_outputs[f"logit_{horizon}"].iloc[-1]) if f"logit_{horizon}" in teacher_outputs else None,
        "point_forecast": float(predictions[horizon][0.5][-1]),
    }
    for quantile, values in predictions[horizon].items():
        result[f"quantile_{quantile}"] = float(values[-1])
    return result
