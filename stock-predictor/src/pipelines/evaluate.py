"""Evaluation and backtest pipeline."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.repository import MarketRepository
from src.features.build import FeatureBuildConfig, FeatureBuilder, load_feature_manifest
from src.features.scaling import PerSymbolScaler
from src.models.model_a_direction import ModelADirection
from src.models.model_b_price import ModelBPrice
from src.models import train_utils
from src.utils import logging as logging_utils
from src.utils.seeds import set_all_seeds

LOGGER = logging.getLogger(__name__)


def evaluate(
    on: str = "all",
    start: Optional[str] = None,
    end: Optional[str] = None,
    artifact_version: Optional[str] = None,
    config_path: str = "configs/default.yaml",
    data_config_path: str = "configs/data.yaml",
    eval_config_path: str = "configs/eval.yaml",
) -> Dict[str, Dict[str, float]]:
    """Evaluate trained models on holdout period."""
    base_conf = OmegaConf.load(config_path)
    data_conf = OmegaConf.load(data_config_path)
    eval_conf = OmegaConf.load(eval_config_path)

    set_all_seeds(base_conf.seed)
    logging_utils.configure_logging(base_conf.logging.level, base_conf.logging.rich)
    logging_utils.init_mlflow(base_conf.mlflow.tracking_uri, base_conf.mlflow.experiment_name)

    repo = MarketRepository(base_conf.data.duckdb_path)
    artifact = repo.get_artifact("model_batch", artifact_version)
    if not artifact:
        raise ValueError("No model artifacts found to evaluate.")

    model_dir = Path(artifact["path"])
    version = artifact["version"]
    batch_idx = int(version.replace("v", ""))
    scaler_path = Path(base_conf.data.artifacts_path) / f"scaler_batch_{batch_idx}.joblib"
    scaler = PerSymbolScaler.from_disk(scaler_path)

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

    if on == "nasdaq":
        symbols = [data_conf.index_symbol]
    else:
        symbols = artifact["meta"].get("symbols", repo.list_symbols())

    start_ts = pd.Timestamp(start) if start else None
    end_ts = pd.Timestamp(end) if end else None

    eval_frames: List[pd.DataFrame] = []
    for symbol in symbols:
        prices = repo.fetch_prices([symbol])
        if prices.empty:
            LOGGER.warning("No price data for %s during evaluation period.", symbol)
            continue
        feature_df, _, label_cols = feature_builder.build(prices, symbol)
        split = repo.fetch_split(symbol)
        if split:
            feature_df = feature_df[feature_df["ts"] > split["cutoff_val"]]
        if start_ts:
            feature_df = feature_df[feature_df["ts"] >= start_ts]
        if end_ts:
            feature_df = feature_df[feature_df["ts"] <= end_ts]
        if feature_df.empty:
            continue
        feature_df = feature_df.reset_index(drop=True)
        if symbol in scaler.scalers:
            feature_df = scaler.transform(symbol, feature_df, feature_manifest)
        else:
            LOGGER.warning("Scaler missing for %s; using raw features.", symbol)
        for col in feature_manifest:
            if col not in feature_df.columns:
                feature_df[col] = 0.0
        eval_frames.append(feature_df.assign(symbol=symbol))

    if not eval_frames:
        raise RuntimeError("No evaluation data constructed.")

    eval_df = pd.concat(eval_frames, ignore_index=True)
    eval_df = eval_df.sort_values("ts").reset_index(drop=True)

    model_a = ModelADirection.load(model_dir / "model_a", device=base_conf.device)
    model_b = ModelBPrice.load(model_dir / "model_b", device=base_conf.device)

    teacher_outputs = model_a.predict_proba(eval_df, feature_manifest)
    metrics: Dict[str, Dict[str, float]] = {"classification": {}, "regression": {}, "backtest": {}}

    # Classification metrics
    for label_col in label_manifest["classification"]:
        horizon = label_col.replace("label_a_", "")
        probs = teacher_outputs[f"prob_{horizon}"].values
        y_true = eval_df[label_col].values
        metrics["classification"][f"auc_{horizon}"] = train_utils.auc_score(y_true, probs)
        metrics["classification"][f"brier_{horizon}"] = train_utils.brier_score(y_true, probs)
        metrics["classification"][f"ap_{horizon}"] = train_utils.average_precision(y_true, probs)

    # Regression metrics
    preds_df, predictions = model_b.predict(eval_df, feature_manifest, teacher_outputs, label_manifest["regression"])
    for label_col in label_manifest["regression"]:
        horizon = label_col.replace("label_b_", "")
        median_preds = predictions[horizon][0.5]
        y_true = eval_df[label_col].values
        metrics["regression"][f"rmse_{horizon}"] = float(np.sqrt(np.mean((median_preds - y_true) ** 2)))
        metrics["regression"][f"mae_{horizon}"] = float(np.mean(np.abs(median_preds - y_true)))

    # Backtest simple long/short strategy on classification predictions (1d horizon)
    horizon = "1d"
    prob_col = f"prob_{horizon}"
    if prob_col in teacher_outputs:
        probs = teacher_outputs[prob_col].values
        returns = eval_df[f"label_b_{horizon}"].values
        threshold_long = eval_conf.evaluation.thresholds.long
        threshold_short = eval_conf.evaluation.thresholds.short
        positions = np.where(probs >= threshold_long, 1.0, np.where(probs <= threshold_short, -1.0, 0.0))
        pnl = positions * returns
        metrics["backtest"] = train_utils.compute_backtest_metrics(pnl, risk_free_rate=eval_conf.backtest.risk_free_rate)

    # Special NASDAQ report
    if on != "nasdaq" and data_conf.index_symbol in eval_df["symbol"].unique():
        ix_df = eval_df[eval_df["symbol"] == data_conf.index_symbol]
        ix_teacher = teacher_outputs.loc[ix_df.index]
        ix_metrics = {
            "auc_1d": train_utils.auc_score(ix_df["label_a_1d"].values, ix_teacher[prob_col].values),
            "mae_1d": float(
                np.mean(np.abs(predictions[horizon][0.5][ix_df.index] - ix_df[f"label_b_{horizon}"].values))
            ),
        }
        metrics["nasdaq"] = ix_metrics

    logging_utils.mlflow_log_metrics({f"{k}_{metric}": value for k, d in metrics.items() for metric, value in d.items()})
    return metrics
