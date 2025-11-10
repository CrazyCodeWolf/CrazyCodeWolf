"""Fine-tuning pipeline with replay buffer for subsequent batches."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
from omegaconf import OmegaConf

from src.data.repository import MarketRepository
from src.data.splits import apply_split_labels, compute_per_symbol_split
from src.features.build import FeatureBuildConfig, FeatureBuilder, save_feature_manifest, load_feature_manifest
from src.features.scaling import PerSymbolScaler, ScalingConfig
from src.models.model_a_direction import ModelAConfig, ModelADirection
from src.models.model_b_price import ModelBConfig, ModelBPrice
from src.pipelines.train_batch import _resolve_batch
from src.utils import io as io_utils
from src.utils import logging as logging_utils
from src.utils.seeds import set_all_seeds

LOGGER = logging.getLogger(__name__)


def refine_batch(
    batch_index: int,
    warm_start_from: str,
    config_path: str = "configs/default.yaml",
    data_config_path: str = "configs/data.yaml",
    model_a_config_path: str = "configs/model_a.yaml",
    model_b_config_path: str = "configs/model_b.yaml",
    replay_fraction: float = 0.1,
    symbols: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Fine-tune models on new batch with replay buffer from previous artifacts."""
    base_conf = OmegaConf.load(config_path)
    data_conf = OmegaConf.load(data_config_path)
    model_a_conf = OmegaConf.load(model_a_config_path)
    model_b_conf = OmegaConf.load(model_b_config_path)

    set_all_seeds(base_conf.seed)
    logging_utils.configure_logging(base_conf.logging.level, base_conf.logging.rich)
    logging_utils.init_mlflow(base_conf.mlflow.tracking_uri, base_conf.mlflow.experiment_name)

    repo = MarketRepository(base_conf.data.duckdb_path)
    all_symbols = symbols or repo.list_symbols()
    batch_symbols = _resolve_batch(all_symbols, batch_index, batch_size=300)
    if not batch_symbols:
        raise ValueError(f"No symbols resolved for batch index {batch_index}.")

    LOGGER.info("Refining batch %s with warm start %s", batch_index, warm_start_from)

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
    if manifest_path.exists():
        manifest = load_feature_manifest(manifest_path)
        feature_manifest = manifest["features"]
        label_manifest = manifest["labels"]
    else:
        feature_manifest = []
        label_manifest = {}

    batch_train_frames: List[pd.DataFrame] = []
    batch_val_frames: List[pd.DataFrame] = []

    feature_store_path = Path(base_conf.data.feature_store_path)
    feature_store_path.mkdir(parents=True, exist_ok=True)

    for symbol in batch_symbols:
        price_df = repo.fetch_prices([symbol])
        if price_df.empty:
            LOGGER.warning("Skipping %s due to empty price data.", symbol)
            continue
        feature_df, feature_cols, label_cols = feature_builder.build(price_df, symbol)
        split = compute_per_symbol_split(
            feature_df,
            train_fraction=data_conf.splits.train_fraction,
            embargo_hours=data_conf.splits.embargo_hours,
        )
        repo.upsert_split(symbol, split.train_end, split.val_start, data_conf.splits.embargo_hours)
        labeled = apply_split_labels(feature_df, split)
        train_df_symbol = labeled[labeled["split"] == "train"].copy()
        val_df_symbol = labeled[labeled["split"] == "val"].copy()
        if train_df_symbol.empty or val_df_symbol.empty:
            LOGGER.warning("Skipping %s due to insufficient train/val rows.", symbol)
            continue
        scaler.fit(symbol, train_df_symbol, feature_cols)
        train_df_symbol = scaler.transform(symbol, train_df_symbol, feature_cols)
        val_df_symbol = scaler.transform(symbol, val_df_symbol, feature_cols)

        if not feature_manifest:
            feature_manifest = feature_cols
            label_manifest = label_cols
            save_feature_manifest(manifest_path, feature_manifest, label_manifest)
        else:
            for col in feature_manifest:
                if col not in train_df_symbol.columns:
                    train_df_symbol[col] = 0.0
                    val_df_symbol[col] = 0.0

        repo.upsert_features(train_df_symbol, feature_manifest)
        io_utils.write_parquet(feature_store_path / f"{symbol}_train.parquet", train_df_symbol)
        io_utils.write_parquet(feature_store_path / f"{symbol}_val.parquet", val_df_symbol)
        ordered_cols = ["symbol", "ts"] + feature_manifest + label_manifest["classification"] + label_manifest["regression"]
        train_df_symbol = train_df_symbol[[col for col in ordered_cols + ["split"] if col in train_df_symbol.columns]]
        val_df_symbol = val_df_symbol[[col for col in ordered_cols + ["split"] if col in val_df_symbol.columns]]
        batch_train_frames.append(train_df_symbol.assign(symbol=symbol))
        batch_val_frames.append(val_df_symbol.assign(symbol=symbol))

    if not batch_train_frames or not batch_val_frames:
        raise RuntimeError("Insufficient data accumulated for refinement.")

    # Replay from previous batch
    artifact = repo.get_artifact("model_batch", warm_start_from)
    replay_symbols = artifact["meta"].get("symbols", []) if artifact else []
    replay_rows = []
    if replay_symbols:
        sample_size = max(1, int(len(replay_symbols) * replay_fraction))
        sample_size = min(sample_size, len(replay_symbols))
        for sym in random.sample(replay_symbols, k=sample_size):
            path = feature_store_path / f"{sym}_train.parquet"
            if path.exists():
                replay_rows.append(pd.read_parquet(path))
    if replay_rows:
        LOGGER.info("Adding %s rows from replay buffer.", sum(len(df) for df in replay_rows))
        batch_train_frames.extend(replay_rows)

    train_df = pd.concat(batch_train_frames, ignore_index=True).reset_index(drop=True)
    val_df = pd.concat(batch_val_frames, ignore_index=True).reset_index(drop=True)

    model_a = ModelADirection(
        ModelAConfig(
            model_type=model_a_conf.model.type,
            horizons=model_a_conf.outputs.horizons,
            lightgbm_params=model_a_conf.model.lightgbm_params,
            hidden_channels=model_a_conf.model.hidden_channels,
            kernel_size=model_a_conf.model.kernel_size,
            dropout=model_a_conf.model.dropout,
            num_heads=model_a_conf.model.num_heads,
            calibration=model_a_conf.model.calibration,
            loss_weights=model_a_conf.training.loss_weights,
            pos_weight=model_a_conf.training.pos_weight,
            label_smoothing=model_a_conf.training.label_smoothing,
            max_grad_norm=model_a_conf.training.max_grad_norm,
        ),
        device=base_conf.device,
    )
    metrics_a = model_a.fit(train_df, val_df, feature_manifest, label_manifest)
    teacher_train = model_a.predict_proba(train_df, feature_manifest)
    teacher_val = model_a.predict_proba(val_df, feature_manifest)

    model_b = ModelBPrice(
        ModelBConfig(
            model_type=model_b_conf.model.type,
            hidden_dims=model_b_conf.model.hidden_dims,
            dropout=model_b_conf.model.dropout,
            activation=model_b_conf.model.activation,
            lightgbm_params=model_b_conf.model.lightgbm_params,
            quantile_levels=model_b_conf.model.quantile_levels,
            distillation=model_b_conf.model.distillation,
            loss=model_b_conf.training.loss,
            delta=model_b_conf.training.delta,
            max_grad_norm=model_b_conf.training.max_grad_norm,
        ),
        device=base_conf.device,
    )
    metrics_b = model_b.fit(
        train_df,
        val_df,
        feature_manifest,
        label_manifest["regression"],
        teacher_train_outputs=teacher_train,
        teacher_val_outputs=teacher_val,
    )

    scaler_path = Path(base_conf.data.artifacts_path) / f"scaler_batch_{batch_index}.joblib"
    scaler.to_disk(scaler_path)
    model_dir = Path(base_conf.data.artifacts_path) / f"model_batch_{batch_index}"
    model_a.save(model_dir / "model_a")
    model_b.save(model_dir / "model_b")
    repo.record_artifact(
        name="model_batch",
        path=str(model_dir),
        version=f"v{batch_index}",
        meta={
            "batch_index": batch_index,
            "symbols": batch_symbols,
            "warm_start": warm_start_from,
            "metrics_a": metrics_a,
            "metrics_b": metrics_b,
        },
    )
    return {"model_a": metrics_a, "model_b": metrics_b}
