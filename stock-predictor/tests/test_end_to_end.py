import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from src.data.repository import MarketRepository
from src.pipelines import evaluate as evaluate_pipeline
from src.pipelines import predict as predict_pipeline
from src.pipelines import train_batch as train_pipeline


def _make_prices(symbol: str, periods: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    base = 100 + rng.standard_normal(periods).cumsum()
    return pd.DataFrame(
        {
            "symbol": [symbol] * periods,
            "ts": pd.date_range("2024-01-01", periods=periods, freq="H"),
            "open": base + rng.normal(scale=0.5, size=periods),
            "high": base + rng.normal(scale=1.0, size=periods),
            "low": base - rng.normal(scale=1.0, size=periods),
            "close": base + rng.normal(scale=0.2, size=periods),
            "volume": rng.integers(1_000, 5_000, size=periods),
        }
    )


@pytest.fixture
def temp_configs(tmp_path: Path):
    project_root = Path(__file__).resolve().parents[1]
    default_conf = OmegaConf.load(project_root / "configs/default.yaml")
    data_conf = OmegaConf.load(project_root / "configs/data.yaml")
    model_a_conf = OmegaConf.load(project_root / "configs/model_a.yaml")
    model_b_conf = OmegaConf.load(project_root / "configs/model_b.yaml")
    eval_conf = OmegaConf.load(project_root / "configs/eval.yaml")

    default_conf.data.duckdb_path = str(tmp_path / "db" / "market.duckdb")
    default_conf.data.feature_store_path = str(tmp_path / "data" / "features")
    default_conf.data.artifacts_path = str(tmp_path / "data" / "artifacts")
    default_conf.data.raw_path = str(tmp_path / "data" / "raw")
    default_conf.data.manifest_path = str(tmp_path / "data" / "artifacts" / "feature_manifest.json")

    data_conf.index_symbol = "SYM0"
    data_conf.scaling.type = "standard"
    data_conf.features.lags = [1]
    data_conf.features.horizons_hours.classification = [1]
    data_conf.features.horizons_hours.regression = [1]

    tmp_path.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(default_conf, tmp_path / "default.yaml")
    OmegaConf.save(data_conf, tmp_path / "data.yaml")
    OmegaConf.save(model_a_conf, tmp_path / "model_a.yaml")
    OmegaConf.save(model_b_conf, tmp_path / "model_b.yaml")
    OmegaConf.save(eval_conf, tmp_path / "eval.yaml")
    return tmp_path


def test_full_pipeline_runs(temp_configs: Path):
    default_yaml = temp_configs / "default.yaml"
    data_yaml = temp_configs / "data.yaml"
    model_a_yaml = temp_configs / "model_a.yaml"
    model_b_yaml = temp_configs / "model_b.yaml"

    repo = MarketRepository(str(temp_configs / "db" / "market.duckdb"))
    symbols = ["SYM0", "SYM1", "SYM2"]
    for sym in symbols:
        repo.upsert_prices(_make_prices(sym))
        repo.upsert_meta(sym, pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-03"), "synthetic", "UTC")

    metrics = train_pipeline.train_batch(
        batch_index=1,
        config_path=str(default_yaml),
        data_config_path=str(data_yaml),
        model_a_config_path=str(model_a_yaml),
        model_b_config_path=str(model_b_yaml),
        symbols=symbols,
    )
    assert "model_a" in metrics and "model_b" in metrics

    eval_metrics = evaluate_pipeline.evaluate(
        on="nasdaq",
        artifact_version="v1",
        config_path=str(default_yaml),
        data_config_path=str(data_yaml),
        eval_config_path=str(temp_configs / "eval.yaml") if (temp_configs / "eval.yaml").exists() else "configs/eval.yaml",
    )
    assert "classification" in eval_metrics

    holdout = repo.fetch_prices(["SYM0"]).tail(5).copy()
    holdout["fetched_at"] = pd.Timestamp("2024-01-04")
    repo.upsert_holdout(holdout)

    prediction = predict_pipeline.predict(
        symbol="SYM0",
        horizon="1d",
        config_path=str(default_yaml),
        data_config_path=str(data_yaml),
        artifact_version="v1",
        fetch_latest=False,
    )
    assert prediction["symbol"] == "SYM0"
    assert "point_forecast" in prediction
