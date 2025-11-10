import pandas as pd

from src.features.build import FeatureBuildConfig, FeatureBuilder


def _config():
    return FeatureBuildConfig(
        log_return_windows=[1, 2],
        momentum_windows=[1],
        volatility_windows=[2],
        realised_vol_window=2,
        rsi_period=3,
        macd={"fast": 3, "slow": 6, "signal": 3},
        bollinger={"window": 3, "num_std": 2.0},
        adx_period=3,
        obv_window=3,
        fourier={"periods": [24], "max_k": 1},
        lags=[1],
        quantile_clip={"lower": 0.1, "upper": 0.9},
        fill_method="ffill",
        horizons_hours={"classification": [1], "regression": [1]},
        stl_config={"period": 6, "seasonal": 3, "trend": 7, "robust": True},
    )


def _prices():
    hours = pd.date_range("2024-01-01", periods=20, freq="H")
    return pd.DataFrame(
        {
            "symbol": ["AAA"] * len(hours),
            "ts": hours,
            "open": (100 + pd.Series(range(len(hours)))).astype(float),
            "high": (101 + pd.Series(range(len(hours)))).astype(float),
            "low": (99 + pd.Series(range(len(hours)))).astype(float),
            "close": (100 + pd.Series(range(len(hours)))).astype(float),
            "volume": 1_000 + pd.Series(range(len(hours))) * 10,
        }
    )


def test_feature_build_is_time_causal():
    builder = FeatureBuilder(_config())
    base_prices = _prices()
    features_a, feature_cols, _ = builder.build(base_prices, "AAA")
    modified = base_prices.copy()
    modified.loc[modified.index[-1], "close"] += 50  # perturb last (future) row
    features_b, _, _ = builder.build(modified, "AAA")
    compared_cols = [col for col in feature_cols if not col.startswith("label_")]
    pd.testing.assert_series_equal(
        features_a.iloc[-2][compared_cols],
        features_b.iloc[-2][compared_cols],
        check_names=False,
    )
