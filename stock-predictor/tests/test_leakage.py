import pandas as pd

from src.features.scaling import PerSymbolScaler, ScalingConfig


def test_scaler_fits_on_train_only():
    scaler = PerSymbolScaler(ScalingConfig(type="standard"))
    train_df = pd.DataFrame(
        {
            "symbol": ["AAA"] * 5,
            "ts": pd.date_range("2024-01-01", periods=5, freq="H"),
            "feat": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    val_df = pd.DataFrame(
        {
            "symbol": ["AAA"] * 3,
            "ts": pd.date_range("2024-01-01", periods=3, freq="H"),
            "feat": [5.0, 5.0, 5.0],
        }
    )
    scaler.fit("AAA", train_df, ["feat"])
    transformed_val = scaler.transform("AAA", val_df, ["feat"])
    assert transformed_val["feat"].mean() > 0.0, "Val data should not be centered if scaler fitted only on train"
