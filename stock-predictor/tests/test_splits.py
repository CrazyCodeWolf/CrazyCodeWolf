import pandas as pd

from src.data.splits import apply_split_labels, compute_per_symbol_split


def _make_prices(symbol: str, periods: int = 50):
    return pd.DataFrame(
        {
            "symbol": [symbol] * periods,
            "ts": pd.date_range("2024-01-01", periods=periods, freq="H"),
            "close": range(periods),
        }
    )


def test_split_respects_embargo():
    df = _make_prices("AAA", periods=30)
    split = compute_per_symbol_split(df, train_fraction=0.7, embargo_hours=2)
    labeled = apply_split_labels(df, split)
    embargo_rows = labeled[labeled["split"] == "embargo"]
    assert not embargo_rows.empty
    assert embargo_rows["ts"].min() > split.train_end
    assert embargo_rows["ts"].max() < split.val_start + pd.Timedelta(hours=split.embargo_hours)
