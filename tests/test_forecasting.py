"""Tests anti-leakage, découpage, horizons et métriques."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src import forecasting as f
from src import metrics as m

START = date(2015, 1, 5)


@pytest.fixture(scope="module")
def weekly() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    return pl.DataFrame([
        {"unique_id": sku, "ds": START + timedelta(weeks=t), "y": float(rng.poisson(lam))}
        for sku, lam in [("a", 20), ("b", 5), ("c", 0.3)] for t in range(90)
    ])


@pytest.fixture(scope="module")
def cutoff(weekly) -> date:
    return f.make_cutoffs(weekly)["validation"][0]


@pytest.fixture(scope="module")
def fold(weekly, cutoff) -> pl.DataFrame:
    return f.forecast_fold(weekly, cutoff)


def test_split_is_chronological(weekly):
    cuts = f.make_cutoffs(weekly)
    ordered = cuts["validation"] + cuts["test"]
    assert all(b - a == timedelta(weeks=4) for a, b in zip(ordered, ordered[1:]))
    assert ordered[-1] + timedelta(weeks=4) == weekly["ds"].max() + timedelta(weeks=1)


def test_horizon_alignment(fold, cutoff):
    expected = [cutoff + timedelta(weeks=k) for k in range(4)]
    for _, group in fold.group_by("unique_id"):
        assert sorted(group["ds"].to_list()) == expected


def test_forecasts_non_negative_and_complete(fold):
    for model in f.MODELS:
        assert fold[model].null_count() == 0
        assert not fold[model].is_nan().any()
        assert fold[model].min() >= 0


def test_no_temporal_leakage(weekly, cutoff, fold):
    # Modifier le futur ne doit changer aucune prévision
    changed = weekly.with_columns(
        y=pl.when(pl.col("ds") >= cutoff).then(pl.col("y") * 50 + 7).otherwise(pl.col("y"))
    )
    assert_frame_equal(
        f.forecast_fold(changed, cutoff).sort("unique_id", "ds"),
        fold.sort("unique_id", "ds"),
    )


def test_abc_xyz_uses_train_only():
    days = [date(2016, 1, 1) + timedelta(days=i) for i in range(0, 500, 5)]
    df = pl.DataFrame({
        m.SKU: ["a" if i % 3 else "b" for i in range(len(days))],
        "order_date": days,
        "in_full": [True] * len(days),
        "Order Item Quantity": [2] * len(days),
        "Order Item Total": [10.0] * len(days),
    })
    cut = date(2016, 12, 12)
    changed = df.with_columns(
        pl.when(pl.col("order_date") >= cut).then(pl.col("Order Item Total") * 100)
        .otherwise(pl.col("Order Item Total")).alias("Order Item Total")
    )
    assert_frame_equal(f.segment_train(df, cut), f.segment_train(changed, cut))


def test_wape_mae_values():
    preds = pl.DataFrame({"split": ["test"] * 2, "y": [10.0, 0.0], "M": [8.0, 3.0]})
    row = f.evaluate(preds, ["M"]).row(0, named=True)
    assert row["wape"] == pytest.approx(0.5)
    assert row["mae"] == pytest.approx(2.5)
    assert row["biais"] == pytest.approx(0.1)
