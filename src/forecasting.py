"""Prévision hebdomadaire multi-séries avec backtesting à origine glissante."""

from datetime import date, timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from statsforecast import StatsForecast
from statsforecast.models import (
    ADIDA, TSB, AutoARIMA, AutoETS, CrostonOptimized, Naive, SeasonalNaive, WindowAverage,
)

from src import metrics as m

SEASON = 52
LAGS = (1, 2, 3, 4, 8, 12, 52)
BASELINES = ["SeasonalNaive", "Naive", "WindowAverage"]
INTERMITTENT = ["CrostonOptimized", "TSB", "ADIDA"]
MODELS = BASELINES + ["AutoETS", "AutoARIMA"] + INTERMITTENT + ["LightGBM"]


# --- Séries et découpage ---------------------------------------------------------
def weekly_series(df: pl.DataFrame, end: date) -> pl.DataFrame:
    """Demande par SKU sur semaines complètes (lundi), zéros inclus."""
    first_day = df["order_date"].min()
    first_week = first_day + timedelta(days=(7 - first_day.weekday()) % 7)
    end_week = end - timedelta(days=end.weekday())  # lundi exclu
    valid = df.filter(
        pl.col("in_full")
        & (pl.col("order_date") >= first_week)
        & (pl.col("order_date") < end_week)
    )
    grid = m.demand_grid(valid, end_week, "1w")
    return grid.select(
        unique_id=pl.col(m.SKU), ds=pl.col("periode"), y=pl.col("qte").cast(pl.Float64)
    )


def make_cutoffs(
    weekly: pl.DataFrame, horizon: int = 4, n_val: int = 3, n_test: int = 3
) -> dict[str, list[date]]:
    """Origines consécutives et sans chevauchement : validation puis test."""
    end = weekly["ds"].max() + timedelta(weeks=1)
    total = n_val + n_test
    cuts = [end - timedelta(weeks=horizon * (total - i)) for i in range(total)]
    return {"validation": cuts[:n_val], "test": cuts[n_val:]}


def segment_train(df: pl.DataFrame, cutoff: date) -> pl.DataFrame:
    """ABC/XYZ sur les seuls mois complets antérieurs à `cutoff`."""
    month_start = cutoff.replace(day=1)
    train = df.filter(pl.col("order_date") < month_start)
    return m.abc_xyz(m.demand_grid(train, month_start, "1mo"))


def adi(weekly: pl.DataFrame, cutoff: date) -> pl.DataFrame:
    """Intervalle moyen entre demandes (périodes / périodes non nulles) sur le train."""
    return (
        weekly.filter(pl.col("ds") < cutoff)
        .group_by("unique_id")
        .agg(adi=pl.len() / (pl.col("y") > 0).sum().clip(lower_bound=1))
    )


# --- LightGBM ----------------------------------------------------------------------
def make_features(history: np.ndarray, ds: date, sku_code: int) -> list[float]:
    """Features d'une semaine `ds` à partir des seules valeurs antérieures."""
    n = len(history)
    lags = [history[-k] if n >= k else np.nan for k in LAGS]
    rolling = [history[-w:].mean() if n else np.nan for w in (4, 12)]
    calendar = [ds.isocalendar()[1], ds.month]
    return [sku_code, n, *lags, *rolling, *calendar]


def lgbm_forecast(train: pl.DataFrame, horizon: int, cutoff: date) -> pl.DataFrame:
    """Modèle global entraîné sur le passé, prévision récursive."""
    series = {
        key[0]: (g["ds"].to_list(), g["y"].to_numpy())
        for key, g in train.sort("unique_id", "ds").group_by(["unique_id"], maintain_order=True)
    }
    X, y = [], []
    for code, (dates, values) in enumerate(series.values()):
        for t in range(1, len(values)):
            X.append(make_features(values[:t], dates[t], code))
            y.append(values[t])
    model = lgb.LGBMRegressor(
        objective="tweedie", n_estimators=300, learning_rate=0.03, num_leaves=31,
        min_child_samples=20, random_state=42, deterministic=True,
        force_col_wise=True, verbosity=-1,
    )
    model.fit(np.array(X), np.array(y), categorical_feature=[0])

    rows = []
    for code, (sku, (_, values)) in enumerate(series.items()):
        history = values.copy()
        for step in range(horizon):
            ds = cutoff + timedelta(weeks=step)
            pred = max(float(model.predict(np.array([make_features(history, ds, code)]))[0]), 0.0)
            history = np.append(history, pred)  # réinjecte la prévision, jamais le réel
            rows.append({"unique_id": sku, "ds": ds, "LightGBM": pred})
    return pl.DataFrame(rows)


# --- Modèles statistiques ----------------------------------------------------------
def stats_forecast(train: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """Baselines, ETS, ARIMA et modèles intermittents (StatsForecast)."""
    models = [
        SeasonalNaive(season_length=SEASON), Naive(), WindowAverage(window_size=4),
        AutoETS(season_length=1, model="ZZN"), AutoARIMA(season_length=1),
        CrostonOptimized(), TSB(alpha_d=0.2, alpha_p=0.2), ADIDA(),
    ]
    engine = StatsForecast(models=models, freq="W-MON", n_jobs=1, fallback_model=Naive())
    data = train.to_pandas()
    data["ds"] = pd.to_datetime(data["ds"])
    out = engine.forecast(df=data, h=horizon)
    if "unique_id" not in out.columns:
        out = out.reset_index()
    return pl.from_pandas(out).with_columns(
        pl.col("ds").cast(pl.Date), pl.col("unique_id").cast(pl.String)
    )


# --- Backtest ----------------------------------------------------------------------
def forecast_fold(weekly: pl.DataFrame, cutoff: date, horizon: int = 4) -> pl.DataFrame:
    """Prévisions d'une origine ; seules les lignes `ds < cutoff` entrent dans les modèles."""
    train = weekly.filter(pl.col("ds") < cutoff).sort("unique_id", "ds")
    preds = stats_forecast(train, horizon).join(
        lgbm_forecast(train, horizon, cutoff), on=["unique_id", "ds"]
    )
    # Sans 52 semaines d'historique, SeasonalNaive retombe sur Naive (signalé)
    missing = pl.col("SeasonalNaive").is_null() | pl.col("SeasonalNaive").is_nan()
    return preds.with_columns(
        snaive_repli=missing,
        SeasonalNaive=pl.when(missing).then(pl.col("Naive")).otherwise(pl.col("SeasonalNaive")),
    ).with_columns(
        [pl.col(c).fill_nan(None).fill_null(pl.col("Naive")).clip(lower_bound=0) for c in MODELS]
    ).with_columns(cutoff=pl.lit(cutoff))


def backtest(
    weekly: pl.DataFrame, cutoffs: dict[str, list[date]], horizon: int = 4
) -> pl.DataFrame:
    """Empile prévisions et réalisations de toutes les origines."""
    folds = [
        forecast_fold(weekly, c, horizon).with_columns(split=pl.lit(split))
        for split, cuts in cutoffs.items()
        for c in cuts
    ]
    return pl.concat(folds).join(weekly, on=["unique_id", "ds"], how="left")


# --- Évaluation --------------------------------------------------------------------
def evaluate(preds: pl.DataFrame, models: list[str], by: list[str] | None = None) -> pl.DataFrame:
    """WAPE, MAE et biais par modèle (et par groupe)."""
    keys = ["split", *(by or [])]
    long = preds.unpivot(
        on=models, index=[*keys, "y"], variable_name="model", value_name="forecast"
    )
    err = pl.col("forecast") - pl.col("y")
    total = pl.col("y").sum()
    return (
        long.group_by([*keys, "model"])
        .agg(
            wape=pl.when(total > 0).then(err.abs().sum() / total),
            mae=err.abs().mean(),
            biais=pl.when(total > 0).then(err.sum() / total),
            demande=total,
            n=pl.len(),
        )
        .sort([*keys, "wape"])
    )


def select_models(preds: pl.DataFrame, intermittent_ok: set[str]) -> dict[str, str]:
    """Meilleur WAPE de validation par segment (intermittents réservés aux Z éligibles)."""
    scores = evaluate(preds.filter(pl.col("split") == "validation"), MODELS, ["segment"])
    chosen = {}
    for segment in preds["segment"].unique().sort():
        allowed = [c for c in MODELS if c not in INTERMITTENT or segment in intermittent_ok]
        best = scores.filter(
            (pl.col("segment") == segment) & pl.col("model").is_in(allowed)
            & pl.col("wape").is_not_null()
        ).sort("wape", "model")
        chosen[segment] = best["model"][0] if best.height else "SeasonalNaive"
    return chosen


def apply_selection(preds: pl.DataFrame, chosen: dict[str, str]) -> pl.DataFrame:
    """Ajoute la colonne `Selection` : modèle retenu pour le segment de la série."""
    expr = pl.col("SeasonalNaive")
    for segment, model in chosen.items():
        expr = pl.when(pl.col("segment") == segment).then(pl.col(model)).otherwise(expr)
    return preds.with_columns(Selection=expr)
