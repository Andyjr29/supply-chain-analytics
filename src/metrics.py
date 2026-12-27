"""KPIs supply chain, segmentation ABC/XYZ et simulateur de stocks (DataCo)."""

from datetime import date, timedelta

import numpy as np
import polars as pl

SKU = "Product Name"
DATE_COL = "order date (DateOrders)"
CANCELLED_STATUS = ["CANCELED", "SUSPECTED_FRAUD"]


# --- Préparation ---------------------------------------------------------------
def add_flags(df: pl.DataFrame) -> pl.DataFrame:
    """Ajoute order_date, on_time et in_full (proxy : commande non annulée)."""
    return df.with_columns(
        order_date=pl.col(DATE_COL).str.to_datetime("%m/%d/%Y %H:%M").dt.date(),
        on_time=pl.col("Days for shipping (real)") <= pl.col("Days for shipment (scheduled)"),
        in_full=~(
            pl.col("Order Status").is_in(CANCELLED_STATUS)
            | (pl.col("Delivery Status") == "Shipping canceled")
        ),
    )


# --- KPIs de service et de marge ----------------------------------------------
def service_kpis(df: pl.DataFrame, by: str | None = None) -> pl.DataFrame:
    """OTIF et retard au grain commande ; CA et marge au grain ligne (hors annulations)."""
    dim = [by] if by else []
    orders = df.group_by(["Order Id", *dim]).agg(
        on_time=pl.col("on_time").all(), in_full=pl.col("in_full").all()
    )
    service = [
        pl.len().alias("commandes"),
        (pl.col("on_time") & pl.col("in_full")).mean().alias("otif"),
        (~pl.col("on_time")).filter(pl.col("in_full")).mean().alias("taux_retard"),
    ]
    money = [
        pl.col("Order Item Total").filter(pl.col("in_full")).sum().alias("ca"),
        pl.col("Order Profit Per Order").filter(pl.col("in_full")).sum().alias("marge"),
    ]
    if by:
        out = orders.group_by(by).agg(service).join(df.group_by(by).agg(money), on=by)
    else:
        out = pl.concat([orders.select(service), df.select(money)], how="horizontal")
    out = out.with_columns(
        taux_marge=pl.when(pl.col("ca") > 0).then(pl.col("marge") / pl.col("ca"))
    )
    return out.sort("ca", descending=True)


# --- Demande -------------------------------------------------------------------
def demand_grid(df: pl.DataFrame, end: date, every: str) -> pl.DataFrame:
    """Demande par SKU et période, zéros inclus depuis la première vente du SKU."""
    valid = df.filter(pl.col("in_full") & (pl.col("order_date") < end)).with_columns(
        periode=pl.col("order_date").dt.truncate(every)
    )
    qty = valid.group_by(SKU, "periode").agg(
        qte=pl.col("Order Item Quantity").sum(), ca=pl.col("Order Item Total").sum()
    )
    periods = pl.date_range(
        valid["periode"].min(), end - timedelta(days=1), interval=every, eager=True
    ).alias("periode")
    return (
        qty.group_by(SKU)
        .agg(debut=pl.col("periode").min())
        .join(periods.to_frame(), how="cross")
        .filter(pl.col("periode") >= pl.col("debut"))
        .join(qty, on=[SKU, "periode"], how="left")
        .with_columns(pl.col("qte", "ca").fill_null(0))
        .drop("debut")
        .sort(SKU, "periode")
    )


# --- Segmentation ABC/XYZ ------------------------------------------------------
def abc_xyz(
    monthly: pl.DataFrame,
    a_max: float = 0.80,
    b_max: float = 0.95,
    x_max: float = 0.5,
    y_max: float = 1.0,
    min_months: int = 6,
) -> pl.DataFrame:
    """ABC sur le CA cumulé, XYZ sur le CV mensuel (historique court classé Z)."""
    stats = monthly.group_by(SKU).agg(
        ca=pl.col("ca").sum(),
        qte=pl.col("qte").sum(),
        n_mois=pl.len(),
        moyenne=pl.col("qte").mean(),
        ecart_type=pl.col("qte").std(ddof=0),
    )
    return (
        stats.sort(["ca", SKU], descending=[True, False])
        .with_columns(
            part_ca=pl.col("ca") / pl.col("ca").sum(),
            cv=pl.col("ecart_type") / pl.col("moyenne"),
            historique_court=pl.col("n_mois") < min_months,
        )
        # Part cumulée AVANT le SKU : celui qui franchit le seuil reste dans la classe haute
        .with_columns(cumul_avant=pl.col("part_ca").cum_sum() - pl.col("part_ca"))
        .with_columns(
            abc=pl.when(pl.col("cumul_avant") < a_max).then(pl.lit("A"))
            .when(pl.col("cumul_avant") < b_max).then(pl.lit("B"))
            .otherwise(pl.lit("C")),
            xyz=pl.when(pl.col("historique_court")).then(pl.lit("Z"))
            .when(pl.col("cv") <= x_max).then(pl.lit("X"))
            .when(pl.col("cv") <= y_max).then(pl.lit("Y"))
            .otherwise(pl.lit("Z")),
        )
        .with_columns(segment=pl.col("abc") + pl.col("xyz"))
        .drop("cumul_avant")
    )


# --- Simulateur de stocks ------------------------------------------------------
def simulate_stock(
    demand: np.ndarray,
    lead_time: int = 7,
    review: int = 14,
    z: float = 1.65,
    window: int = 28,
    overstock_days: int = 45,
) -> dict:
    """Politique (s, S) journalière, ventes perdues, paramètres tirés du passé seul.

    Les `window` premiers jours servent de chauffe et ne sont pas évalués.
    """
    n = len(demand)
    if n <= window:
        raise ValueError("Historique plus court que la fenêtre de chauffe")
    on_hand, pipeline = None, {}
    served = rupture = overstock = 0
    trace = []
    for t in range(window, n):
        past = demand[t - window : t]  # exclut le jour t : pas de fuite
        mu, sigma = past.mean(), past.std()
        s = np.ceil(mu * lead_time + z * sigma * np.sqrt(lead_time))
        big_s = np.ceil(s + mu * review)
        if on_hand is None:
            on_hand = big_s
        on_hand += pipeline.pop(t, 0)
        sold = min(on_hand, demand[t])
        on_hand -= sold
        served += sold
        rupture += int(demand[t] > sold)
        overstock += int(on_hand > mu * overstock_days)
        position = on_hand + sum(pipeline.values())
        if position <= s and big_s > position:
            pipeline[t + lead_time] = pipeline.get(t + lead_time, 0) + big_s - position
        trace.append(on_hand)
    return {
        "jours": n - window,
        "unites_demandees": float(demand[window:].sum()),
        "unites_servies": float(served),
        "jours_rupture": rupture,
        "jours_surstock": overstock,
        "stock_moyen": float(np.mean(trace)),
        "trace": trace,
    }


def stock_by_sku(daily: pl.DataFrame, window: int = 28, **params) -> pl.DataFrame:
    """Simule chaque SKU ; ignore ceux dont l'historique est trop court."""
    rows = []
    for (sku,), group in daily.group_by([SKU], maintain_order=True):
        demand = group.sort("periode")["qte"].to_numpy().astype(float)
        if len(demand) > window:
            res = simulate_stock(demand, window=window, **params)
            res.pop("trace")
            rows.append({SKU: sku, **res})
    return pl.DataFrame(rows)


def stock_kpis(sim: pl.DataFrame, by: str | None = None) -> pl.DataFrame:
    """Rupture, surstock (% de jours-SKU), taux de service en unités et rotation annualisée."""
    aggs = [
        (pl.col("jours_rupture").sum() / pl.col("jours").sum()).alias("taux_rupture"),
        (pl.col("jours_surstock").sum() / pl.col("jours").sum()).alias("taux_surstock"),
        (pl.col("unites_servies").sum() / pl.col("unites_demandees").sum()).alias("fill_rate"),
        (
            (pl.col("unites_servies") * 365 / pl.col("jours")).sum()
            / pl.col("stock_moyen").sum()
        ).alias("rotation"),
    ]
    out = sim.group_by(by).agg(aggs) if by else sim.select(aggs)
    return out.fill_nan(None)
