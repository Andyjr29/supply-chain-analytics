"""Préparation des entrées du dashboard et textes de restitution."""

from datetime import timedelta

import numpy as np
import polars as pl

from src import metrics as m

CHECKLIST = [
    ("Stocks", "Stock physique, réservé et en transit", "Jour × SKU × entrepôt",
     "Mesurer les vraies ruptures et surstocks"),
    ("Demande", "Demande non servie et reliquats", "Jour × SKU × entrepôt",
     "Corriger la demande censurée par les ruptures"),
    ("Fournisseurs", "Dates de commande, promesse et réception, quantités reçues",
     "Ligne de commande d'achat", "Délai réel, sa variabilité et le vrai OTIF"),
    ("Coût de commande", "Passation, transport, réception, contrôle", "Commande × fournisseur",
     "Estimer S"),
    ("Coût de possession", "Capital, entreposage, assurance, obsolescence, casse",
     "SKU × an", "Estimer H"),
    ("Coût de rupture", "Marge perdue, pénalités, expédition urgente, clients perdus",
     "Événement de rupture", "Arbitrer le taux de service"),
    ("Contraintes", "Quantités minimales, colisage, capacité, péremption",
     "SKU × fournisseur × entrepôt", "Rendre les quantités commandables"),
    ("Politique actuelle", "Règles de réapprovisionnement et commandes passées",
     "SKU × entrepôt", "Remplacer la référence construite"),
]


def checklist_frame() -> pl.DataFrame:
    """Checklist terrain sous forme de table."""
    return pl.DataFrame(CHECKLIST, schema=["Domaine", "Donnée", "Granularité", "Usage"],
                        orient="row")


def build_simulator_inputs(
    df: pl.DataFrame, preds: pl.DataFrame, horizon: int, cost_ratio: float
) -> pl.DataFrame:
    """Entrées par SKU, construites comme à l'étape 4 (paramètres tirés d'avant le test)."""
    test = preds.filter(pl.col("split") == "test")
    test_start = test["ds"].min()
    test_end = test["ds"].max() + timedelta(weeks=1)
    valid = df.filter(pl.col("in_full"))
    sigma = (preds.filter(pl.col("split") == "validation")
             .group_by("unique_id")
             .agg(sigma_week=((pl.col("Selection") - pl.col("y")) ** 2).mean().sqrt()))
    info = (valid.filter(pl.col("order_date") < test_start)
            .group_by(m.SKU)
            .agg(price=pl.col("Product Price").median(),
                 lead_sample=pl.col("Days for shipping (real)"))
            .rename({m.SKU: "unique_id"})
            .join(sigma, on="unique_id"))
    daily = m.demand_grid(valid, test_end, "1d")

    rows = []
    for row in info.sort("unique_id").iter_rows(named=True):
        sku = row["unique_id"]
        series = daily.filter(pl.col(m.SKU) == sku).sort("periode")
        rate = test.filter(pl.col("unique_id") == sku).sort("ds")["Selection"].to_numpy()
        day_rate = np.repeat(rate / 7, 7)
        history = series.filter(pl.col("periode") < test_start)["qte"]
        demand = series.filter(pl.col("periode") >= test_start)["qte"]
        assert len(demand) == len(day_rate) == len(rate) * 7 and len(rate) % horizon == 0
        rows.append({
            "unique_id": sku,
            "history": history.cast(pl.Float64).to_list(),
            "demand": demand.cast(pl.Float64).to_list(),
            "forecast_day": day_rate.tolist(),
            "sigma_week": row["sigma_week"],
            "lead_sample": [float(v) for v in row["lead_sample"]],
            "unit_cost": row["price"] * cost_ratio,
            "unit_margin": row["price"] * (1 - cost_ratio),
        })
    return pl.DataFrame(rows)


def to_items(inputs: pl.DataFrame, shortage_multiplier: float = 1.0) -> list[dict]:
    """Convertit la table en items pour `inventory.run_policies`."""
    arrays = ["history", "demand", "forecast_day", "lead_sample"]
    return [
        row | {k: np.array(row[k], dtype=float) for k in arrays}
        | {"unit_margin": row["unit_margin"] * shortage_multiplier}
        for row in inputs.iter_rows(named=True)
    ]


def summary_markdown(p2: dict, p3: dict, p4: dict) -> str:
    """Résumé chiffré et données à collecter."""
    g, totals = p2["global"], p4["totals"]
    sel, base = p3["test_global"]["Selection"], p3["test_global"]["SeasonalNaive"]
    gains = p3["gains_test"]
    best = p3["best_simple_baseline"]
    ref, opt = p4["reference"], p4["optimized"]
    checklist = "\n".join(f"- [ ] **{d}** : {what} ({grain})" for d, what, grain, _ in CHECKLIST)
    return f"""# Résumé exécutif

## Service (historique DataCo)
- OTIF (proxy) : {g['otif']:.1%} ; taux de retard : {g['taux_retard']:.1%}
- Taux de marge : {g['taux_marge']:.1%}

## Prévision (test, horizon {p3['horizon_weeks']} semaines)
- Sélection ABC/XYZ : WAPE {sel['wape']:.1%}, MAE {sel['mae']:.2f}
- SeasonalNaive : WAPE {base['wape']:.1%}, MAE {base['mae']:.2f}
- Réduction du WAPE vs SeasonalNaive : {gains['SeasonalNaive']['wape']:+.1%}
- Réduction du WAPE vs meilleure baseline simple ({best}) : {gains[best]['wape']:+.1%}

## Inventaire (simulation)
- Stock de sécurité total : {totals['ss_units']:,.0f} unités ; ROP cumulé : {totals['rop_units']:,.0f} ; EOQ médiane : {totals['eoq_median']:,.0f}
- Jours-SKU en rupture : {ref['taux_rupture']:.1%} → {opt['taux_rupture']:.1%}
- Jours-SKU en surstock : {ref['taux_surstock']:.1%} → {opt['taux_surstock']:.1%}
- Gain annuel simulé : {p4['annual_gain_simulated']:,.0f} € ({p4['gain_pct']:+.1%}) ; négatif = surcoût
- Extrapolation illustrative sur 5 M€/an : {p4['illustrative_extrapolation_on_5M']:,.0f} €

Le gain est mesuré face à une référence construite. Il ne démontre pas une économie réelle sur les 5 M€.

## Données réelles à collecter
{checklist}
"""
