"""Stock de sécurité, ROP, EOQ et simulation de politiques d'inventaire."""

import numpy as np
import polars as pl


def _check(**values: float) -> None:
    """Refuse les valeurs négatives, NaN ou infinies."""
    for name, value in values.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} doit être fini et positif ou nul : {value}")


# --- Formules ---------------------------------------------------------------------
def safety_stock(
    sigma_week: float,
    daily_demand: float,
    lead_mean: float,
    lead_std: float = 0.0,
    review_days: float = 7,
    z: float = 1.645,
) -> float:
    """SS = z · √( (L+R)/7 · σ_semaine² + d² · σ_L² ), délais en jours."""
    _check(sigma_week=sigma_week, daily_demand=daily_demand, lead_mean=lead_mean,
           lead_std=lead_std, review_days=review_days, z=z)
    variance = (lead_mean + review_days) / 7 * sigma_week**2 + (daily_demand * lead_std) ** 2
    return float(z * np.sqrt(variance))


def reorder_point(
    daily_demand: float, lead_mean: float, safety: float, review_days: float = 7
) -> float:
    """ROP = demande prévue sur délai + revue, plus stock de sécurité."""
    _check(daily_demand=daily_demand, lead_mean=lead_mean, safety=safety, review_days=review_days)
    return float(daily_demand * (lead_mean + review_days) + safety)


def eoq(annual_demand: float, order_cost: float, unit_cost: float, holding_rate: float) -> float:
    """EOQ = √(2·D·S / H), H = taux de possession × coût unitaire. 0 si demande nulle."""
    _check(annual_demand=annual_demand, order_cost=order_cost)
    if not (unit_cost > 0 and holding_rate > 0):
        raise ValueError("Coût unitaire et taux de possession doivent être positifs")
    return float(np.sqrt(2 * annual_demand * order_cost / (holding_rate * unit_cost)))


# --- Simulation -------------------------------------------------------------------
def simulate_policy(
    demand: np.ndarray,
    rop: np.ndarray,
    qty: np.ndarray,
    lead_times: np.ndarray,
    rate: np.ndarray,
    initial_stock: float,
    review_days: int = 7,
    overstock_days: int = 45,
) -> dict:
    """Politique (R, s, nQ) à ventes perdues. Tous les tableaux sont journaliers."""
    on_hand, pipeline = float(initial_stock), {}
    lost = stock_sum = 0.0
    orders = rupture = overstock = 0
    for t, d in enumerate(demand):
        on_hand += pipeline.pop(t, 0.0)
        sold = min(on_hand, d)
        on_hand -= sold
        lost += d - sold
        rupture += int(d > sold)
        overstock += int(on_hand > rate[t] * overstock_days)
        stock_sum += on_hand
        position = on_hand + sum(pipeline.values())
        if t % review_days == 0 and qty[t] > 0 and position <= rop[t]:
            amount = (np.floor((rop[t] - position) / qty[t]) + 1) * qty[t]
            arrival = t + max(int(lead_times[t]), 1)
            pipeline[arrival] = pipeline.get(arrival, 0.0) + amount
            orders += 1
    return {
        "jours": len(demand), "demande": float(np.sum(demand)), "perdues": float(lost),
        "commandes": orders, "jours_rupture": rupture, "jours_surstock": overstock,
        "stock_moyen": stock_sum / len(demand),
    }


def annual_costs(
    sim: dict, unit_cost: float, unit_margin: float, order_cost: float, holding_rate: float
) -> dict:
    """Coûts annualisés : possession, passation et marge perdue."""
    factor = 365 / sim["jours"]
    holding = sim["stock_moyen"] * unit_cost * holding_rate
    ordering = sim["commandes"] * order_cost * factor
    shortage = sim["perdues"] * unit_margin * factor
    return {"cout_stockage": holding, "cout_commande": ordering,
            "cout_rupture": shortage, "cout_total": holding + ordering + shortage}


# --- Application par produit ------------------------------------------------------
def run_policies(
    items: list[dict],
    z: float = 1.645,
    review_days: int = 7,
    order_cost: float = 50.0,
    holding_rate: float = 0.25,
    reference_cover: int = 56,
    lead_override: int | None = None,
    seed: int = 42,
) -> pl.DataFrame:
    """Simule référence et politique optimisée, avec les mêmes tirages de délai.

    Chaque item fournit : unique_id, demand (test), history (avant test), forecast_day
    (taux prévu par jour de test), sigma_week, lead_sample, unit_cost, unit_margin.
    """
    rows = []
    for i, it in enumerate(items):
        demand, rate, history = it["demand"], it["forecast_day"], it["history"]
        n = len(demand)
        sample = it["lead_sample"] if lead_override is None else np.array([lead_override])
        lead_mean, lead_std = float(sample.mean()), float(sample.std())
        leads = np.random.default_rng(seed + i).choice(sample, size=n)

        # Politique optimisée : prévision connue à l'origine de chaque bloc
        ss = np.array([safety_stock(it["sigma_week"], d, lead_mean, lead_std, review_days, z)
                       for d in rate])
        rop = np.array([np.ceil(reorder_point(d, lead_mean, s, review_days))
                        for d, s in zip(rate, ss)])
        qty = np.array([np.ceil(eoq(d * 365, order_cost, it["unit_cost"], holding_rate))
                        for d in rate])

        # Référence : moyenne des 28 jours précédents (jour courant exclu)
        full = np.concatenate([history, demand])
        start = len(history)
        ma = np.array([full[max(start + t - 28, 0) : start + t].mean() for t in range(n)])
        policies = {
            "ref": (np.ceil(ma * (lead_mean + review_days)), np.ceil(ma * reference_cover), ma),
            "opt": (rop, qty, rate),
        }

        row = {
            "unique_id": it["unique_id"], "delai_moyen": lead_mean, "delai_ecart": lead_std,
            "sigma_semaine": it["sigma_week"], "cout_unitaire": it["unit_cost"],
            "ss": float(np.ceil(ss[0])), "rop": float(rop[0]), "eoq": float(qty[0]),
        }
        for name, (s, q, expected) in policies.items():
            sim = simulate_policy(demand, s, q, leads, rate, np.ceil(s[0] + q[0] / 2), review_days)
            costs = annual_costs(
                sim, it["unit_cost"], it["unit_margin"], order_cost, holding_rate
            )
            row |= {f"{name}_{k}": v for k, v in (sim | costs).items()}
        row["gain_annuel"] = row["ref_cout_total"] - row["opt_cout_total"]
        rows.append(row)
    return pl.DataFrame(rows)


def summarize(results: pl.DataFrame, prefix: str) -> dict:
    """Agrège ruptures, surstocks, fill rate et coûts d'une politique."""
    def col(name: str) -> float:
        return results[f"{prefix}_{name}"].sum()

    demand = col("demande")
    return {
        "taux_rupture": col("jours_rupture") / col("jours"),
        "taux_surstock": col("jours_surstock") / col("jours"),
        "fill_rate": 1 - col("perdues") / demand if demand > 0 else 1.0,
        "cout_stockage": col("cout_stockage"),
        "cout_commande": col("cout_commande"),
        "cout_rupture": col("cout_rupture"),
        "cout_total": col("cout_total"),
    }
