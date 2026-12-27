"""Tests des entrées du simulateur."""

import numpy as np
import polars as pl

from src import reporting as r


def test_to_items_scales_shortage_only():
    inputs = pl.DataFrame([{
        "unique_id": "a", "history": [1.0], "demand": [2.0], "forecast_day": [2.0],
        "sigma_week": 1.0, "lead_sample": [3.0], "unit_cost": 7.0, "unit_margin": 3.0,
    }])
    item = r.to_items(inputs, shortage_multiplier=2.0)[0]
    assert item["unit_margin"] == 6.0 and item["unit_cost"] == 7.0
    assert isinstance(item["demand"], np.ndarray)


def test_checklist_covers_required_data():
    domains = set(r.checklist_frame()["Domaine"])
    assert {"Stocks", "Fournisseurs", "Coût de commande", "Coût de possession",
            "Coût de rupture"} <= domains
