"""Tests des KPIs, de la segmentation ABC/XYZ et du simulateur."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from src import metrics as m


@pytest.fixture
def orders() -> pl.DataFrame:
    # 4 commandes : à l'heure, en retard, annulée, à l'heure
    return m.add_flags(pl.DataFrame({
        "Order Id": [1, 2, 3, 4],
        "order date (DateOrders)": ["1/5/2017 10:00"] * 4,
        "Days for shipping (real)": [2, 6, 2, 4],
        "Days for shipment (scheduled)": [4, 4, 4, 4],
        "Order Status": ["COMPLETE", "COMPLETE", "CANCELED", "COMPLETE"],
        "Delivery Status": ["Advance shipping", "Late delivery",
                            "Shipping canceled", "Shipping on time"],
        "Order Item Total": [100.0, 50.0, 999.0, 50.0],
        "Order Profit Per Order": [10.0, -5.0, 99.0, 5.0],
        "Order Item Quantity": [1, 1, 1, 1],
        "Product Name": ["p"] * 4,
        "Shipping Mode": ["Standard", "Standard", "First", "First"],
    }))


def monthly(series: dict[str, tuple[float, list[int]]]) -> pl.DataFrame:
    rows = [{m.SKU: sku, "periode": date(2016, i + 1, 1), "qte": q, "ca": ca / len(qs)}
            for sku, (ca, qs) in series.items() for i, q in enumerate(qs)]
    return pl.DataFrame(rows)


def test_otif_values(orders):
    k = m.service_kpis(orders).row(0, named=True)
    assert k["otif"] == pytest.approx(0.5)
    assert k["taux_retard"] == pytest.approx(1 / 3)
    assert k["ca"] == pytest.approx(200.0)
    assert k["taux_marge"] == pytest.approx(0.05)


def test_otif_bounds_and_no_nan(orders):
    k = m.service_kpis(orders, "Shipping Mode")
    assert k["otif"].is_between(0, 1).all()
    assert sum(k.null_count().row(0)) == 0
    assert not k["taux_marge"].is_nan().any()


def test_abc_thresholds():
    out = m.abc_xyz(monthly({
        "a": (800.0, [5] * 6), "b": (150.0, [5] * 6), "c": (50.0, [5] * 6),
    }))
    assert dict(zip(out[m.SKU], out["abc"])) == {"a": "A", "b": "B", "c": "C"}


def test_xyz_thresholds_and_short_history():
    out = m.abc_xyz(monthly({
        "stable": (10.0, [10] * 6),
        "variable": (10.0, [2, 18, 2, 18, 2, 18]),   # CV = 0,8
        "erratique": (10.0, [0, 0, 0, 0, 0, 60]),
        "recent": (10.0, [10, 10]),
    }))
    assert dict(zip(out[m.SKU], out["xyz"])) == {
        "stable": "X", "variable": "Y", "erratique": "Z", "recent": "Z",
    }
    assert not out["cv"].is_nan().any()
    assert out["part_ca"].sum() == pytest.approx(1.0)


def test_demand_grid_fills_zeros(orders):
    daily = m.demand_grid(orders, date(2017, 1, 8), "1d")
    assert daily["qte"].to_list() == [3, 0, 0]


def test_simulator_bounds():
    demand = np.random.default_rng(0).poisson(3, 200).astype(float)
    res = m.simulate_stock(demand)
    assert 0 <= res["unites_servies"] <= res["unites_demandees"]
    assert 0 <= res["jours_rupture"] <= res["jours"]
    assert min(res["trace"]) >= 0


def test_simulator_no_leakage():
    demand = np.random.default_rng(1).poisson(3, 200).astype(float)
    changed = demand.copy()
    changed[120:] *= 10
    a, b = m.simulate_stock(demand), m.simulate_stock(changed)
    assert a["trace"][: 120 - 28] == b["trace"][: 120 - 28]
