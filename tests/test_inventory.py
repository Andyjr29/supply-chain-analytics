"""Tests des formules SS / ROP / EOQ et du simulateur."""

import numpy as np
import pytest

from src import inventory as inv


def test_safety_stock_formula():
    # L + R = 14 jours -> variance = 2 * 10² + (3 * 2)²
    assert inv.safety_stock(10, 3, 7, 2, 7, 1.645) == pytest.approx(1.645 * np.sqrt(236))


def test_safety_stock_increases_with_z_and_lead_variability():
    assert inv.safety_stock(10, 3, 7, z=2.0) > inv.safety_stock(10, 3, 7, z=1.0)
    assert inv.safety_stock(10, 3, 7, 2) > inv.safety_stock(10, 3, 7, 0)
    assert inv.safety_stock(10, 3, 7, z=0) == 0


def test_rop_and_eoq_formulas():
    assert inv.reorder_point(4, 3, 15, 7) == pytest.approx(55)
    assert inv.eoq(1000, 50, 20, 0.25) == pytest.approx(np.sqrt(20_000))


def test_zero_demand():
    assert inv.safety_stock(0, 0, 5) == 0
    assert inv.reorder_point(0, 5, 0) == 0
    assert inv.eoq(0, 50, 20, 0.25) == 0
    zeros = np.zeros(14)
    sim = inv.simulate_policy(zeros, zeros, zeros, zeros + 3, zeros, 0)
    assert sim["commandes"] == 0 and sim["perdues"] == 0 and sim["stock_moyen"] == 0


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_invalid_values_rejected(bad):
    with pytest.raises(ValueError):
        inv.safety_stock(bad, 1, 1)
    with pytest.raises(ValueError):
        inv.eoq(bad, 50, 20, 0.25)
    with pytest.raises(ValueError):
        inv.eoq(100, 50, 0, 0.25)


def test_simulator_counts_lost_sales_and_replenishes():
    demand = np.full(10, 5.0)
    none = np.zeros(10)
    empty = inv.simulate_policy(demand, none, none, none, demand, 12)
    assert empty["perdues"] == pytest.approx(38)
    stocked = inv.simulate_policy(demand, none + 20, none + 40, none + 1, demand, 20, 1)
    assert stocked["perdues"] == 0 and stocked["commandes"] >= 1


def test_run_policies_finite():
    item = {
        "unique_id": "a", "history": np.full(60, 2.0), "demand": np.full(28, 2.0),
        "forecast_day": np.full(28, 2.0), "sigma_week": 3.0,
        "lead_sample": np.array([2.0, 4.0]), "unit_cost": 10.0, "unit_margin": 4.0,
    }
    out = inv.run_policies([item])
    numeric = out.drop("unique_id").to_numpy().astype(float)
    assert np.isfinite(numeric).all()
