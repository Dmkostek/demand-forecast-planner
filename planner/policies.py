"""Turning forecasts into stock decisions, and comparing them with today's rule.

A policy sets an **order-up-to level** for every product at the end of every week. Two families:

* *gut feel* (today): average weekly sales over the last 13 weeks, times the weeks to cover plus
  a fixed number of extra weeks of safety stock;
* *model*: an upper quantile of the forecast demand over the next four weeks. A high quantile
  keeps more stock than a low one, so the quantile is the "service dial".

Each policy is replayed over the test year against the **same true demand** (which the models
never saw), starting from the same stock and the same orders on their way. The replay uses the
engine in ``inventory.py``, including factory capacity, so the comparison is fair and measures
what a planner cares about: lost sales and money tied up in stock.

One simplification, stated in the README: the model forecasts use sales as recorded under the
old rule, even when a replayed policy would have sold a little more or less.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Settings
from .forecast import Panel
from .inventory import Run, World, gut_feel, kpis, run_inventory

GUT_COVER_WEEKS = [0, 1, 2, 3, 4, 6, 8]
MODEL_LEVELS = ["q50", "q70", "q80", "q90", "q95", "q98"]
MODEL_SCALES = [("q98", 1.15), ("q98", 1.3)]  # extend the dial beyond what the raw quantiles reach


def forecast_matrix(gb: pd.DataFrame, panel: Panel, name: str, s: Settings) -> np.ndarray:
    """Forecast of the model ``name`` as products x weeks, filled at each forecast origin."""
    m = np.full((len(panel.sku), s.weeks), np.nan)
    g = gb[gb.model == name]
    idx = pd.Series(range(len(panel.sku)), index=panel.sku)
    m[idx.loc[g.sku].to_numpy(), g.origin.to_numpy()] = g.forecast.to_numpy()
    return m


def model_policy(matrix: np.ndarray, scale: float = 1.0):
    def policy(t: int, sales: np.ndarray, orders: np.ndarray) -> np.ndarray:
        return matrix[:, t] * scale

    return policy


def compare_policies(world: World, s: Settings, demand: np.ndarray, history: Run, matrices: dict[str, np.ndarray]) -> pd.DataFrame:
    """KPIs of every policy over the test year."""
    t0 = s.first_test_week
    rows = []
    for c in GUT_COVER_WEEKS:
        run = run_inventory(world, s, demand, gut_feel(c, s), t0=t0, prior=history)
        rows.append({"policy": "Gut feel", "setting": f"{c} weeks of cover", "setting_value": float(c), **kpis(world, run, t0)})
    for name, scale in [(n, 1.0) for n in MODEL_LEVELS] + MODEL_SCALES:
        run = run_inventory(world, s, demand, model_policy(matrices[name], scale), t0=t0, prior=history)
        label = name if scale == 1.0 else f"{name} x{scale}"
        rows.append({"policy": "Forecast model", "setting": label, "setting_value": float(name[1:]) / 100 * scale, **kpis(world, run, t0)})
    return pd.DataFrame(rows)


def headline(points: pd.DataFrame, s: Settings) -> dict[str, float]:
    """Today's rule against the model, compared at equal service and at equal stock.

    ``today`` is the gut-feel point with the configured weeks of cover. The model curve is
    interpolated to the same fill rate (how much stock the model needs for that service) and to
    the same inventory value (what service the model reaches with the same money in stock).
    """
    gut = points[points.policy == "Gut feel"].sort_values("fill_rate")
    mod = points[points.policy == "Forecast model"].sort_values("fill_rate")
    today = gut[gut.setting_value == s.gut_cover_weeks].iloc[0]
    inv_at_same_service = float(np.interp(today.fill_rate, mod.fill_rate, mod.avg_inventory_value))
    mod_by_inv = mod.sort_values("avg_inventory_value")
    fill_at_same_stock = float(np.interp(today.avg_inventory_value, mod_by_inv.avg_inventory_value, mod_by_inv.fill_rate))
    lost_at_same_stock = float(np.interp(today.avg_inventory_value, mod_by_inv.avg_inventory_value, mod_by_inv.lost_margin))
    return {
        "today_fill_rate": float(today.fill_rate),
        "today_inventory_value": float(today.avg_inventory_value),
        "today_lost_margin": float(today.lost_margin),
        "model_inventory_at_same_service": inv_at_same_service,
        "inventory_saving_at_same_service": 1 - inv_at_same_service / float(today.avg_inventory_value),
        "model_fill_rate_at_same_stock": fill_at_same_stock,
        "model_lost_margin_at_same_stock": lost_at_same_stock,
        "lost_margin_reduction_at_same_stock": 1 - lost_at_same_stock / float(today.lost_margin),
    }
