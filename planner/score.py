"""The scoring job: load the latest model and produce next week's order plan.

This is the step that would run on a schedule in production. It reads the most recent data,
forecasts demand over the next four weeks for every product, sets an order-up-to level from a
chosen forecast quantile, subtracts stock on hand and on order, and fits the resulting orders
into each factory's hours with the same linear programme used in the simulations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Settings
from .forecast import Panel, predict
from .inventory import SETUP_HOURS, Run, World, plan_production

DEFAULT_SERVICE_LEVEL = "q90"


def next_plan(models: dict, panel: Panel, world: World, history: Run, s: Settings, service: str = DEFAULT_SERVICE_LEVEL) -> pd.DataFrame:
    """Recommended production orders for the end of the last observed week."""
    t = panel.n_weeks - 1
    fc = predict(models, panel, t, s)
    gap = s.arrival_gap
    on_hand = history.on_hand[:, t]
    pipeline = history.orders[:, max(0, t - gap + 1) : t].sum(axis=1)  # ordered earlier and not yet arrived
    level = fc[service]
    wanted = np.maximum(0.0, level - (on_hand + pipeline))
    order = plan_production(world, wanted)
    skus = world.skus
    return pd.DataFrame(
        {
            "sku": skus.sku, "family": skus.family, "factory": skus.factory,
            "forecast_4wk": fc["mean"].round(1), f"{service}_forecast_4wk": level.round(1),
            "on_hand": on_hand, "on_order": pipeline,
            "order_up_to": level.round(0), "wanted_order": np.floor(wanted + 0.5), "recommended_order": order,
            "hours": (order * skus.hours_per_unit).round(2),
        }
    )


def capacity_summary(plan: pd.DataFrame, world: World) -> pd.DataFrame:
    g = plan.groupby("factory")
    out = pd.DataFrame({"hours_planned": g.hours.sum() + SETUP_HOURS * g.recommended_order.apply(lambda x: (x > 0).sum()), "units": g.recommended_order.sum(), "wanted_units": g.wanted_order.sum()})
    out["capacity_hours"] = pd.Series(world.capacity)
    out["utilisation"] = out.hours_planned / out.capacity_hours
    return out.reset_index()
