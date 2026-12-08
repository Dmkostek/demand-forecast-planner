"""The stock and production engine, used both to create the history and to replay policies.

Timeline for one week ``t``:
  1. orders placed ``arrival_gap`` weeks ago arrive and join the stock on hand;
  2. customers ask for ``demand[t]``; they get what is on the shelf, the rest is a lost sale;
  3. at the end of the week the planner sets an order-up-to level ``S`` per product and orders
     ``S - inventory position`` (stock on hand plus everything still on its way);
  4. each factory has limited hours: if the orders do not fit, a small linear programme keeps the
     most profitable ones.

Because the same engine produces the history and replays alternative policies on the same true
demand, policies can be compared fairly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .config import Settings

SETUP_HOURS = 0.5  # hours lost every time a product is switched into production


@dataclass
class World:
    """Fixed facts about the products and factories."""

    skus: pd.DataFrame  # one row per SKU: sku, family, factory, price, cost, hours_per_unit, base
    capacity: dict[str, float]  # factory -> hours per week

    @property
    def n(self) -> int:
        return len(self.skus)


@dataclass
class Run:
    """Everything that happened, SKU by week."""

    demand: np.ndarray
    sales: np.ndarray
    lost: np.ndarray
    on_hand: np.ndarray  # end of week
    orders: np.ndarray  # placed at the end of the week (after capacity limits)
    wanted: np.ndarray  # what the policy asked for, before capacity limits


def plan_production(world: World, wanted: np.ndarray) -> np.ndarray:
    """Fit the wanted orders into each factory's hours, keeping the most profitable first.

    This is a linear programme per factory: maximise margin subject to hours, with each order
    at most what was asked for. When there is enough capacity it returns ``wanted`` unchanged.
    """
    out = np.floor(wanted + 0.5)
    margin = (world.skus.price - world.skus.cost).to_numpy()
    hours = world.skus.hours_per_unit.to_numpy()
    for factory, cap in world.capacity.items():
        idx = np.flatnonzero((world.skus.factory == factory).to_numpy() & (out > 0))
        if idx.size == 0 or (out[idx] * hours[idx]).sum() + SETUP_HOURS * idx.size <= cap:
            continue
        budget = cap - SETUP_HOURS * idx.size
        res = linprog(-margin[idx], A_ub=hours[idx][None, :], b_ub=[max(budget, 0.0)], bounds=list(zip(np.zeros(idx.size), out[idx])), method="highs")
        out[idx] = np.floor(res.x + 1e-9) if res.success else 0.0
    return out


def run_inventory(
    world: World,
    s: Settings,
    demand: np.ndarray,
    order_up_to: Callable[[int, np.ndarray, np.ndarray], np.ndarray],
    t0: int = 0,
    prior: Run | None = None,
) -> Run:
    """Simulate weeks ``t0 ..`` under a policy.

    ``order_up_to(t, sales, orders)`` returns the order-up-to level per SKU at the end of week ``t``,
    given the sales and orders so far. With ``prior`` the run continues from the end of week
    ``t0 - 1`` of an earlier run (same stock, same orders still on their way).
    """
    n, T = demand.shape
    gap = s.arrival_gap
    shape = (n, T)
    run = Run(demand, *(np.zeros(shape) for _ in range(5)))
    if prior is not None:
        for name in ("sales", "lost", "on_hand", "orders", "wanted"):
            getattr(run, name)[:, :t0] = getattr(prior, name)[:, :t0]
    stock = prior.on_hand[:, t0 - 1].copy() if prior is not None and t0 > 0 else world.skus.start_stock.to_numpy(float).copy()
    for t in range(t0, T):
        if t - gap >= 0:
            stock += run.orders[:, t - gap]  # arrivals
        sold = np.minimum(demand[:, t], stock)
        stock -= sold
        run.sales[:, t], run.lost[:, t], run.on_hand[:, t] = sold, demand[:, t] - sold, stock
        pipeline = run.orders[:, max(0, t - gap + 1) : t].sum(axis=1)  # ordered, not yet arrived
        level = order_up_to(t, run.sales[:, : t + 1], run.orders[:, :t])
        want = np.maximum(0.0, level - (stock + pipeline))
        run.wanted[:, t] = np.floor(want + 0.5)
        run.orders[:, t] = plan_production(world, want)
    return run


def gut_feel(cover_weeks: float, s: Settings) -> Callable:
    """Today's rule: expected demand over the protection interval plus a fixed number of weeks of cover."""

    def policy(t: int, sales: np.ndarray, orders: np.ndarray) -> np.ndarray:
        recent = sales[:, max(0, sales.shape[1] - 13) :].mean(axis=1)
        return recent * (s.horizon + cover_weeks)

    return policy


def kpis(world: World, run: Run, t0: int, setup_hours: float = SETUP_HOURS) -> dict[str, float]:
    """The business measures over weeks ``t0 ..``."""
    sl = slice(t0, None)
    price, cost, hours = world.skus.price.to_numpy()[:, None], world.skus.cost.to_numpy()[:, None], world.skus.hours_per_unit.to_numpy()[:, None]
    demand, sales, lost = run.demand[:, sl].sum(), run.sales[:, sl].sum(), run.lost[:, sl].sum()
    runs = float((run.orders[:, sl] > 0).sum())
    prod_hours = float((run.orders[:, sl] * hours).sum() + setup_hours * runs)
    cap_total = sum(world.capacity.values()) * run.orders[:, sl].shape[1]
    return {
        "fill_rate": float(sales / demand),
        "lost_units": float(lost),
        "lost_margin": float((run.lost[:, sl] * (price - cost)).sum()),
        "avg_inventory_value": float((run.on_hand[:, sl] * cost).sum(axis=0).mean()),
        "units_per_production_hour": float(run.orders[:, sl].sum() / prod_hours),
        "capacity_utilisation": float(prod_hours / cap_total),
        "production_runs_per_week": float(runs / run.orders[:, sl].shape[1]),
    }
