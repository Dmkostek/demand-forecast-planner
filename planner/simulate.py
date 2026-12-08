"""A fictional manufacturer of building-technology components, simulated week by week.

Everything here is **invented**: the company, its products and its numbers describe no real
business. The generator plants a few realistic features so the analysis has something to find:

1. every product family has its own yearly seasonality and growth;
2. business customers place occasional large project orders, so demand is lumpy;
3. slow-moving products sell only now and then (intermittent demand);
4. today's stock rule is "safety stock by gut feeling" (a fixed number of weeks of cover), so
   products sometimes run out, and **the sales system only records what was actually sold**: real
   demand during a stockout is never seen;
5. late in the data one family's demand shifts upwards (think of a new building regulation), which
   a monitoring job should notice.

The three source systems (sales, production, ERP stock) use different product codes and are a
little messy, so the warehouse has real cleaning and joining to do. The true demand is returned
separately and is used only to judge policies, never to train models.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Settings
from .inventory import Run, World, gut_feel, run_inventory

# family: seasonal amplitude, week of the yearly peak, yearly growth, mean price (EUR), cost ratio,
#         hours per unit, median weekly demand of a product, number of products
FAMILIES = pd.DataFrame(
    [
        ("Ventilation units", 0.35, 22, 0.06, 420.0, 0.62, 0.80, 12.0, 20),
        ("Heating elements", 0.50, 3, 0.03, 180.0, 0.58, 0.40, 14.0, 20),
        ("Control panels", 0.25, 38, 0.10, 260.0, 0.55, 0.50, 8.0, 20),
        ("Mounting fittings", 0.10, 20, 0.00, 35.0, 0.50, 0.05, 80.0, 20),
    ],
    columns=["family", "amp", "peak_week", "growth", "price", "cost_ratio", "hours", "median_demand", "n"],
)
FACTORIES = ["Factory North", "Factory Central", "Factory South"]
NB_SHAPE = 6.0  # smaller = lumpier demand


@dataclass
class Simulation:
    settings: Settings
    world: World
    weeks: pd.DatetimeIndex
    demand: np.ndarray  # true demand, SKU x week (hidden from models)
    history: Run  # what happened under today's gut-feel rule
    tables: dict[str, pd.DataFrame]  # the raw source-system tables


def _season(peak_week: float, amp: float, t: np.ndarray) -> np.ndarray:
    return 1.0 + amp * np.cos(2 * np.pi * ((t % 52) - peak_week) / 52.0)


def _make_skus(s: Settings, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for f in FAMILIES.itertuples():
        for i in range(f.n):
            price = float(rng.lognormal(np.log(f.price), 0.25))
            rows.append(
                {
                    "family": f.family,
                    "base": float(rng.lognormal(np.log(f.median_demand), 0.8)),
                    "price": round(price, 2),
                    "cost": round(price * f.cost_ratio * rng.uniform(0.9, 1.1), 2),
                    "hours_per_unit": round(f.hours * rng.uniform(0.8, 1.2), 3),
                }
            )
    skus = pd.DataFrame(rows)
    skus.insert(0, "sku", [f"P{10000 + i}" for i in range(len(skus))])
    skus["factory"] = [FACTORIES[i % 3] for i in range(len(skus))]
    return skus


def _true_demand(s: Settings, skus: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(s.weeks)
    fam = FAMILIES.set_index("family")
    demand = np.zeros((len(skus), s.weeks))
    for i, r in enumerate(skus.itertuples()):
        f = fam.loc[r.family]
        mu = r.base * _season(f.peak_week, f.amp, t) * (1 + f.growth) ** (t / 52.0)
        if r.family == s.drift_family:
            mu = mu * np.where(t >= s.drift_week, 1 + s.drift_size, 1.0)
        d = rng.negative_binomial(NB_SHAPE, NB_SHAPE / (NB_SHAPE + mu)).astype(float)
        project = rng.random(s.weeks) < 0.02  # a big project order now and then
        d += project * np.round(r.base * rng.uniform(3, 8, s.weeks))
        demand[i] = d
    return demand


def simulate(s: Settings = Settings()) -> Simulation:
    rng = np.random.default_rng(s.seed)
    skus = _make_skus(s, rng)
    demand = _true_demand(s, skus, rng)
    fam = FAMILIES.set_index("family")
    # factory hours: slack over the average weekly need
    need = (skus.base * skus.hours_per_unit * (1 + skus.family.map(fam.growth))).groupby(skus.factory).sum()
    capacity = {f: float(need[f] * s.capacity_slack) + 2.0 for f in FACTORIES}
    skus["start_stock"] = np.round(skus.base * (s.horizon + s.gut_cover_weeks))
    world = World(skus=skus, capacity=capacity)
    history = run_inventory(world, s, demand, gut_feel(s.gut_cover_weeks, s))
    weeks = pd.date_range(s.start, periods=s.weeks, freq="W-MON")
    return Simulation(s, world, weeks, demand, history, _raw_tables(s, world, weeks, demand, history, rng))


def _raw_tables(s: Settings, world: World, weeks: pd.DatetimeIndex, demand: np.ndarray, h: Run, rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    skus, n, T = world.skus, world.n, s.weeks
    sales_code = np.array([f"S-{20000 + i}" for i in range(n)])
    wk = weeks.strftime("%Y-%m-%d").to_numpy()
    ii, tt = np.meshgrid(np.arange(n), np.arange(T), indexing="ij")
    sold = h.sales.ravel()
    discount = rng.uniform(0.93, 1.0, sold.size)
    codes = sales_code[ii.ravel()].astype(object)
    messy = rng.random(sold.size) < 0.05  # inconsistent spellings in the sales feed
    for k in np.flatnonzero(messy):
        codes[k] = codes[k].lower() + " " if rng.random() < 0.5 else " " + codes[k]
    sales = pd.DataFrame({"sales_code": codes, "week_start": wk[tt.ravel()], "units_sold": sold.astype(int), "net_revenue": np.round(sold * skus.price.to_numpy()[ii.ravel()] * discount, 2)})
    sales = sales[sold > 0].reset_index(drop=True)  # the sales system has no row for a week without sales
    sales = pd.concat([sales, sales[rng.random(len(sales)) < 0.004]], ignore_index=True)  # duplicated rows

    # production happens in the week after the order was placed
    prod_rows = []
    for t in range(T - 1):
        q = h.orders[:, t]
        for i in np.flatnonzero(q > 0):
            prod_rows.append((skus.sku[i], wk[t + 1], skus.factory[i], int(q[i]), round(float(q[i] * skus.hours_per_unit[i]), 2)))
    production = pd.DataFrame(prod_rows, columns=["sku", "week_start", "factory", "units_produced", "hours_used"])

    inventory = pd.DataFrame({"sku": skus.sku.to_numpy()[ii.ravel()], "week_start": wk[tt.ravel()], "on_hand_end": h.on_hand.ravel().astype(int)})
    sku_map = pd.DataFrame({"sales_code": sales_code, "sku": skus.sku})
    sku_map = pd.concat([sku_map, sku_map.sample(3, random_state=1)], ignore_index=True)  # a few duplicated mapping rows
    products = skus[["sku", "family", "factory", "price", "cost", "hours_per_unit"]].copy()
    factories = pd.DataFrame({"factory": list(world.capacity), "weekly_capacity_hours": [round(v, 1) for v in world.capacity.values()]})
    truth = pd.DataFrame({"sku": skus.sku.to_numpy()[ii.ravel()], "week_start": wk[tt.ravel()], "true_demand": demand.ravel().astype(int)})
    return {"raw_sales": sales, "raw_production": production, "raw_inventory": inventory, "raw_sku_map": sku_map, "raw_products": products, "raw_factories": factories, "truth_demand": truth}
