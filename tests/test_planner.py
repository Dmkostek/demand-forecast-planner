import json
import re
import sqlite3
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from planner import forecast as fc
from planner import monitor, policies, registry, score
from planner.config import Settings
from planner.inventory import SETUP_HOURS, World, gut_feel, plan_production, run_inventory
from planner.run import run_pipeline
from planner.simulate import simulate
from planner.warehouse import DataQualityError, assert_quality, build_warehouse, read_table, run_checks

S = Settings()


@pytest.fixture(scope="module")
def sim():
    return simulate(S)


@pytest.fixture(scope="module")
def conn(sim):
    return build_warehouse(sim.tables)


@pytest.fixture(scope="module")
def panel(conn):
    return fc.Panel.from_table(read_table(conn, "gold_weekly_panel"))


@pytest.fixture(scope="module")
def forecasts(panel):
    gb, trained = fc.rolling_forecasts(panel, S)
    return gb, trained, fc.backtest(panel, S, gb)


# ---------------------------------------------------------------- the simulated company and engine
def test_simulation_is_deterministic_and_complete(sim):
    again = simulate(S)
    np.testing.assert_array_equal(sim.demand, again.demand)
    assert sim.world.n == S.n_skus and sim.demand.shape == (S.n_skus, S.weeks)
    assert {"raw_sales", "raw_production", "raw_inventory", "raw_sku_map", "raw_products", "raw_factories", "truth_demand"} == set(sim.tables)


def test_replaying_todays_rule_reproduces_the_history_exactly(sim):
    rep = run_inventory(sim.world, S, sim.demand, gut_feel(S.gut_cover_weeks, S))
    np.testing.assert_array_equal(rep.sales, sim.history.sales)
    np.testing.assert_array_equal(rep.orders, sim.history.orders)


def test_sales_are_censored_by_stockouts(sim):
    h = sim.history
    assert (h.sales <= h.demand + 1e-9).all()
    np.testing.assert_allclose(h.lost, h.demand - h.sales)
    assert (h.lost > 0).any(), "the old rule should lose some sales"
    assert (h.sales[h.lost == 0] == h.demand[h.lost == 0]).all()


def test_stock_balances_every_week(sim):
    h, gap = sim.history, S.arrival_gap
    for t in range(1, S.weeks):
        arrivals = h.orders[:, t - gap] if t - gap >= 0 else 0.0
        np.testing.assert_allclose(h.on_hand[:, t], h.on_hand[:, t - 1] + arrivals - h.sales[:, t])


def test_orders_never_exceed_factory_hours(sim):
    w, h = sim.world, sim.history
    for f, cap in w.capacity.items():
        mask = (w.skus.factory == f).to_numpy()
        hours = (h.orders[mask] * w.skus.hours_per_unit.to_numpy()[mask, None]).sum(axis=0) + SETUP_HOURS * (h.orders[mask] > 0).sum(axis=0)
        assert (hours <= cap + 1e-6).all()


def _tiny_world(capacity):
    skus = pd.DataFrame({"sku": ["A", "B"], "family": "x", "factory": "F", "price": [150.0, 150.0], "cost": [50.0, 50.0], "hours_per_unit": [1.0, 0.5], "base": 1.0, "start_stock": 0.0})
    return World(skus=skus, capacity={"F": capacity})


def test_production_plan_keeps_the_most_profitable_hours_first():
    world = _tiny_world(capacity=11.0 + SETUP_HOURS * 2)  # 11 hours left after two setups
    out = plan_production(world, np.array([10.0, 10.0]))
    # B earns twice as much per hour, so all of it is made first (5 hours), then A uses the remaining 6
    assert out.tolist() == [6.0, 10.0]
    assert plan_production(_tiny_world(capacity=1000.0), np.array([10.0, 10.0])).tolist() == [10.0, 10.0]


# ---------------------------------------------------------------- the warehouse
def test_all_quality_checks_pass_and_real_demand_is_not_loaded(conn):
    results = assert_quality(conn)
    assert len(results) >= 9 and not any(results.values())
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "truth_demand" not in tables


def test_cleaning_keeps_every_sale_exactly_once(sim, conn):
    stg = read_table(conn, "stg_sales")
    assert not stg.duplicated(["sku", "week_start"]).any() and stg.sku.notna().all()
    assert stg.units_sold.sum() == sim.history.sales.sum()


def _break(sim, table, mutate):
    tables = {k: v.copy() for k, v in sim.tables.items()}
    mutate(tables[table])
    return build_warehouse(tables)


@pytest.mark.parametrize(
    "check,table,mutate",
    [
        ("units_and_stock_are_non_negative", "raw_inventory", lambda d: d.__setitem__("on_hand_end", d.on_hand_end.where(d.index != 50, -3))),
        ("every_sales_code_resolves_to_a_product", "raw_sku_map", lambda d: d.drop(d.index[:1], inplace=True)),
        ("stock_balance_identity_holds", "raw_inventory", lambda d: d.__setitem__("on_hand_end", d.on_hand_end.where(d.index != 700, d.on_hand_end + 5))),
        ("panel_has_every_product_in_every_week", "raw_inventory", lambda d: d.drop(d.index[10], inplace=True)),
    ],
)
def test_checks_catch_injected_problems(sim, check, table, mutate):
    bad = _break(sim, table, mutate)
    assert run_checks(bad)[check] > 0
    with pytest.raises(DataQualityError):
        assert_quality(bad)


# ---------------------------------------------------------------- forecasting is honest about time
def test_features_use_only_weeks_up_to_the_origin(panel):
    t = 120
    y2, so2 = panel.y.copy(), panel.stocked_out.copy()
    y2[:, t + 1 :] = np.random.default_rng(0).integers(0, 999, y2[:, t + 1 :].shape)
    so2[:, t + 1 :] = 1.0
    pd.testing.assert_frame_equal(fc.features_at(panel, t), fc.features_at(replace(panel, y=y2, stocked_out=so2), t))


def test_training_data_stops_at_the_training_date(panel):
    r = 117
    y2 = panel.y.copy()
    y2[:, r + 1 :] = 777.0
    X1, t1 = fc.training_set(panel, r - S.horizon)
    X2, t2 = fc.training_set(replace(panel, y=y2), r - S.horizon)
    pd.testing.assert_frame_equal(X1, X2)
    np.testing.assert_array_equal(t1, t2)


def test_forecasts_do_not_depend_on_anything_after_the_origin(panel):
    y2 = panel.y.copy()
    y2[:, 112:] = 555.0  # change the future of origins 104..110
    base, _ = fc.rolling_forecasts(panel, S, origins=list(range(104, 111)))
    changed, _ = fc.rolling_forecasts(replace(panel, y=y2), S, origins=list(range(104, 111)))
    np.testing.assert_allclose(base.forecast.to_numpy(), changed.forecast.to_numpy())


def test_error_measures_match_hand_calculation():
    f, a = np.array([10.0, 20.0, 30.0]), np.array([12.0, 18.0, 30.0])
    assert fc.wape(f, a) == pytest.approx(4 / 60)
    assert fc.bias(f, a) == pytest.approx(0.0)
    assert fc.bias(f + 6, a) == pytest.approx(18 / 60)


def test_gradient_boosting_beats_every_baseline(forecasts):
    acc = fc.accuracy_table(forecasts[2]).set_index("model").wape
    assert acc["gradient_boosting"] < acc.drop("gradient_boosting").min() * 0.95
    assert acc["naive"] == acc.max() and acc["seasonal_naive"] < acc["naive"]
    by_family = fc.accuracy_table(forecasts[2], "family")
    for fam, g in by_family.groupby("family"):
        assert g.set_index("model").wape["gradient_boosting"] <= g.wape.min() + 1e-12, fam


def test_upper_forecasts_cover_more_outcomes_as_the_quantile_rises(forecasts):
    gb = forecasts[0]
    known = gb[gb.actual.notna()]
    cover = [np.mean(known[known.model == f"q{int(q * 100)}"].actual <= known[known.model == f"q{int(q * 100)}"].forecast) for q in S.quantiles]
    assert cover == sorted(cover) and cover[0] > 0.35 and cover[-1] > 0.9


# ---------------------------------------------------------------- policies
def test_the_forecast_model_beats_todays_rule_on_the_same_demand(sim, panel, forecasts):
    gb = forecasts[0]
    mats = {n: policies.forecast_matrix(gb, panel, n, S) for n in policies.MODEL_LEVELS}
    pts = policies.compare_policies(sim.world, S, sim.demand, sim.history, mats)
    head = policies.headline(pts, S)
    assert head["inventory_saving_at_same_service"] > 0.03 and head["lost_margin_reduction_at_same_stock"] > 0.03
    gut = pts[pts.policy == "Gut feel"].sort_values("setting_value")
    assert gut.fill_rate.iloc[:5].is_monotonic_increasing  # more cover, more service (until capacity bites)
    model = pts[(pts.policy == "Forecast model") & (pts.setting.isin(policies.MODEL_LEVELS))].sort_values("setting_value")
    assert model.fill_rate.is_monotonic_increasing and model.avg_inventory_value.is_monotonic_increasing
    today = gut[gut.setting_value == S.gut_cover_weeks].iloc[0]
    assert today.fill_rate == pytest.approx(0.914, abs=0.01)  # matches what the history showed in the test year


# ---------------------------------------------------------------- registry, scoring, monitoring
def test_registry_round_trip_and_model_card(tmp_path, panel, forecasts):
    models = forecasts[1][max(forecasts[1])]
    card = registry.save_model(models, panel, 143, {"wape": 0.19}, tmp_path)
    loaded, card2 = registry.load_latest(tmp_path)
    assert card == card2 and card["trained_through_week"] == 143 and card["training_data_fingerprint"] in card["version"]
    X = fc.features_at(panel, 150)
    np.testing.assert_allclose(models["q90"].predict(X), loaded["q90"].predict(X))
    with pytest.raises(FileNotFoundError):
        registry.load_latest(tmp_path / "empty")


def test_a_different_training_window_gives_a_different_version(panel):
    assert registry.data_fingerprint(panel, 120) != registry.data_fingerprint(panel, 121)


def test_next_plan_respects_capacity_and_never_orders_more_than_wanted(sim, panel, forecasts):
    plan = score.next_plan(forecasts[1][max(forecasts[1])], panel, sim.world, sim.history, S)
    assert (plan.recommended_order >= 0).all() and (plan.recommended_order <= plan.wanted_order + 1e-9).all()
    cap = score.capacity_summary(plan, sim.world)
    assert (cap.hours_planned <= cap.capacity_hours + 1e-6).all()


def test_monitor_flags_the_planted_shift_and_only_that(panel):
    d = monitor.demand_shift(panel).set_index("family")
    assert 0.3 < d.loc[S.drift_family, "demand_shift"] < 0.55
    assert (d.drop(S.drift_family).demand_shift.abs() < monitor.SHIFT_ALERT).all()


@pytest.mark.parametrize("seed", [21, 5])
def test_monitor_stays_quiet_when_nothing_changes(seed):
    s = Settings(drift_size=0.0, seed=seed)
    quiet = simulate(s)
    p = fc.Panel.from_table(read_table(build_warehouse(quiet.tables), "gold_weekly_panel"))
    assert (monitor.demand_shift(p).demand_shift.abs() < monitor.SHIFT_ALERT).all()


# ---------------------------------------------------------------- the whole pipeline
def test_full_pipeline_writes_every_output(tmp_path):
    out = run_pipeline(S, tmp_path)
    for rel in ("docs/index.html", "results/RESULTS.md", "results/findings.json", "results/model_card.json", "results/next_week_plan.csv", "figures/service_vs_inventory.png", "figures/accuracy_by_model.png"):
        assert (tmp_path / rel).exists(), rel
    f = json.loads((tmp_path / "results/findings.json").read_text())
    assert f["gradient_boosting_vs_best_baseline"] < -0.05 and f["policy_headline"]["inventory_saving_at_same_service"] > 0.03
    assert f["monitoring"][S.drift_family]["alert"] and sum(v["alert"] for v in f["monitoring"].values()) == 1
    html = (tmp_path / "docs/index.html").read_text()
    assert "__DATA__" not in html and 'src="plotly.min.js"' in html and "cdn.plot.ly" not in html
    data = json.loads(re.search(r"const D = (\{.*?\});\n", html, re.S).group(1))
    assert len(data["skus"]) == S.n_skus and set(data["actual"]) == {s["sku"] for s in data["skus"]}
    assert all(len(v) == len(data["origins"]) for v in data["actual"].values())
    # the page can show the error of any single product against any model, so every pair must exist and be finite
    per_sku = {(r["sku"], r["model"]): r["wape"] for r in data["accuracy_sku"]}
    models = {r["model"] for r in data["accuracy"]}
    assert set(per_sku) == {(s["sku"], m) for s in data["skus"] for m in models}
    assert all(np.isfinite(w) for w in per_sku.values())
    assert (tmp_path / "docs/index.html").stat().st_size < 1_500_000
