"""Run the whole pipeline: simulate, warehouse, checks, forecast, backtest, policies, registry, scoring, monitoring.

    python -m planner.run                 # writes data/, models/, results/, figures/ and docs/index.html
    python -m planner.run --out /tmp/x    # write somewhere else
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import forecast as fc
from . import monitor, plots, policies, registry, score
from .config import Settings
from .dashboard import build_dashboard, dashboard_payload
from .simulate import simulate
from .warehouse import assert_quality, build_warehouse, read_table


def _md(df: pd.DataFrame, cols: list[tuple[str, str, str]]) -> str:
    head = "| " + " | ".join(c[1] for c in cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    body = "".join("| " + " | ".join(r[k] if isinstance(r[k], str) else format(r[k], f) for k, _, f in cols) + " |\n" for r in df.to_dict("records"))
    return head + body


def quantile_coverage(gb: pd.DataFrame, quantiles) -> pd.DataFrame:
    """How often the outcome really stayed at or below each upper forecast."""
    known = gb[gb.actual.notna()]
    rows = []
    for q in quantiles:
        g = known[known.model == f"q{int(round(q * 100))}"]
        rows.append({"nominal": q, "achieved": float(np.mean(g.actual <= g.forecast))})
    return pd.DataFrame(rows)


def run_pipeline(s: Settings, out: Path) -> dict:
    res, fig, data = out / "results", out / "figures", out / "data"
    res.mkdir(parents=True, exist_ok=True)

    sim = simulate(s)
    (data / "raw").mkdir(parents=True, exist_ok=True)
    for name, df in sim.tables.items():
        df.to_csv(data / "raw" / f"{name}.csv", index=False)
    db = data / "warehouse.db"
    db.unlink(missing_ok=True)
    conn = build_warehouse(sim.tables, db)
    checks = assert_quality(conn)
    pd.DataFrame({"check": list(checks), "violations": list(checks.values())}).to_csv(res / "data_quality_checks.csv", index=False)

    panel = fc.Panel.from_table(read_table(conn, "gold_weekly_panel"))
    assert list(panel.sku) == list(sim.world.skus.sku), "warehouse and simulation disagree on product order"
    gb, trained = fc.rolling_forecasts(panel, s)
    bt = fc.backtest(panel, s, gb)
    acc, acc_family, acc_sku = fc.accuracy_table(bt), fc.accuracy_table(bt, "family"), fc.accuracy_table(bt, "sku")
    acc.to_csv(res / "accuracy_by_model.csv", index=False, float_format="%.4f")
    acc_family.to_csv(res / "accuracy_by_family.csv", index=False, float_format="%.4f")
    coverage = quantile_coverage(gb, s.quantiles)
    coverage.to_csv(res / "quantile_coverage.csv", index=False, float_format="%.4f")

    matrices = {n: policies.forecast_matrix(gb, panel, n, s) for n in policies.MODEL_LEVELS}
    points = policies.compare_policies(sim.world, s, sim.demand, sim.history, matrices)
    head = policies.headline(points, s)
    points.to_csv(res / "policy_comparison.csv", index=False, float_format="%.4f")

    health, rolling = monitor.family_health(gb, panel), monitor.rolling_family_wape(gb)
    health.to_csv(res / "monitoring.csv", index=False, float_format="%.4f")

    last = max(trained)
    gb_acc = float(acc.set_index("model").loc["gradient_boosting", "wape"])
    registry.save_model(trained[last], panel, last, {"wape_test_year": round(gb_acc, 4), "baseline_wape": {m: round(float(w), 4) for m, w in acc.set_index("model").wape.items()}}, out / "models")
    models, card = registry.load_latest(out / "models")  # the scoring job only ever sees the saved model
    plan = score.next_plan(models, panel, sim.world, sim.history, s)
    cap = score.capacity_summary(plan, sim.world)
    plan.to_csv(res / "next_week_plan.csv", index=False)
    (res / "model_card.json").write_text(json.dumps(card, indent=2))

    skus = sim.world.skus.assign(volume=panel.y.sum(axis=1))
    plots.accuracy_by_model(acc, acc_family, fig)
    plots.forecast_examples(gb, skus, fig)
    plots.service_vs_inventory(points, s.gut_cover_weeks, fig)
    plots.drift_monitor(rolling, health, fig)
    plots.quantile_calibration(coverage, fig)
    payload = dashboard_payload(skus=skus, gb=gb, bt=bt, acc=acc, acc_family=acc_family, acc_sku=acc_sku, points=points, head=head, plan=plan, capacity=cap, health=health, rolling=rolling, coverage=coverage, card=card, weeks=panel.weeks)
    build_dashboard(payload, out / "docs" / "index.html")

    accm = acc.set_index("model")
    findings = {
        "products": int(len(skus)),
        "weeks": s.weeks,
        "test_origins": int(len(gb.origin.unique())),
        "accuracy_wape": {m: round(float(w), 4) for m, w in accm.wape.items()},
        "gradient_boosting_vs_best_baseline": float(accm.loc["gradient_boosting", "wape"] / accm.drop("gradient_boosting").wape.min() - 1),
        "quantile_coverage": {f"q{int(q * 100)}": round(float(a), 4) for q, a in zip(coverage.nominal, coverage.achieved)},
        "policy_headline": head,
        "monitoring": {r.family: {"demand_shift": round(float(r.demand_shift), 4), "alert": bool(r.alert)} for r in health.itertuples()},
        "model_version": card["version"],
        "data_quality_checks": len(checks),
    }
    (res / "findings.json").write_text(json.dumps(findings, indent=2))

    acols = [("model", "Model", ""), ("wape", "WAPE", ".3f"), ("bias", "Bias", "+.1%"), ("forecasts", "Forecasts", ",.0f")]
    md = (
        "# Results (generated by `python -m planner.run`)\n\n"
        f"Fictional manufacturer: {len(skus)} products, {s.weeks} weeks, test year = last {s.weeks - s.first_test_week} weeks (seed {s.seed}).\n\n"
        f"* Gradient boosting WAPE {accm.loc['gradient_boosting', 'wape']:.3f}, {-findings['gradient_boosting_vs_best_baseline']:.0%} lower than the best baseline.\n"
        f"* Same service as today with {head['inventory_saving_at_same_service']:.1%} less stock, or the same stock with {head['lost_margin_reduction_at_same_stock']:.1%} less lost margin.\n\n"
        "## Accuracy by model\n\n" + _md(acc.sort_values("wape"), acols)
        + "\n## Do the upper forecasts hold?\n\n" + _md(coverage, [("nominal", "Asked for", ".0%"), ("achieved", "Outcomes at or below", ".1%")])
        + "\n## Stock policies over the test year\n\n"
        + _md(points, [("policy", "Policy", ""), ("setting", "Setting", ""), ("fill_rate", "Fill rate", ".1%"), ("lost_margin", "Lost margin", ",.0f"), ("avg_inventory_value", "Avg stock value", ",.0f"), ("capacity_utilisation", "Capacity used", ".0%")])
        + "\n## Monitoring\n\n" + _md(health, [("family", "Family", ""), ("recent_wape", "Recent WAPE", ".3f"), ("reference_wape", "Earlier WAPE", ".3f"), ("recent_bias", "Recent bias", "+.1%"), ("demand_shift", "Demand shift", "+.1%"), ("action", "Action", "")])
        + "\n## Data-quality checks (violations)\n\n" + _md(pd.DataFrame({"check": list(checks), "violations": list(checks.values())}), [("check", "Check", ""), ("violations", "Violations", "d")])
    )
    (res / "RESULTS.md").write_text(md)
    return {"sim": sim, "panel": panel, "gb": gb, "bt": bt, "acc": acc, "points": points, "head": head, "health": health, "plan": plan, "findings": findings, "payload": payload, "md": md}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("."), help="repository root to write data/, models/, results/, figures/ and docs/ into")
    ap.add_argument("--seed", type=int, default=Settings.seed)
    args = ap.parse_args(argv)
    print(run_pipeline(Settings(seed=args.seed), args.out)["md"])


if __name__ == "__main__":
    main()
