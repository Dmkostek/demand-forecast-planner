"""Build the interactive dashboard: one self-contained HTML page.

The forecasts, policy results, next-week plan and monitoring results are embedded as small arrays;
the page draws them in the browser, so it needs no server. The Plotly library is bundled next to
the page (docs/plotly.min.js), so it also works offline.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TEMPLATE = Path(__file__).parent / "dashboard_template.html"
REPO_URL = "https://github.com/Dmkostek/demand-forecast-planner"
PLACEHOLDER = "/*__DATA__*/ null"


def _series(df: pd.DataFrame, model: str, origins: list[int], skus: list[str]) -> dict[str, list]:
    p = df[df.model == model].pivot(index="sku", columns="origin", values="forecast").reindex(index=skus, columns=origins)
    return {s: [None if np.isnan(v) else round(float(v), 1) for v in row] for s, row in zip(skus, p.to_numpy())}


def dashboard_payload(*, skus: pd.DataFrame, gb: pd.DataFrame, bt: pd.DataFrame, acc: pd.DataFrame, acc_family: pd.DataFrame, acc_sku: pd.DataFrame, points: pd.DataFrame, head: dict, plan: pd.DataFrame, capacity: pd.DataFrame, health: pd.DataFrame, rolling: pd.DataFrame, coverage: pd.DataFrame, card: dict, weeks: np.ndarray) -> dict:
    origins = sorted(gb[gb.actual.notna()].origin.unique().tolist())
    order = skus.sort_values(["family", "volume"], ascending=[True, False]).sku.tolist()
    actual = gb[gb.model == "mean"].pivot(index="sku", columns="origin", values="actual").reindex(index=order, columns=origins)
    series = {m: _series(gb, m, origins, order) for m in ("mean", "q90", "q95")}
    for m in ("seasonal_naive", "ets", "moving_average_13"):
        series[m] = _series(bt, m, origins, order)
    fam = skus.set_index("sku").family
    return {
        "origins": origins,
        "origin_dates": [str(weeks[o])[:10] for o in origins],
        "families": sorted(skus.family.unique()),
        "skus": [{"sku": s, "family": fam[s]} for s in order],
        "actual": {s: [None if np.isnan(v) else round(float(v), 1) for v in row] for s, row in zip(order, actual.to_numpy())},
        "forecast": series,
        "accuracy": acc.round(4).to_dict("records"),
        "accuracy_family": acc_family.round(4).to_dict("records"),
        "accuracy_sku": acc_sku.round(4).to_dict("records"),
        "points": points.round(4).to_dict("records"),
        "headline": {k: round(v, 4) for k, v in head.items()},
        "plan": plan[plan.recommended_order > 0].sort_values("hours", ascending=False).round(1).to_dict("records"),
        "capacity": capacity.round(3).to_dict("records"),
        "health": health.round(4).to_dict("records"),
        "rolling": rolling.round(4).to_dict("records"),
        "coverage": coverage.round(4).to_dict("records"),
        "card": {k: card[k] for k in ("version", "trained_through_week", "trained_through_date", "products", "libraries")},
    }


def build_dashboard(payload: dict, out_path: Path, repo_url: str = REPO_URL) -> Path:
    html = TEMPLATE.read_text().replace(PLACEHOLDER, json.dumps(payload, separators=(",", ":"))).replace("__REPO_URL__", repo_url)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    return out_path
