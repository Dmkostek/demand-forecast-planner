"""Static figures for the README. Every function saves a PNG and returns its path."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .monitor import SHIFT_ALERT

MODEL_COLORS = {"gradient_boosting": "#1f6fb2", "ets": "#d9962b", "moving_average_13": "#2a9a7a", "seasonal_naive": "#8c64b0", "naive": "#8a95a1"}
MODEL_LABELS = {"gradient_boosting": "Gradient boosting", "ets": "Exponential smoothing", "moving_average_13": "13-week average", "seasonal_naive": "Seasonal naive", "naive": "Naive"}
FAMILY_COLORS = {"Ventilation units": "#c8553d", "Heating elements": "#1f6fb2", "Control panels": "#2a9a7a", "Mounting fittings": "#8a95a1"}
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def accuracy_by_model(acc: pd.DataFrame, acc_family: pd.DataFrame, out_dir: Path) -> Path:
    order = acc.sort_values("wape").model.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.5]})
    a = acc.set_index("model").loc[order]
    axes[0].barh([MODEL_LABELS[m] for m in order][::-1], a.wape[::-1], color=[MODEL_COLORS[m] for m in order][::-1])
    for y, v in enumerate(a.wape[::-1]):
        axes[0].text(v + 0.006, y, f"{v:.3f}", va="center")
    axes[0].set(title="Forecast error (WAPE, lower is better)", xlim=(0, a.wape.max() * 1.18))
    fam = acc_family.pivot(index="family", columns="model", values="wape")[order]
    x, w = np.arange(len(fam)), 0.16
    for i, m in enumerate(order):
        axes[1].bar(x + (i - 2) * w, fam[m], w, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
    axes[1].set_xticks(x, [f.replace(" ", "\n", 1) for f in fam.index])
    axes[1].set(title="By product family")
    axes[1].legend(fontsize=8, ncol=2)
    return _save(fig, out_dir, "accuracy_by_model.png")


def forecast_examples(gb: pd.DataFrame, panel_skus: pd.DataFrame, out_dir: Path) -> Path:
    """Actual four-week demand with the model's forecast and its upper (95%) forecast for one product per family."""
    pick = panel_skus.sort_values("volume").groupby("family").apply(lambda g: g.iloc[len(g) // 2]).sku.tolist()
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    for ax, sku in zip(axes.ravel(), pick):
        g = gb[gb.sku == sku]
        m, q = g[g.model == "mean"].sort_values("origin"), g[g.model == "q95"].sort_values("origin")
        ax.fill_between(m.origin, m.forecast, q.forecast.to_numpy(), color="#1f6fb2", alpha=0.15, label="Up to the 95% forecast")
        ax.plot(m.origin, m.forecast, color="#1f6fb2", lw=2, label="Forecast")
        ax.plot(m.origin, m.actual, color="#17212b", lw=1.4, label="What happened")
        ax.set_title(f"{sku}: {g.family.iloc[0]}", fontsize=10.5)
    for ax in axes[1]:
        ax.set_xlabel("Forecast made at the end of week")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Demand over the next four weeks, forecast against outcome", y=1.0)
    return _save(fig, out_dir, "forecast_examples.png")


def service_vs_inventory(points: pd.DataFrame, today_setting: float, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    g, m = points[points.policy == "Gut feel"].sort_values("avg_inventory_value"), points[points.policy == "Forecast model"].sort_values("avg_inventory_value")
    ax.plot(g.avg_inventory_value / 1000, g.fill_rate, "o-", color="#8a95a1", label="Gut-feel rule (weeks of cover)")
    ax.plot(m.avg_inventory_value / 1000, m.fill_rate, "o-", color="#1f6fb2", lw=2.4, label="Forecast model (quantile dial)")
    now = g[g.setting_value == today_setting].iloc[0]
    ax.plot(now.avg_inventory_value / 1000, now.fill_rate, "D", color="#c8553d", ms=11, label="Today (2 weeks of cover)")
    for r in g.itertuples():
        ax.annotate(f"{int(r.setting_value)}w", (r.avg_inventory_value / 1000, r.fill_rate), textcoords="offset points", xytext=(4, -12), fontsize=8, color="#5a6672")
    ax.set(xlabel="Average money tied up in stock (thousand EUR)", ylabel="Share of demand served (fill rate)", title="More service for the same stock, or the same service with less")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(loc="lower right")
    return _save(fig, out_dir, "service_vs_inventory.png")


def drift_monitor(rolling: pd.DataFrame, health: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    for fam, g in rolling.groupby("family"):
        axes[0].plot(g.origin, g.wape, color=FAMILY_COLORS[fam], label=fam, lw=2.2 if fam == "Ventilation units" else 1.5)
    axes[0].set(title="Forecast error over time (8-week WAPE)", xlabel="Forecast origin (week)", ylabel="WAPE")
    axes[0].legend(fontsize=8)
    h = health.sort_values("demand_shift")
    axes[1].barh(h.family, h.demand_shift, color=[FAMILY_COLORS[f] for f in h.family])
    for x in (-SHIFT_ALERT, SHIFT_ALERT):
        axes[1].axvline(x, color="#c8553d", ls="--", lw=1)
    for y, v in enumerate(h.demand_shift):
        axes[1].text(v + (0.01 if v >= 0 else -0.01), y, f"{v:+.0%}", va="center", ha="left" if v >= 0 else "right")
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[1].set(title="Change in demand against last year's pattern\n(dashed: alert threshold)", xlim=(-0.45, 0.6))
    return _save(fig, out_dir, "drift_monitor.png")


def quantile_calibration(coverage: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.plot([0.4, 1], [0.4, 1], "--", color="#8a95a1", label="Perfectly calibrated")
    ax.plot(coverage.nominal, coverage.achieved, "o-", color="#1f6fb2", label="Gradient boosting")
    ax.set(xlabel="Quantile the model was asked for", ylabel="Share of outcomes at or below it", title="Do the upper forecasts hold?", xlim=(0.4, 1), ylim=(0.4, 1))
    ax.legend(loc="upper left")
    return _save(fig, out_dir, "quantile_calibration.png")
