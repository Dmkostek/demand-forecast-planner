"""Forecasting demand over the next four weeks (the protection interval of the stock rule).

At the end of week ``t`` (the *origin*) a model predicts the **total** demand of weeks ``t+1 .. t+4``.
Every model sees only sales up to and including week ``t``. Models compared:

* naive ................ four times last week's sales
* seasonal naive ....... the same four weeks one year ago
* 13-week average ...... four times the average of the last 13 weeks
* exponential smoothing  a classical statistical model (statsmodels), fitted per product
* gradient boosting .... one scikit-learn model for all products, trained on lagged sales,
                         rolling averages and calendar features, with the target and the features
                         divided by each product's own sales level so that large and small
                         products share one model. Extra quantile models give upper forecasts
                         (for example "demand will stay below this 95% of the time"), which is
                         what a safety stock needs.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .config import Settings

FEATURES = ["lag1", "lag2", "lag3", "lag4", "mean4", "mean13", "mean26", "std13", "last_year", "sin", "cos", "stockouts4", "stocked_out", "log_level", "family"]


@dataclass
class Panel:
    """Sales and stock history as arrays: products x weeks."""

    sku: np.ndarray
    family: np.ndarray  # family name per product
    fam_code: np.ndarray
    y: np.ndarray  # units sold
    stocked_out: np.ndarray  # 1 if the product ended the week with no stock
    weeks: np.ndarray  # week_start per column

    @classmethod
    def from_table(cls, panel: pd.DataFrame) -> "Panel":
        p = panel.sort_values(["sku", "week_idx"])
        y = p.pivot(index="sku", columns="week_idx", values="units_sold")
        so = p.pivot(index="sku", columns="week_idx", values="stocked_out").reindex(y.index)
        fam = p.drop_duplicates("sku").set_index("sku").family.reindex(y.index)
        codes = pd.Categorical(fam).codes
        weeks = p.drop_duplicates("week_idx").sort_values("week_idx").week_start.to_numpy()
        return cls(y.index.to_numpy(), fam.to_numpy(), codes.astype(int), y.to_numpy(float), so.to_numpy(float), weeks)

    @property
    def n_weeks(self) -> int:
        return self.y.shape[1]


def level_at(panel: Panel, t: int) -> np.ndarray:
    """Typical weekly sales of each product over the 52 weeks to ``t`` (never zero)."""
    return np.maximum(panel.y[:, max(0, t - 51) : t + 1].mean(axis=1), 0.5)


def features_at(panel: Panel, t: int, h: int = 4) -> pd.DataFrame:
    """Model inputs at origin ``t``. Uses weeks ``<= t`` only."""
    y, L = panel.y, level_at(panel, t)

    def lag(k):
        return y[:, t - k] / L if t - k >= 0 else np.full(len(L), np.nan)

    def mean(w):
        return y[:, max(0, t - w + 1) : t + 1].mean(axis=1) / L

    last_year = y[:, t - 51 : t - 51 + h].sum(axis=1) / (h * L) if t >= 51 + 0 else np.full(len(L), np.nan)
    mid = (t + (h + 1) / 2.0) % 52  # calendar position of the middle of the target window
    return pd.DataFrame(
        {
            "lag1": lag(0), "lag2": lag(1), "lag3": lag(2), "lag4": lag(3),
            "mean4": mean(4), "mean13": mean(13), "mean26": mean(26),
            "std13": y[:, max(0, t - 12) : t + 1].std(axis=1) / L,
            "last_year": last_year,
            "sin": np.full(len(L), np.sin(2 * np.pi * mid / 52)), "cos": np.full(len(L), np.cos(2 * np.pi * mid / 52)),
            "stockouts4": panel.stocked_out[:, max(0, t - 3) : t + 1].sum(axis=1),
            "stocked_out": panel.stocked_out[:, t],
            "log_level": np.log(L),
            "family": panel.fam_code,
        }
    )[FEATURES]


def actual_at(panel: Panel, t: int, h: int = 4) -> np.ndarray:
    """What happened in weeks t+1..t+h (NaN if it is not known yet)."""
    if t + h >= panel.n_weeks:
        return np.full(len(panel.sku), np.nan)
    return panel.y[:, t + 1 : t + h + 1].sum(axis=1)


def training_set(panel: Panel, last_origin: int, h: int = 4, first_origin: int = 26) -> tuple[pd.DataFrame, np.ndarray]:
    """Features and normalised targets for every origin from ``first_origin`` to ``last_origin``."""
    X, y = [], []
    for t in range(first_origin, last_origin + 1):
        X.append(features_at(panel, t, h))
        y.append(actual_at(panel, t, h) / (h * level_at(panel, t)))
    return pd.concat(X, ignore_index=True), np.concatenate(y)


def _hgb(loss: str = "squared_error", quantile: float | None = None) -> HistGradientBoostingRegressor:
    kw = {"quantile": quantile} if quantile is not None else {}
    return HistGradientBoostingRegressor(loss=loss, max_iter=250, learning_rate=0.05, max_depth=5, min_samples_leaf=40, l2_regularization=1.0, categorical_features=[FEATURES.index("family")], random_state=0, **kw)


def train(panel: Panel, trained_through: int, s: Settings) -> dict[str, HistGradientBoostingRegressor]:
    """Fit the mean model and one quantile model per level, using only information available at ``trained_through``."""
    X, y = training_set(panel, trained_through - s.horizon, s.horizon)
    ok = ~np.isnan(y)
    models = {"mean": _hgb().fit(X[ok], y[ok])}
    for q in s.quantiles:
        models[f"q{int(round(q * 100))}"] = _hgb("quantile", q).fit(X[ok], y[ok])
    return models


def predict(models: dict, panel: Panel, t: int, s: Settings) -> dict[str, np.ndarray]:
    """Forecasts of demand over the next ``horizon`` weeks, in units, per product."""
    X, scale = features_at(panel, t, s.horizon), s.horizon * level_at(panel, t)
    out = {name: np.maximum(m.predict(X), 0.0) * scale for name, m in models.items()}
    out["mean"] = out["mean"]
    return out


def baselines(panel: Panel, t: int, h: int = 4) -> dict[str, np.ndarray]:
    y = panel.y
    seasonal = y[:, t - 51 : t - 51 + h].sum(axis=1) if t >= 51 else h * y[:, t]
    return {"naive": h * y[:, t], "seasonal_naive": seasonal, "moving_average_13": h * y[:, max(0, t - 12) : t + 1].mean(axis=1)}


def ets(panel: Panel, t: int, h: int = 4) -> np.ndarray:
    """Exponential smoothing (level and damped trend) fitted to each product's history to ``t``."""
    out = np.zeros(len(panel.sku))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(len(out)):
            hist = panel.y[i, : t + 1]
            try:
                out[i] = max(0.0, float(ExponentialSmoothing(hist, trend="add", damped_trend=True, initialization_method="estimated").fit().forecast(h).sum()))
            except Exception:
                out[i] = h * hist[-13:].mean()
    return out


def retrain_points(s: Settings) -> list[int]:
    return list(range(s.first_test_week, s.weeks, s.retrain_every))


def rolling_forecasts(panel: Panel, s: Settings, origins: list[int] | None = None) -> tuple[pd.DataFrame, dict[int, dict]]:
    """Gradient-boosting forecasts at every weekly origin of the test year, retraining every ``retrain_every`` weeks.

    A model trained at week ``r`` is used only for origins ``>= r``, so no forecast ever uses the future.
    Returns a long table (origin, sku, model, forecast, actual) and the trained models by retrain week.
    """
    origins = list(range(s.first_test_week, s.weeks)) if origins is None else origins
    trained: dict[int, dict] = {}
    rows = []
    for t in origins:
        r = max(p for p in retrain_points(s) if p <= t)
        if r not in trained:
            trained[r] = train(panel, r, s)
        actual = actual_at(panel, t, s.horizon)
        for name, f in predict(trained[r], panel, t, s).items():
            rows.append(pd.DataFrame({"origin": t, "sku": panel.sku, "family": panel.family, "model": name, "forecast": f, "actual": actual}))
    return pd.concat(rows, ignore_index=True), trained


def backtest(panel: Panel, s: Settings, gb: pd.DataFrame, step: int = 4) -> pd.DataFrame:
    """All models on the same origins (every ``step`` weeks of the test year) so the comparison is fair."""
    origins = [t for t in range(s.first_test_week, s.weeks - s.horizon, step)]
    rows = []
    for t in origins:
        actual = actual_at(panel, t, s.horizon)
        fcs = {**baselines(panel, t, s.horizon), "ets": ets(panel, t, s.horizon)}
        for name, f in fcs.items():
            rows.append(pd.DataFrame({"origin": t, "sku": panel.sku, "family": panel.family, "model": name, "forecast": f, "actual": actual}))
    base = pd.concat(rows, ignore_index=True)
    gbs = gb[(gb.model == "mean") & gb.origin.isin(origins)].assign(model="gradient_boosting")
    return pd.concat([base, gbs], ignore_index=True)


def wape(forecast, actual) -> float:
    """Weighted absolute percentage error: total absolute error over total demand."""
    forecast, actual = np.asarray(forecast, float), np.asarray(actual, float)
    return float(np.abs(forecast - actual).sum() / actual.sum())


def bias(forecast, actual) -> float:
    """Total over- (positive) or under-forecast (negative) as a share of total demand."""
    forecast, actual = np.asarray(forecast, float), np.asarray(actual, float)
    return float((forecast - actual).sum() / actual.sum())


def accuracy_table(bt: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    keys = ["model"] if by is None else [by, "model"]
    return bt.groupby(keys).apply(lambda g: pd.Series({"wape": wape(g.forecast, g.actual), "bias": bias(g.forecast, g.actual), "forecasts": len(g)})).reset_index()
