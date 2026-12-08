"""Monitoring a deployed forecast: has accuracy dropped, and has demand itself changed?

Two checks per product family:

* **Accuracy**: WAPE and bias of the recent forecasts whose outcome is now known, against the same
  measures over the earlier test period.
* **Demand shift**: the year-over-year change in sales over the last ``window`` weeks, compared with
  the year-over-year change a year earlier. Comparing like with like (the same weeks of the year)
  removes ordinary seasonality, so only a real change in the level of demand shows up. A family
  whose sales ran 6% above the year before, and now runs 42% above, has shifted by about 35%.

Accuracy alone is not enough: a model that uses recent sales adapts to a shift within weeks, so its
error rises only modestly while the business has changed a great deal. The shift check catches that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .forecast import Panel, bias, wape

WAPE_RATIO_ALERT = 1.3
BIAS_ALERT = 0.15
SHIFT_ALERT = 0.20


def demand_shift(panel: Panel, window: int = 8) -> pd.DataFrame:
    """Year-over-year change in the last ``window`` weeks, relative to the year-over-year change a year earlier."""
    end = panel.n_weeks
    rows = []
    for family in sorted(set(panel.family)):
        y = panel.y[panel.family == family]
        now, last_year, prior = y[:, end - window : end].sum(), y[:, end - 52 - window : end - 52].sum(), y[:, end - 104 - window : end - 104].sum()
        yoy_now, yoy_before = now / last_year, last_year / prior
        rows.append({"family": family, "yoy_now": yoy_now - 1, "yoy_before": yoy_before - 1, "demand_shift": yoy_now / yoy_before - 1})
    return pd.DataFrame(rows)


def family_health(gb: pd.DataFrame, panel: Panel, window: int = 8) -> pd.DataFrame:
    """Accuracy and demand shift per family, with an alert and a suggested action."""
    f = gb[(gb.model == "mean") & gb.actual.notna()]
    recent_origins = list(range(f.origin.max() - window + 1, f.origin.max() + 1))
    rows = []
    for family, g in f.groupby("family"):
        ref, rec = g[~g.origin.isin(recent_origins)], g[g.origin.isin(recent_origins)]
        rows.append({"family": family, "reference_wape": wape(ref.forecast, ref.actual), "recent_wape": wape(rec.forecast, rec.actual), "recent_bias": bias(rec.forecast, rec.actual)})
    out = pd.DataFrame(rows).merge(demand_shift(panel, window), on="family")
    out["wape_ratio"] = out.recent_wape / out.reference_wape
    out["accuracy_alert"] = (out.wape_ratio > WAPE_RATIO_ALERT) | (out.recent_bias.abs() > BIAS_ALERT)
    out["shift_alert"] = out.demand_shift.abs() > SHIFT_ALERT
    out["alert"] = out.accuracy_alert | out.shift_alert
    out["action"] = np.select(
        [out.shift_alert & (out.demand_shift > 0), out.shift_alert, out.accuracy_alert],
        ["Demand is running well above last year's pattern: retrain and review safety stock", "Demand is running well below last year's pattern: retrain and review stock levels", "Forecast accuracy has dropped: investigate"],
        "No action",
    )
    return out


def rolling_family_wape(gb: pd.DataFrame, window: int = 8) -> pd.DataFrame:
    """WAPE and bias per family over a moving window of origins, for charting how accuracy evolves."""
    f = gb[(gb.model == "mean") & gb.actual.notna()]
    origins = sorted(f.origin.unique())
    rows = []
    for end in origins[window - 1 :]:
        w = f[(f.origin > end - window) & (f.origin <= end)]
        for family, g in w.groupby("family"):
            rows.append({"origin": int(end), "family": family, "wape": wape(g.forecast, g.actual), "bias": bias(g.forecast, g.actual)})
    return pd.DataFrame(rows)
