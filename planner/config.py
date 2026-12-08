"""Settings shared by every step of the pipeline."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    weeks: int = 156  # three years of weekly data
    n_skus: int = 80
    lead_weeks: int = 3  # an order placed at the end of week t arrives at the start of week t + lead + 1
    review_weeks: int = 1  # stock is reviewed and ordered once a week
    start: str = "2023-01-02"
    seed: int = 21
    gut_cover_weeks: float = 2.0  # today's rule: safety stock = this many weeks of average sales
    capacity_slack: float = 1.40  # factory hours relative to the average weekly need
    drift_family: str = "Ventilation units"  # demand for this family shifts late in the data
    drift_week: int = 141
    drift_size: float = 0.35
    # forecasting and evaluation
    first_test_week: int = 104  # the last 52 weeks are the test year
    retrain_every: int = 13
    quantiles: tuple[float, ...] = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98)

    @property
    def horizon(self) -> int:
        """Weeks of demand a stock level must cover: the lead time plus the review interval."""
        return self.lead_weeks + self.review_weeks

    @property
    def arrival_gap(self) -> int:
        return self.lead_weeks + 1
