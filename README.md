# Demand forecasting and stock planning

[![CI](https://github.com/Dmkostek/demand-forecast-planner/actions/workflows/ci.yml/badge.svg)](https://github.com/Dmkostek/demand-forecast-planner/actions/workflows/ci.yml)

A manufacturer sets safety stock by rule of thumb. Some products run out and sales are lost; others tie up money on the shelf. This project builds the pieces of a data-driven replacement end to end: a data layer that joins the sales, production and stock systems, demand forecasts that are tested honestly, a stock policy that turns forecasts into orders, a production plan that respects factory hours, and monitoring that says when the model needs attention.

**[Open the live dashboard](https://dmkostek.github.io/demand-forecast-planner/)** (`https://dmkostek.github.io/demand-forecast-planner/`). Pick a product family and product, compare the forecast with simpler methods, see what each stock policy does to service and stock, and read next week's order plan and the monitoring alerts. Each section explains the idea in plain language, and a glossary at the end defines the terms, so it can be read without a data science background.

The company is **fictional**. Its products, factories and numbers are simulated and describe no real business, so the results below show what the pipeline produces on invented data, not what any real company would see.

## The question, and how it is measured

Before any modelling, the project fixes what "better" means, in three business measures:

* **Lost sales**: the share of demand served (fill rate) and the margin lost on the rest.
* **Money tied up in stock**: the average value of inventory.
* **Production efficiency**: units made per production hour including set-ups, and how much of the factory hours are used.

Today's rule, "safety stock of two weeks of average sales", is the baseline to beat.

## What it finds

80 products in four families, three years of weekly data, and a test year that no model saw.

| | |
|---|---|
| Forecast error (WAPE) of the gradient-boosting model | **0.193**, against 0.221 for exponential smoothing, 0.234 for a 13-week average, 0.262 for last year's pattern and 0.424 for "same as last week" |
| Against the best simple alternative | **13% lower** overall, and the lowest in every product family |
| Same service as today (91.4% of demand served) | **10.5% less stock** (€363k instead of €406k on average) |
| Same stock as today | **8.4% less lost margin**, with service rising to 92.1% |
| Near 95% service | about 18% less stock than lengthening today's cover (€670k against €812k) |
| Production efficiency (units per production hour) | **no meaningful change**: about 4.2 to 4.3 under every policy near today's service level. Better forecasts did not make the factories more efficient here. |

![Accuracy by model](figures/accuracy_by_model.png)

![Service against stock](figures/service_vs_inventory.png)

The improvement is real but modest, and that is the point of reporting it carefully: most of what a forecast buys is the same service with less money on the shelf, not a miracle.

## The data (three systems that do not agree)

[`planner/simulate.py`](planner/simulate.py) generates a fictional maker of building-technology components: ventilation units, heating elements, control panels and mounting fittings, made in three factories. It plants some realistic features:

* each family has its own **seasonality and growth**;
* business customers place occasional **large project orders**, so demand is lumpy, and slow movers sell only now and then;
* today's stock rule runs out of some products, and **the sales system records only what was sold**, so real demand during a stockout is never seen;
* late in the data, **one family's demand shifts upward** (think of a new regulation), which monitoring should notice;
* the sales, production and stock systems use **different product codes**, with inconsistent spellings, duplicated rows and no row at all for a week without sales.

The true demand is generated too, but kept apart: it is used only to judge policies, never to train a model.

[`planner/sql`](planner/sql) cleans and joins the systems in layers (the same bronze, silver and gold pattern as a data platform): staging tables, then one tidy row per product and week. Nine data-quality checks stop the pipeline if anything is wrong, including a **stock-balance identity** (stock this week equals stock last week plus arrivals minus sales, for every product) that fails if any join or cleaning step lost or invented a unit.

## Forecasting, tested honestly

At the end of each week the model forecasts **total demand for the next four weeks**, the time it takes to make and deliver stock. Five methods are compared:

* naive (four times last week), seasonal naive (the same weeks last year), and a 13-week average;
* exponential smoothing, a classical statistical model fitted per product (statsmodels);
* **gradient boosting** (scikit-learn): one model for all products, using lagged sales, rolling averages, calendar position and a stock-out flag. Targets and features are divided by each product's own sales level, so big and small products can share one model.

**Time is respected everywhere.** Models are retrained every 13 weeks on data available at that date and used only afterwards; every forecast uses weeks up to its origin and nothing later. Tests change the future and check the forecasts and the training data do not move.

![Forecasts against outcomes](figures/forecast_examples.png)

### How much to trust the upper forecasts

Stock planning needs "how much could demand be?", not just an average. Quantile models give upper forecasts, and the project checks them instead of assuming they work:

| Asked for | 50% | 70% | 80% | 90% | 95% | 98% |
|---|---|---|---|---|---|---|
| Outcomes at or below | 45.6% | 63.5% | 72.4% | 83.8% | 90.2% | 95.2% |

The upper forecasts run low, as quantile boosting often does on lumpy demand. So the stock policy does not trust the label: it turns the quantile into a "service dial" and measures the service that dial actually delivers by replaying the year.

## From forecasts to stock and production

A policy sets an **order-up-to level** for every product each week: stock on hand plus everything on order is topped up to that level. Today's rule uses average sales times the weeks to cover plus fixed safety stock; the model policy uses an upper quantile of the four-week forecast. Each policy is **replayed over the test year against the same true demand**, from the same starting stock and orders, through the same engine, including factory capacity.

When a factory cannot make everything asked for, a small **linear programme** keeps the most profitable orders per hour first. Replaying today's rule through the engine reproduces the recorded history exactly (tested), so the comparison is a like-for-like one.

## Production-shaped, not just a notebook

* **Model registry**: each trained model is saved with a model card (training window, a fingerprint of the training data, features, library versions, backtest accuracy). A different training window gives a different version.
* **Scoring job**: loads only the saved model, forecasts every product, sets order-up-to levels from the 90% upper forecast, subtracts stock on hand and on order, and fits the orders into factory hours. Its output is the "Next week's plan" section of the dashboard.
* **Monitoring**: per product family, the recent forecast error and bias against the earlier period, and the **demand shift**: sales in the last eight weeks against the same weeks a year earlier, relative to the year-over-year change a year before, so ordinary seasonality does not trigger it.

![Monitoring](figures/drift_monitor.png)

The planted shift shows why two checks are needed. For the ventilation family, sales ran 42% above the same weeks a year earlier, against flat a year before, so the shift check raises the alert. The forecast error alone would have stayed quiet (error up 24% and bias of −6%, both under the alert thresholds), because a model that learns from recent sales adapts within weeks while the business has changed a lot. The other three families show shifts between −10% and +6%, and two no-shift simulations raise no alert.

The same structure maps onto a cloud data platform: the layered tables to a lakehouse, the registry to a managed model registry, the scoring job to a scheduled job, the dashboard to a BI tool. None of that infrastructure is used here; everything runs locally.

## Tests

26 tests ([`tests/test_planner.py`](tests/test_planner.py)) cover:

* the simulation is deterministic, sales never exceed demand, stock balances every week, orders never exceed factory hours, and replaying today's rule reproduces the history;
* the production plan keeps the most profitable hours first;
* the warehouse passes all nine checks, never loads the true demand, and **each check fails when a problem is injected**;
* **no leakage**: features, training data and forecasts are unchanged when the future is altered;
* error measures match hand calculation, gradient boosting beats every baseline overall and in each family, and upper forecasts cover more outcomes as the quantile rises;
* the forecast model beats today's rule on the same demand, and service rises with more cover or a higher quantile;
* the registry round-trips, the scoring plan respects capacity, and the monitor flags the planted shift and nothing else, including when no shift exists.

CI runs them on Python 3.10, 3.11 and 3.12 and then runs the whole pipeline.

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q          # 26 tests (about 1.5 minutes)
python -m planner.run        # regenerates results/, figures/ and docs/index.html (about 40 s)
```

```
planner/simulate.py     the fictional manufacturer and its three source systems
planner/inventory.py    stock and production engine, factory-hours linear programme
planner/warehouse.py    loads the systems and builds the SQL layers (planner/sql)
planner/forecast.py     features, models, rolling retraining, backtest, error measures
planner/policies.py     stock policies replayed over the test year
planner/registry.py     model versions and model cards
planner/score.py        the scoring job: next week's order plan
planner/monitor.py      accuracy and demand-shift monitoring
planner/dashboard.py    builds the dashboard (docs/index.html; Plotly.js, MIT, is bundled in docs/)
planner/run.py          runs everything
tests/                  unit, leakage and end-to-end tests
results/                generated tables (markdown, CSV, JSON, model card)
```

## Limitations

* **Simulated data.** Real demand has promotions, price changes and supplier problems that are not modelled, and the patterns here were put there by construction.
* **A simplification in the replay.** Policies are compared on the same true demand, but the forecasts use sales as recorded under the old rule even when a replayed policy would have sold a little more or less.
* **Censored demand is not corrected.** Sales during a stockout understate demand. The models get a stock-out flag but do not estimate the missing demand, so they probably under-forecast a little.
* **One horizon, one rule family.** Four-week demand and weekly order-up-to policies. Real planning may need several horizons, batch sizes and supplier constraints.
* **Quantile forecasts run low.** See the table above; the dial is calibrated by replay, not by its label.
* **No cloud deployment.** The scoring job and registry run locally.

## Author

Diyar Kostek. Built as a portfolio project drawing on supply-chain analytics experience.

Released under the [MIT License](LICENSE).
