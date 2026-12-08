-- Gold layer: one tidy row per product and week, ready for forecasting.
-- The spine is every product in every week, so weeks without sales show up as zeros
-- instead of missing rows.

DROP TABLE IF EXISTS gold_weekly_panel;
CREATE TABLE gold_weekly_panel AS
WITH first_week AS (SELECT MIN(week_start) AS w0 FROM stg_inventory)
SELECT
    i.sku,
    p.family,
    p.factory,
    i.week_start,
    CAST(ROUND((JULIANDAY(i.week_start) - JULIANDAY(f.w0)) / 7.0) AS INTEGER) AS week_idx,
    COALESCE(s.units_sold, 0)          AS units_sold,
    COALESCE(s.net_revenue, 0.0)       AS net_revenue,
    COALESCE(pr.units_produced, 0)     AS units_produced,
    COALESCE(pr.hours_used, 0.0)       AS hours_used,
    i.on_hand_end,
    CASE WHEN i.on_hand_end = 0 THEN 1 ELSE 0 END AS stocked_out,
    p.price, p.cost, p.hours_per_unit
FROM stg_inventory i
CROSS JOIN first_week f
JOIN raw_products p        ON p.sku = i.sku
LEFT JOIN stg_sales s      ON s.sku = i.sku AND s.week_start = i.week_start
LEFT JOIN stg_production pr ON pr.sku = i.sku AND pr.week_start = i.week_start;

CREATE INDEX idx_panel ON gold_weekly_panel (sku, week_idx);

-- company-level weekly picture for the dashboard and for sanity checks
DROP TABLE IF EXISTS gold_weekly_totals;
CREATE TABLE gold_weekly_totals AS
SELECT week_idx, week_start,
       SUM(units_sold)                       AS units_sold,
       SUM(net_revenue)                      AS net_revenue,
       SUM(units_produced)                   AS units_produced,
       SUM(hours_used)                       AS hours_used,
       AVG(stocked_out)                      AS share_stocked_out,
       SUM(on_hand_end * cost)               AS inventory_value
FROM gold_weekly_panel
GROUP BY week_idx, week_start
ORDER BY week_idx;
