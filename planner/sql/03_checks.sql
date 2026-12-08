-- Data-quality checks. Each block returns one number: the count of violating rows.
-- The pipeline stops if any check returns more than zero.

-- check: panel_key_is_unique
SELECT COUNT(*) - COUNT(DISTINCT sku || '|' || week_start) FROM gold_weekly_panel;

-- check: panel_has_every_product_in_every_week
SELECT (SELECT COUNT(*) FROM raw_products) * (SELECT COUNT(DISTINCT week_start) FROM raw_inventory) - COUNT(*) FROM gold_weekly_panel;

-- check: weeks_are_contiguous
SELECT (MAX(week_idx) + 1) - COUNT(DISTINCT week_idx) FROM gold_weekly_panel;

-- check: every_sales_code_resolves_to_a_product
SELECT COUNT(*) FROM stg_sales WHERE sku IS NULL;

-- check: no_sale_lost_or_invented_in_cleaning
SELECT ABS((SELECT SUM(units_sold) FROM stg_sales) - (SELECT SUM(units_sold) FROM gold_weekly_panel));

-- check: units_and_stock_are_non_negative
SELECT COUNT(*) FROM gold_weekly_panel WHERE units_sold < 0 OR units_produced < 0 OR on_hand_end < 0 OR net_revenue < 0;

-- check: production_stays_within_factory_capacity
SELECT COUNT(*) FROM (
    SELECT p.factory, p.week_start, SUM(p.hours_used) AS h
    FROM gold_weekly_panel p GROUP BY p.factory, p.week_start
) x JOIN raw_factories f ON f.factory = x.factory
WHERE x.h > f.weekly_capacity_hours + 0.5;

-- check: stock_balance_identity_holds
-- on_hand(t) = on_hand(t-1) + arrivals(t) - sold(t), and goods ordered in week t are produced in week t+1
-- and arrive in week t+4, i.e. three weeks after the production week.
SELECT COUNT(*) FROM (
    SELECT week_idx, on_hand_end,
           LAG(on_hand_end, 1) OVER w AS prev_stock,
           LAG(units_produced, 3) OVER w AS arrivals,
           units_sold
    FROM gold_weekly_panel WINDOW w AS (PARTITION BY sku ORDER BY week_idx)
) WHERE week_idx >= 4 AND on_hand_end <> prev_stock + arrivals - units_sold;

-- check: revenue_is_consistent_with_units
SELECT COUNT(*) FROM gold_weekly_panel WHERE (units_sold = 0) <> (net_revenue = 0);
