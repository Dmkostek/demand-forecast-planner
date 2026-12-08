-- Silver layer: clean each source system and translate product codes.
--   * the sales system and the production system use different product codes, so a mapping
--     table joins them (and has a few duplicated rows)
--   * sales codes arrive with inconsistent case and stray spaces
--   * the sales system repeats a few rows and has no row at all for a week without sales

DROP TABLE IF EXISTS stg_sku_map;
CREATE TABLE stg_sku_map AS
SELECT DISTINCT UPPER(TRIM(sales_code)) AS sales_code, sku FROM raw_sku_map;

DROP TABLE IF EXISTS stg_sales;
CREATE TABLE stg_sales AS
WITH cleaned AS (
    SELECT m.sku, s.week_start, s.units_sold, s.net_revenue,
           ROW_NUMBER() OVER (PARTITION BY m.sku, s.week_start ORDER BY s.units_sold DESC) AS rn
    FROM raw_sales s
    LEFT JOIN stg_sku_map m ON UPPER(TRIM(s.sales_code)) = m.sales_code
)
SELECT sku, week_start, units_sold, net_revenue FROM cleaned WHERE rn = 1;

DROP TABLE IF EXISTS stg_production;
CREATE TABLE stg_production AS
SELECT sku, week_start, factory, SUM(units_produced) AS units_produced, SUM(hours_used) AS hours_used
FROM raw_production
GROUP BY sku, week_start, factory;

DROP TABLE IF EXISTS stg_inventory;
CREATE TABLE stg_inventory AS
SELECT sku, week_start, on_hand_end FROM raw_inventory;
