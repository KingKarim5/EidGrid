-- EidGrid step 1: clean the hourly grid file. Every row that is dropped or changed lands in `corrections`.
-- Input : raw_main and raw_uci (loaded by src/clean.py; src_row = row number in the original file; UCI clock already moved +1 hour)
-- Output: hourly (one row per calendar hour, gaps kept as NULL), corrections, half_hour

-- 0. Main file first. UCI only supplies whole hours that the main file does not have (mostly midnight).
CREATE OR REPLACE TABLE raw AS
SELECT 'main' AS source, * FROM raw_main
UNION ALL
SELECT 'uci', u.* FROM raw_uci u
WHERE minute(u.datetime) = 0 AND NOT EXISTS (SELECT 1 FROM raw_main m WHERE m.datetime = u.datetime);

-- 1. Readings taken at :30 are extra peak-time readings, not hours. Set aside, not deleted.
CREATE OR REPLACE TABLE half_hour AS SELECT * FROM raw WHERE minute(datetime) <> 0;

CREATE OR REPLACE TABLE on_hour AS
SELECT *, median(demand_mw) OVER near AS near_med
FROM raw WHERE minute(datetime) = 0
WINDOW near AS (ORDER BY datetime RANGE BETWEEN INTERVAL 3 HOUR PRECEDING AND INTERVAL 3 HOUR FOLLOWING);

-- 2. Duplicate timestamps: keep the reading closest to the surrounding hours (ties: first in file).
CREATE OR REPLACE TABLE ranked AS
SELECT *,
       row_number() OVER (PARTITION BY datetime ORDER BY abs(demand_mw - near_med), src_row) AS rn,
       count(*)     OVER (PARTITION BY datetime) AS copies,
       min(demand_mw) OVER (PARTITION BY datetime) <> max(demand_mw) OVER (PARTITION BY datetime) AS conflicting
FROM on_hour;

-- 3. Spike test: a reading is bad only if it is >25% away from the median of the six neighbouring
--    hours AND >20% away from the average of the hour before and the hour after. The second test
--    protects real ramps and real outages that last longer than one reading.
CREATE OR REPLACE TABLE one_per_hour AS
SELECT source, src_row, datetime, generation_mw AS gen, demand_mw AS dem, load_shedding AS shed
FROM ranked WHERE rn = 1;

CREATE OR REPLACE TABLE tested AS
WITH near AS (  -- each reading is sent to the six hours around it, then grouped: a hash join, not hours x hours
  SELECT datetime + to_hours(o) AS datetime, median(dem) AS near_dem
  FROM one_per_hour, (SELECT unnest([-3, -2, -1, 1, 2, 3]) AS o)
  GROUP BY 1
), n AS (
  SELECT a.*, near.near_dem, p.dem AS prev_dem, x.dem AS next_dem
  FROM one_per_hour a
  LEFT JOIN near ON near.datetime = a.datetime
  LEFT JOIN one_per_hour p ON p.datetime = a.datetime - INTERVAL 1 HOUR
  LEFT JOIN one_per_hour x ON x.datetime = a.datetime + INTERVAL 1 HOUR
)
SELECT *,
  abs(dem / near_dem - 1) > 0.25
    AND abs(dem / coalesce((prev_dem + next_dem) / 2, prev_dem, next_dem, near_dem) - 1) > 0.20 AS dem_bad,
  abs(gen / near_dem - 1) > 0.40 AS gen_bad,
  (shed > 6000 OR shed > 0.45 * near_dem) AS shed_bad
FROM n;

-- 4. Repair a bad demand reading only from the same row's own generation (+ shedding), and only if
--    that lands within 15% of the neighbouring hours. Otherwise blank it. Nothing is interpolated.
CREATE OR REPLACE TABLE fixed AS
SELECT *,
  CASE
    WHEN NOT dem_bad THEN dem
    WHEN NOT gen_bad AND NOT shed_bad AND abs((gen + shed) / near_dem - 1) <= 0.15 THEN gen + shed
    WHEN NOT gen_bad AND abs(gen / near_dem - 1) <= 0.15 THEN gen
  END AS dem_fixed,
  CASE WHEN gen_bad THEN NULL ELSE gen END AS gen_fixed,
  CASE WHEN shed_bad THEN NULL ELSE shed END AS shed_fixed
FROM tested;

CREATE OR REPLACE TABLE corrections AS
SELECT source, src_row, datetime, 'row' AS field, demand_mw AS old_value, NULL::DOUBLE AS new_value,
       CASE WHEN conflicting THEN 'duplicate hour, values differ: kept the one closest to neighbouring hours'
            ELSE 'duplicate hour, same demand: extra copy dropped' END AS reason
FROM ranked WHERE rn > 1
UNION ALL
SELECT source, src_row, datetime, 'demand_mw', dem, dem_fixed,
       CASE WHEN dem_fixed IS NULL THEN 'spike, no reliable replacement: blanked'
            ELSE 'spike: replaced from same row generation (+ shedding)' END
FROM fixed WHERE dem_bad
UNION ALL
SELECT source, src_row, datetime, 'generation_mw', gen, NULL, 'impossible against neighbouring hours: blanked' FROM fixed WHERE gen_bad
UNION ALL
SELECT source, src_row, datetime, 'load_shedding', shed, NULL, 'impossible against neighbouring hours: blanked' FROM fixed WHERE shed_bad;

-- 5. Full calendar so that gaps are visible.
CREATE OR REPLACE TABLE hourly AS
WITH spine AS (
  SELECT unnest(generate_series((SELECT min(datetime) FROM one_per_hour),
                                (SELECT max(datetime) FROM one_per_hour), INTERVAL 1 HOUR)) AS datetime
)
SELECT s.datetime, f.dem_fixed AS demand_mw, f.gen_fixed AS generation_mw, f.shed_fixed AS load_shedding_mw,
       CASE WHEN f.datetime IS NULL THEN 'missing in both files'
            WHEN f.dem_bad AND f.dem_fixed IS NULL THEN 'blanked'
            WHEN f.dem_bad THEN 'repaired'
            WHEN f.source = 'uci' THEN 'filled from UCI (+1h)' ELSE 'as recorded' END AS demand_status
FROM spine s LEFT JOIN fixed f USING (datetime) ORDER BY 1;
