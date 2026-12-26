"""Step 1: build one clean hourly table. Usage: python src/clean.py
Main file = Mendeley (right clock, but its midnight reading is missing on almost every day).
Hours it lacks are filled from the UCI copy, whose clock runs one hour early, so UCI times are moved +1 hour.
Evidence for the clock: python src/check_clock.py"""

import pathlib, duckdb

R = pathlib.Path(__file__).resolve().parent.parent
OUT = R / "outputs"
OUT.mkdir(exist_ok=True)
c = duckdb.connect(str(R / "data/eidgrid.duckdb"))
c.execute("SET threads=4")
load = lambda p: f"read_csv('{(R / p).as_posix()}', header=true, sample_size=-1)"
num = "generation_mw::DOUBLE AS generation_mw, demand_mw::DOUBLE AS demand_mw, load_shedding::DOUBLE AS load_shedding"
c.execute(
    f"CREATE OR REPLACE TABLE raw_main AS SELECT row_number() OVER () + 1 AS src_row, datetime::TIMESTAMP AS datetime, {num} FROM {load('data/raw/main/pgcb_V1_raw.csv')}"
)
c.execute(
    f"CREATE OR REPLACE TABLE raw_uci AS SELECT src_row, datetime::TIMESTAMP + INTERVAL 1 HOUR AS datetime, {num} FROM {load('data/raw/uci/uci_asis.csv')}"
)
c.execute(
    f'CREATE OR REPLACE TABLE raw_bengalgrid AS SELECT datetime::TIMESTAMP AS datetime, "Generation_MW"::DOUBLE AS generation_mw FROM {load("data/raw/bengalgrid/BengalGrid_data.csv")}'
)
c.execute((R / "sql/clean.sql").read_text(encoding="utf8"))
c.execute(f"COPY hourly TO '{(OUT / 'hourly_clean.csv').as_posix()}' (HEADER)")
c.execute(
    f"COPY (SELECT * FROM corrections ORDER BY datetime, src_row) TO '{(OUT / 'corrections_log.csv').as_posix()}' (HEADER)"
)


def show(t, s):
    print("\n##", t)
    print(c.sql(s).df().to_string(index=False))


show(
    "row accounting (diff must be 0)",
    """SELECT (SELECT count(*) FROM raw_main) main_rows, (SELECT count(*) FROM raw WHERE source='uci') uci_rows_used, (SELECT count(*) FROM half_hour) half_hour, (SELECT count(*) FROM ranked WHERE rn>1) dup_dropped, (SELECT count(*) FROM one_per_hour) kept,
 (SELECT count(*) FROM raw)-(SELECT count(*) FROM half_hour)-(SELECT count(*) FROM ranked WHERE rn>1)-(SELECT count(*) FROM one_per_hour) AS diff""",
)
show(
    "hours",
    "SELECT demand_status, count(*) n, count(*) FILTER (hour(datetime)=0) at_midnight, min(datetime) first_t, max(datetime) last_t FROM hourly GROUP BY 1 ORDER BY 2 DESC",
)
show("corrections", "SELECT field, source, reason, count(*) n FROM corrections GROUP BY ALL ORDER BY n DESC")
show(
    "do the filled hours agree with BengalGrid's generation at the same time?",
    "SELECT count(*) n, round(100*avg((abs(o.gen-b.generation_mw)<=1)::INT),2) pct_same, round(100*avg((abs(o.gen/b.generation_mw-1)<=0.05)::INT),2) pct_within_5pct FROM one_per_hour o JOIN raw_bengalgrid b USING (datetime) WHERE o.source='uci' AND b.generation_mw>0",
)
show(
    "main vs UCI after the +1h move, demand only, by year",
    "SELECT year(m.datetime) y, count(*) n, round(100*avg((m.demand_mw=u.demand_mw)::INT),1) pct_same_demand, round(100*avg((abs(m.demand_mw/u.demand_mw-1)<=0.01)::INT),1) pct_within_1pct FROM raw_main m JOIN raw_uci u USING (datetime) WHERE u.demand_mw>0 GROUP BY 1 ORDER BY 1",
)
show(
    "still missing, by year",
    "SELECT year(datetime) y, count(*) FILTER (demand_mw IS NULL) missing, count(*) FILTER (demand_mw IS NULL AND hour(datetime)=0) of_which_midnight, max(demand_mw) hi, min(demand_mw) lo FROM hourly GROUP BY 1 ORDER BY 1",
)
