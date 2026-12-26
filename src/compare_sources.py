"""Cross-check the three raw files. For 2026 Eids it counts hours only: their values stay unopened until the final test."""

import pathlib, duckdb

R = pathlib.Path(__file__).resolve().parent.parent
c = duckdb.connect()
f = lambda p: f"read_csv('{(R / p).as_posix()}', header=true, sample_size=-1)"
c.execute(
    f"create table m as select datetime::timestamp t, median(demand_mw::double) d, median(generation_mw::double) g, median(load_shedding::double) s, count(*) n from {f('data/raw/main/pgcb_V1_raw.csv')} group by 1"
)
c.execute(
    f"create table u as select datetime::timestamp t, median(demand_mw::double) d, median(generation_mw::double) g, median(load_shedding::double) s, count(*) n from {f('data/raw/uci/uci_asis.csv')} group by 1"
)
c.execute(
    f'create table b as select datetime::timestamp t, median("Generation_MW"::double) g, count(*) n from {f("data/raw/bengalgrid/BengalGrid_data.csv")} group by 1'
)
q = lambda t, s: (print("\n##", t), print(c.sql(s).df().to_string(index=False)))
q(
    "files",
    " union all ".join(
        f"select '{n}' src, sum(n) \"rows\", count(*) stamps, count(*) filter(minute(t)=0) on_hour, min(t) first_t, max(t) last_t from {x}"
        for n, x in [("main", "m"), ("uci", "u"), ("bengalgrid", "b")]
    ),
)
q(
    "main vs uci, shared stamps",
    "select count(*) shared, round(100*avg((m.d=u.d)::int),2) pct_same_demand, count(*) filter(abs(m.d-u.d)>0.05*u.d) differ_over_5pct, round(100*avg((m.g=u.g)::int),2) pct_same_gen, round(100*avg((m.s=u.s)::int),2) pct_same_shed from m join u using(t)",
)
q(
    "stamps in one but not the other (up to 17 Jun 2025 12:00)",
    "select (select count(*) from m where t<='2025-06-17 12:00' and t>='2015-04-19' and t not in (select t from u)) main_only, (select count(*) from u where t not in (select t from m)) uci_only",
)
q(
    "main vs bengalgrid generation, shared stamps",
    "select count(*) shared, round(100*avg((abs(m.g-b.g)<=1)::int),2) pct_same, count(*) filter(abs(m.g-b.g)>0.05*b.g) differ_over_5pct from m join b using(t)",
)
q(
    "sample disagreements main vs uci",
    "select t, m.d main_d, u.d uci_d, m.g main_g, u.g uci_g from m join u using(t) where abs(m.d-u.d)>0.05*u.d order by t limit 12",
)
q(
    "bengalgrid hours present in each 2026 Eid window, day -31 to +31 (counts only, max 1512)",
    "select e, count(b.t) hours_present from (values ('fitr',timestamp '2026-03-21'),('adha',timestamp '2026-05-28')) v(e,d) join b on minute(b.t)=0 and b.t>=d-interval 31 day and b.t<d+interval 32 day group by 1",
)
q(
    "missing on-the-hour stamps by year, main",
    "with f as (select unnest(generate_series(timestamp '2015-04-19',(select max(t) from m),interval 1 hour)) t) select year(t) y,count(*) missing from f where t not in (select t from m) group by 1 order by 1",
)
