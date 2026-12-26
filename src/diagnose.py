"""Checks on a raw file before cleaning. Usage: python src/diagnose.py data/raw/main/pgcb_V1_raw.csv"""

import sys, duckdb

c = duckdb.connect()
c.execute("SET threads=4")
c.execute(f"create table r as select * from read_csv('{sys.argv[1]}',header=true,sample_size=-1)")
q = lambda t, s: (print("\n##", t), print(c.sql(s).df().to_string(index=False)))
q(
    "identity: demand vs generation+shedding, by year",
    """select year(datetime) y,count(*) n,
 round(avg((abs(demand_mw-generation_mw-load_shedding)<=25)::int)*100,1) pct_demand_eq_gen_plus_shed,
 round(avg((abs(demand_mw-generation_mw)<=25)::int)*100,1) pct_demand_eq_gen,
 count(*) filter(load_shedding>50) n_shed,
 round(avg((abs(demand_mw-generation_mw-load_shedding)<=0.03*demand_mw)::int) filter(load_shedding>50)*100,1) pct_id_3pct_when_shed,
 round(median(demand_mw-generation_mw) filter(load_shedding>50)) med_dem_minus_gen, round(median(load_shedding) filter(load_shedding>50)) med_shed
 from r group by 1 order by 1""",
)
q(
    "midnight label test: median jump at 00:00 vs previous day 23:00 / next 01:00 / same-label-day 23:00",
    """
 with h as (select datetime t,median(demand_mw) d from r where minute(datetime)=0 group by 1)
 select year(a.t) y,round(median(abs(a.d-p.d))) prev23,round(median(abs(a.d-n.d))) next01,round(median(abs(a.d-s.d))) same_day_23,round(median(abs(n.d-p.d))) prev23_to_01
 from h a join h p on p.t=a.t-interval 1 hour join h n on n.t=a.t+interval 1 hour join h s on s.t=a.t+interval 23 hour where hour(a.t)=0 group by 1 order by 1""",
)
q(
    "duplicates",
    """with g as (select datetime,count(*) n,count(distinct demand_mw) v,max(demand_mw)-min(demand_mw) spread from r group by 1 having count(*)>1)
 select year(datetime) y,count(*) stamps,sum(n-1) extra_rows,count(*) filter(v=1) same_demand,count(*) filter(v>1) conflicting,max(spread) max_spread from g group by 1 order by 1""",
)
q("remarks vs minute", "select minute(datetime) m,remarks,count(*) n from r group by 1,2 order by 3 desc")
q(
    "demand jumps vs local median (+/-3h)",
    """with h as (select datetime t,median(demand_mw) d from r where minute(datetime)=0 group by 1),
 m as (select t,d,median(d) over (order by t range between interval 3 hour preceding and interval 3 hour following) md from h)
 select count(*) filter(abs(d/md-1)>.25) gt25,count(*) filter(abs(d/md-1)>.35) gt35,count(*) filter(abs(d/md-1)>.5) gt50,count(*) filter(d<2000) lt2000,count(*) filter(d>17500) gt17500 from m""",
)
q(
    "largest deviations",
    """with h as (select datetime t,median(demand_mw) d,median(generation_mw) g,median(load_shedding) s from r where minute(datetime)=0 group by 1),
 m as (select t,d,g,s,median(d) over (order by t range between interval 3 hour preceding and interval 3 hour following) md from h)
 select t,d,g,s,md,round(d/md-1,2) dev from m where abs(d/md-1)>.35 order by t limit 70""",
)
q(
    "missing hours by year/month (top)",
    """with f as (select unnest(generate_series(timestamp '2015-04-19',(select max(datetime) from r),interval 1 hour)) t)
 select strftime(t,'%Y-%m') ym,count(*) missing from f where t not in (select datetime from r) group by 1 order by 2 desc limit 14""",
)
