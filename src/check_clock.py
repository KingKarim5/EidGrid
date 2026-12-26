"""Which file has the right clock? Compares main and UCI at different hour shifts, finds the hour main lacks, and uses solar noon as a referee."""

import pathlib, duckdb

R = pathlib.Path(__file__).resolve().parent.parent
c = duckdb.connect()
f = lambda p: f"read_csv('{(R / p).as_posix()}', header=true, sample_size=-1)"
for n, p in [("m", "data/raw/main/pgcb_V1_raw.csv"), ("u", "data/raw/uci/uci_asis.csv")]:
    c.execute(
        f"create table {n} as select datetime::timestamp t, demand_mw::double d, generation_mw::double g, gas::double gas, solar::double solar from {f(p)}"
    )
c.execute(
    f'create table b as select datetime::timestamp t, "Generation_MW"::double g, Solar::double solar from {f("data/raw/bengalgrid/BengalGrid_data.csv")}'
)
q = lambda t, s: (print("\n##", t), print(c.sql(s).df().to_string(index=False)))
q(
    "percent of UCI readings equal to main at main_time = uci_time + shift, by year (UCI hours 01-22)",
    """select year(u.t) y, """
    + ", ".join(f'round(100*avg((exists_{i})::int),1) "{s:+d}h"' for i, s in enumerate((-1, 0, 1, 2)))
    + """ from (select u.*, """
    + ", ".join(f"(m{i}.d is not null and m{i}.d=u.d and m{i}.g=u.g) exists_{i}" for i in range(4))
    + " from u "
    + " ".join(f"left join m m{i} on m{i}.t=u.t+interval ({s}) hour" for i, s in enumerate((-1, 0, 1, 2)))
    + ") u where minute(t)=0 and hour(t) between 1 and 22 group by 1 order by 1",
)
q(
    "rows per clock hour (on the hour), main / uci / bengalgrid",
    "select h, (select count(*) from m where minute(t)=0 and hour(t)=h) main, (select count(*) from u where minute(t)=0 and hour(t)=h) uci, (select count(*) from b where minute(t)=0 and hour(t)=h) bengalgrid from (select unnest(range(24)) h) order by 1",
)
q(
    "UCI 23:00 of day D: which main stamp holds the same reading? (percent of days)",
    """select round(100*avg((a.d=u.d and a.g=u.g)::int),1) main_D_00, round(100*avg((b.d=u.d and b.g=u.g)::int),1) main_Dplus1_00, round(100*avg((k.d=u.d and k.g=u.g)::int),1) main_D_23
 from u left join m a on a.t=u.t-interval 23 hour left join m b on b.t=u.t+interval 1 hour left join m k on k.t=u.t where hour(u.t)=23 and minute(u.t)=0""",
)
q(
    "solar: output-weighted average clock hour, March to October days (solar noon in Bangladesh is about 11:45 to 12:10)",
    " union all ".join(
        f"select '{n}' src, year(t) y, round(sum(solar*(hour(t)+minute(t)/60))/sum(solar),2) centre_hour, count(*) filter(solar>0) n from {n} where solar between 1 and 1500 and month(t) between 3 and 10 and minute(t)=0 and hour(t) between 4 and 20 and year(t)>=2019 group by 2"
        for n in ("m", "u", "b")
    )
    + " order by 1,2",
)
q(
    "solar by clock hour, 2024, mean MW",
    "select h, (select round(avg(solar)) from m where minute(t)=0 and hour(t)=h and year(t)=2024 and solar<1500) main, (select round(avg(solar)) from u where minute(t)=0 and hour(t)=h and year(t)=2024 and solar<1500) uci, (select round(avg(solar)) from b where minute(t)=0 and hour(t)=h and year(t)=2024 and solar<1500) bengalgrid from (select unnest(range(4,21)) h) order by 1",
)
q(
    "main around one midnight",
    "select t,d,g from m where t between '2024-05-05 21:00' and '2024-05-07 02:00' and (hour(t)>=21 or hour(t)<=2) order by t",
)
q(
    "uci around the same midnight",
    "select t,d,g from u where t between '2024-05-05 20:00' and '2024-05-07 02:00' and (hour(t)>=20 or hour(t)<=2) order by t",
)
q(
    "bengalgrid around the same midnight",
    "select t,g from b where t between '2024-05-05 21:00' and '2024-05-07 02:00' and (hour(t)>=21 or hour(t)<=2) order by t",
)
