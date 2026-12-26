"""Exploratory analysis of demand: trend, seasons, daily shape, weather, Ramadan. Then the Eid effect with weather taken out."""

import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
from eid_effect import window, daily, boot, K

style(plt)
h = hourly()
w = weather().reindex(h.index)
h = h.join(w)
h["hr"] = h.index.hour
cal = calendar(h.index.normalize().unique())
h["group"] = cal.group.reindex(h.index.normalize()).to_numpy()
d = h.groupby(h.index.normalize()).agg(
    dem=("demand_mw", "mean"),
    n=("demand_mw", "count"),
    peak=("demand_mw", "max"),
    t=("temp_c", "mean"),
    rh=("humidity", "mean"),
    shed=("load_shedding_mw", "mean"),
)
d = d[d.n >= 20]
d["group"] = cal.group
d["trend"] = d.dem.rolling("365D", center=True, min_periods=250).mean()
d["idx"] = 100 * d.dem / d.trend
o = d[d.group == "ordinary"]
y = d.groupby(d.index.year).agg(mean=("dem", "mean"), peak=("peak", "max"), shed=("shed", "mean"))
full = y.loc[2016:2025]
print("yearly mean, highest hour, mean load shedding (MW)\n", y.round(0).to_string())
print(
    f"growth 2016 to 2025: {100 * ((full['mean'].iloc[-1] / full['mean'].iloc[0]) ** (1 / 9) - 1):.1f}% a year"
)
wk = o.groupby(o.index.dayofweek).idx.mean()
print("weekday index (Mon=0):", wk.round(1).to_dict())
mo = o.groupby(o.index.month).idx.mean()
print("month index:", mo.round(0).to_dict())
b = pd.cut(o.t, np.arange(14, 35, 2))
print("demand index by daily mean temperature:", o.groupby(b, observed=True).idx.mean().round(0).to_dict())
print("correlation with temperature: all", round(o.idx.corr(o.t), 2))
s = h.demand_mw
print("autocorrelation:", {l: round(s.corr(s.shift(l)), 3) for l in (1, 24, 48, 168, 8760)})
# Figure 1: trend and load shedding
m = h.resample("MS").agg({"demand_mw": "mean", "load_shedding_mw": "mean"})
fig, ax = plt.subplots(2, 1, figsize=(10, 6), dpi=150, sharex=True, height_ratios=[2, 1])
for a, c, t in zip(ax, m, ("Monthly average demand (MW)", "Monthly average load shedding (MW)")):
    base(a)
    a.plot(m.index, m[c], color=C[0], lw=2)
    a.set_title(t, loc="left", fontsize=11.5, weight="bold")
    a.set_ylim(0)
    a.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
fig.suptitle(
    "Demand has nearly doubled since 2015, with a strong yearly cycle",
    x=0.012,
    ha="left",
    fontsize=15,
    weight="bold",
)
fig.tight_layout()
fig.savefig(OUT / "eda_trend.png")
plt.close(fig)
# Figure 2: daily shape, by season and Ramadan
h["idx"] = 100 * h.demand_mw / d.dem.reindex(h.index.normalize()).to_numpy()
S = {
    "Winter (Dec to Feb)": [12, 1, 2],
    "Pre-monsoon (Mar to May)": [3, 4, 5],
    "Monsoon (Jun to Sep)": [6, 7, 8, 9],
}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
q = h[h.group == "ordinary"]
for (n, ms), c in zip(S.items(), C):
    ax[0].plot(q[q.index.month.isin(ms)].groupby("hr").idx.mean(), color=c, lw=2.2, label=n)
rm = h[(h.group == "ramadan")]
ref = q[(q.index.month.isin(rm.index.month.unique()))]
ax[1].plot(ref.groupby("hr").idx.mean(), color=C[1], lw=2.2, label="Ordinary days, same months")
ax[1].plot(rm.groupby("hr").idx.mean(), color=C[0], lw=2.2, label="Ramadan")
for a, t in zip(ax, ("By season, ordinary days", "Ramadan")):
    base(a)
    a.set_title(t, loc="left", fontsize=11.5, weight="bold")
    a.set_xticks([0, 6, 12, 18, 23], ["00:00", "06:00", "12:00", "18:00", "23:00"])
    a.legend(frameon=False, loc="upper left", fontsize=9.5)
ax[0].set_ylabel("100 = that day's average")
ax[0].set_ylim(70, 140)
fig.suptitle(
    "Evening is the daily peak, and Ramadan lifts the hours before dawn",
    x=0.012,
    ha="left",
    fontsize=15,
    weight="bold",
)
fig.tight_layout()
fig.savefig(OUT / "eda_daily_shape.png")
plt.close(fig)
r1, r2 = rm.groupby("hr").idx.mean(), ref.groupby("hr").idx.mean()
print("Ramadan minus ordinary shape by hour:", (r1 - r2).round(1).to_dict())
# Figure 3: temperature
fig, a = plt.subplots(figsize=(8.5, 5), dpi=150)
base(a)
a.plot(o.t, o.idx, ".", ms=3, color=C[0], alpha=0.18)
g = o.groupby(b, observed=True)
g = g.filter(lambda x: len(x) >= 20).groupby(b, observed=True)
a.plot(g.t.mean(), g.idx.mean(), "o-", color=INK, lw=2, ms=7, mec="white", mew=1.5)
a.set_xlabel("Daily average temperature, °C (8 cities, weighted by population)")
a.set_ylabel("Daily demand (100 = yearly average)")
fig.suptitle("Warmer days use much more power", x=0.012, ha="left", fontsize=15, weight="bold")
fig.text(0.012, 0.9, "Each dot is one ordinary day. Black line: average for each 2 °C step.", color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(OUT / "eda_temperature.png")
plt.close(fig)


# Eid effect with weather taken out: learn from ordinary days how demand moves when they are warmer or damper than their matching days
def dev(x, rel):
    B = (
        sum(x.shift(-k, freq="D").reindex(x.index) for k in (14, 21, 28))
        + sum(x.shift(k, freq="D").reindex(x.index) for k in (14, 21, 28))
    ) / 6
    return (100 * (x / B - 1) if rel else x - B), B


f = d.asfreq("D")
y_, _ = dev(f.dem, True)
dt, tb = dev(f.t, False)
dh, _ = dev(f.rh, False)


def X(dt, tb, dh):
    return np.column_stack([dt, dt * (tb - 25), dh])


ok = (f.group == "ordinary") & y_.notna() & dt.notna() & dh.notna()
A = X(dt[ok], tb[ok], dh[ok])
coef = np.linalg.lstsq(A, y_[ok], rcond=None)[0]
r2 = 1 - ((y_[ok] - A @ coef) ** 2).sum() / (y_[ok] ** 2).sum()
print(
    f"\nweather model on {ok.sum()} ordinary days: +1C at 25C moves demand {coef[0]:.2f}%, extra per C of base temperature {coef[1]:.3f}, per humidity point {coef[2]:.3f}; explains {100 * r2:.0f}% of day-to-day deviation"
)
pv = lambda c: h.pivot_table(index=h.index.normalize(), columns="hr", values=c, dropna=False).pipe(
    lambda g: g.reindex(pd.date_range(g.index.min(), g.index.max()))
)
G, T, H = pv("demand_mw"), pv("temp_c"), pv("humidity")
e = eids()
e = e[e.flag != "no demand data"].reset_index(drop=True)
raw, adj = [], []
for t in e.date:
    p, _ = daily(*window(t, G))
    (ta, tb_), (ha, hb) = window(t, T), window(t, H)
    mt, bt, mh, bh = (np.nanmean(v, 1) for v in (ta, tb_, ha, hb))
    raw.append(p)
    adj.append(p - X(mt - bt, bt, mh - bh) @ coef)
raw, adj = np.array(raw), np.array(adj)
rows = []
for n in ("fitr", "adha", "all"):
    s = np.ones(len(e), bool) if n == "all" else (e.eid == n).to_numpy()
    lo, hi = boot(adj[s])
    rows += [(n, k, raw[s][:, i].mean(), adj[s][:, i].mean(), lo[i], hi[i]) for i, k in enumerate(K)]
z = pd.DataFrame(rows, columns="eid day raw adjusted lo hi".split())
z.round(2).to_csv(OUT / "eid_effect_weather_adjusted.csv", index=False)
np.save(OUT / "eid_effect_each_adjusted.npy", adj)
print(
    z[z.day.isin([-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 5, 7])]
    .assign(
        v=lambda x: (
            x.raw.round(1).astype(str)
            + " -> "
            + x.adjusted.round(1).astype(str)
            + " ["
            + x.lo.round(1).astype(str)
            + ","
            + x.hi.round(1).astype(str)
            + "]"
        )
    )
    .pivot(index="day", columns="eid", values="v")
    .to_string()
)
