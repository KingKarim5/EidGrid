"""Everything a forecast may use: demand, calendar, weather, and 'Eid replay' (last year's demand lined up by distance from Eid)."""

import numpy as np, pandas as pd
from common import *

FIXED = [(2, 21), (3, 26), (4, 14), (5, 1), (12, 16), (12, 25)]  # yearly public holidays with fixed dates
WIN = 10


def build(series, eid=None, ram=None):
    """series: hourly demand or generation with a full hourly index. Returns (hourly frame, day frame).
    Replay only ever uses events at least 200 days before the target day, so nothing from the future leaks in (src/leak_check.py tests this)."""
    e = eids() if eid is None else eid
    r = ramadan() if ram is None else ram
    y = series.asfreq("h")
    days = pd.date_range(y.index[0].normalize(), y.index[-1].normalize())
    Y = pd.DataFrame({"v": y.to_numpy()}, index=y.index)
    M = Y.v.to_numpy()
    full = pd.date_range(days[0], periods=len(days) * 24, freq="h")
    M = Y.v.reindex(full).to_numpy().reshape(-1, 24)
    cal = calendar(days, e, r)
    pos = {d: i for i, d in enumerate(days)}
    near = np.abs(cal.eid_day.to_numpy()) <= WIN
    # normal level around each day: mean of the 28 days either side, without Eid windows
    dm = pd.Series(np.nanmean(np.where(near[:, None], np.nan, M), 1), index=days)
    level = dm.rolling(57, center=True, min_periods=20).mean().to_numpy()
    lists = {k: list(e[e.eid == k].date) for k in ("fitr", "adha")}
    src = np.full((len(days), 12), -1)
    starts = r.to_dict()
    for i, d in enumerate(days):
        c = []
        k = cal.eid_day.iloc[i]
        if near[i]:
            kind = "fitr" if abs(cal.fitr.iloc[i]) <= abs(cal.adha.iloc[i]) else "adha"
            this = d - pd.Timedelta(days=int(k))
            c = [t + pd.Timedelta(days=int(k)) for t in lists[kind] if t < this - pd.Timedelta(days=200)][
                ::-1
            ]
        elif cal.ramadan_day.iloc[i] > 0:
            yr = max(a for a, s in starts.items() if s <= d)
            c = [
                starts[a] + pd.Timedelta(days=int(cal.ramadan_day.iloc[i]) - 1)
                for a in sorted(starts, reverse=True)
                if a < yr
            ]
        if not len(c):
            c = [d - pd.Timedelta(days=364)]
        for j, s in enumerate(c[:12]):
            src[i, j] = pos.get(s, -1)
    ratio = M / level[:, None]
    get = lambda j: np.where(src[:, j : j + 1] >= 0, ratio[np.maximum(src[:, j], 0)], np.nan)
    last = get(0)
    alls = np.nanmean(np.stack([get(j) for j in range(12)]), 0)
    first = np.arange(len(days)) < 330
    prof = np.nanmean(
        ratio[~near & first], 0
    )  # gap filler: average day shape of the first 11 months only, which is before every forecast
    fill = lambda a: np.where(np.isnan(a), prof, a)
    dow = days.dayofweek.to_numpy()
    hol = np.array([(d.month, d.day) in FIXED for d in days]) | (np.abs(cal.eid_day.to_numpy()) <= 1)
    k = cal.eid_day.to_numpy()
    which = np.where(np.abs(cal.fitr) <= np.abs(cal.adha), 1, -1) * (np.abs(k) < 15)
    fixed = np.array([(d.month, d.day) in FIXED for d in days])
    D = pd.DataFrame(
        {
            "holiday": hol.astype(float),
            "fixed_holiday": fixed.astype(float),
            "eid_to": np.clip(-k, 0, 15) * 1.0,
            "eid_since": np.clip(k, 0, 15) * 1.0,
            "which": which * 1.0,
            "ramadan_day": cal.ramadan_day * 1.0,
            "group": cal.group,
            "eid_day": k,
            "dow": dow,
        },
        index=days,
    )
    F = pd.DataFrame(
        {"y": M.ravel(), "replay": fill(last).ravel(), "replay_all": fill(alls).ravel()}, index=full
    )
    for c in ("holiday", "fixed_holiday", "eid_to", "eid_since", "which", "ramadan_day"):
        F[c] = np.repeat(D[c].to_numpy(), 24)
    w = weather().reindex(full)
    F["temp"] = w.temp_c.interpolate(limit=6)
    F["hum"] = w.humidity.interpolate(limit=6)
    return F.astype("float32"), D
