"""Step 4: Eid al-Fitr's date is only settled the evening before. Forecasts made 7 days ahead must cope with two possible dates.
For each Fitr: forecast with the true date, with the other possible date, and with both (averaged). Usage: python src/moon.py lightgbm|<chronos setup> dev|test"""

import sys, numpy as np, pandas as pd
from common import *
from features import build
import contest as c


def alternative(year):
    """the other date the committee could have announced: Ramadan has 29 or 30 days"""
    e, s = eids(), ramadan()
    i = e.index[(e.eid == "fitr") & (e.date.dt.year == year)][0]
    n = (e.date[i] - s[year]).days
    a = e.copy()
    a.loc[i, "date"] = s[year] + pd.Timedelta(days=59 - n)
    return a, n


if __name__ == "__main__":
    model, split = sys.argv[1:3]
    y = hourly().demand_mw
    F, D = build(y)
    rows, keep = [], []
    years = range(2016, 2024) if split == "dev" else (2024, 2025)
    M = F.y.to_numpy(float).reshape(-1, 24)
    for yr in years:
        t = ramadan()[yr]
        e = eids()
        d0 = e[(e.eid == "fitr") & (e.date.dt.year == yr)].date.iloc[0]
        T = pd.date_range(d0 - pd.Timedelta(days=2), d0 + pd.Timedelta(days=5))
        alt, n = alternative(yr)
        F2, D2 = build(y, eid=alt)  # from day +6 the forecast is made after the announcement
        if model == "blend_effect":  # average of the two saved runs
            z = [np.load(c.P / f"moon_{split}_{n}.npz") for n in ("lightgbm", "effect")]
            mids = lambda key: {
                pd.Timestamp(str(d)): sum(
                    v[key][list(v["day"]).index(d)][:, v[key].shape[2] // 2] for v in z
                )[:, None]
                / 2
                for d in z[0]["day"]
            }
            A, B = mids("true"), mids("wrong")
        elif model == "lightgbm":
            A = {d: p for d, l, p in c.lightgbm(F, D, T, leads=(7,))}
            B = {d: p for d, l, p in c.lightgbm(F, D, T, leads=(7,), swap=(F2, D2))}
        else:
            A = {d: p for d, l, p in c.chronos(F, D, T, model, leads=(7,))}
            B = {d: p for d, l, p in c.chronos(F2, D2, T, model, leads=(7,))}
        for d in T:
            a = M[D.index.get_loc(d)]
            m = lambda p: p[:, p.shape[1] // 2]
            er = lambda p: np.nanmean(np.abs(p - a))
            rows.append(
                (yr, n, (d - d0).days, er(m(A[d])), er(m(B[d])), er((m(A[d]) + m(B[d])) / 2), np.nanmean(a))
            )
            keep.append((str(d.date()), A[d], B[d]))
    r = pd.DataFrame(rows, columns="year ramadan_days k true_date wrong_date both y".split())
    r.to_csv(OUT / f"moon_{split}_{model}.csv", index=False)
    np.savez_compressed(
        c.P / f"moon_{split}_{model}.npz",
        day=[k[0] for k in keep],
        true=np.stack([k[1] for k in keep]),
        wrong=np.stack([k[2] for k in keep]),
    )
    print(f"{split} {model}: average error (MW), 7 days ahead, day -2 to +5 of Eid al-Fitr")
    print(r.groupby("year")[["ramadan_days", "true_date", "wrong_date", "both"]].mean().round(0).to_string())
    print(r[["true_date", "wrong_date", "both"]].mean().round(0).to_dict())
    print(
        "on Eid day and the days either side:",
        r[r.k.abs() <= 1][["true_date", "wrong_date", "both"]].mean().round(0).to_dict(),
    )
