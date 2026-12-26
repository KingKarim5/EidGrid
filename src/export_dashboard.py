"""Collect the numbers the dashboard shows. Usage: python src/export_dashboard.py <chosen model>"""

import sys, numpy as np, pandas as pd
from common import *
from features import build
from evaluate import load, mid, LABEL, ORDER
from cost import pull
import contest as c

name = sys.argv[1]
X = OUT / "dashboard"
X.mkdir(exist_ok=True)
KIND = {"fitr": "Eid al-Fitr", "adha": "Eid al-Adha"}
e = eids()
rows, moon = [], []
F, D = build(hourly().demand_mw)
sets = [("test", F, D, "demand")]
if load("final", [name]):
    from final_test import series

    sets.append(("final", *build(series()), "generation"))
for split, F_, D_, unit in sets:
    R_ = load(split, [name, "naive"])
    M = pd.DataFrame(F_.y.to_numpy(float).reshape(-1, 24), index=[str(d.date()) for d in D_.index])
    for (d, l), p in R_[name].items():
        t = pd.Timestamp(d)
        if D_.group[t] != "eid":
            continue
        k = int(D_.eid_day[t])
        u = t - pd.Timedelta(days=k)
        lab = f"{KIND[e.set_index('date').eid[u]]} {u.year}"
        rows += [
            (t + pd.Timedelta(hours=h), lab, l, k, unit, M.loc[d][h], mid(p)[h], mid(R_["naive"][(d, l)])[h])
            for h in range(24)
        ]
    f = c.P / f"moon_{split}_{name}.npz"
    if f.exists():
        z = np.load(f)
        for d, a, b in zip(z["day"], z["true"], z["wrong"]):
            t = pd.Timestamp(str(d))
            moon += [
                (t + pd.Timedelta(hours=h), f"Eid al-Fitr {t.year}", mid(a)[h], mid(b)[h]) for h in range(24)
            ]
pd.DataFrame(rows, columns="datetime eid lead k series actual forecast last_week".split()).sort_values(
    ["datetime", "lead"]
).round(1).to_csv(X / "forecasts.csv", index=False)
pd.DataFrame(moon, columns="datetime eid true wrong".split()).round(1).to_csv(X / "moon.csv", index=False)
m = []
for l in (1, 7):
    p, y, _ = pull("dev", name, F, D, l)
    r = (y / p - 1)[np.isfinite(y)]
    m += [(l, round(q, 2), np.quantile(r, q)) for q in np.arange(0.5, 0.96, 0.01)]
pd.DataFrame(m, columns=["lead", "level", "margin"]).round(4).to_csv(X / "margins.csv", index=False)
s = pd.concat([pd.read_csv(OUT / f"scores_test_lead{l}.csv", index_col=0).assign(lead=l) for l in (1, 7)])
s.index.name = "setup"
s.columns = [x.replace(" ", "_") for x in s.columns]
n = pd.concat([pd.read_csv(OUT / f"scores_final_lead{l}.csv", index_col=0).assign(lead=l) for l in (1, 7)])
s = s.reset_index().merge(
    n.rename(columns={"eid mae": "eid26_mae", "eid pct": "eid26_pct"}).rename_axis("setup").reset_index(),
    on=["setup", "lead"],
)
s.to_csv(X / "scores.csv", index=False)
print("dashboard files", len(rows), len(moon), len(s))
