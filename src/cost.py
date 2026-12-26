"""Step 5: turn error into money. If a missing MW costs r times as much as an idle MW, the best plan is the r/(1+r) quantile of demand.
The safety margin is learned from the model's own Eid errors on 2016 to 2023, then judged on 2024 and 2025. Usage: python src/cost.py <setup> <fit split> <score split>"""

import sys, numpy as np, pandas as pd
from common import *
from features import build
from evaluate import load, mid


def pull(split, name, F, D, lead, group="eid"):
    R_ = load(split, [name])[name]
    M = pd.DataFrame(F.y.to_numpy(float).reshape(-1, 24), index=[str(d.date()) for d in D.index])
    g = dict(zip(M.index, D.group))
    k = [d for d, l in R_ if l == lead and g[d] == group]
    return (
        np.stack([mid(R_[(d, lead)]) for d in k]).ravel(),
        np.stack([M.loc[d].to_numpy() for d in k]).ravel(),
        np.stack([R_[(d, lead)] for d in k]).reshape(-1, R_[(k[0], lead)].shape[1]),
    )


def cost(plan, y, r):
    ok = np.isfinite(y) & np.isfinite(plan)
    e = (y - plan)[ok]
    return np.where(e > 0, r * e, -e).mean(), (e > 0).mean()


if __name__ == "__main__":
    name, fit, score = sys.argv[1:4]
    F, D = build(hourly().demand_mw)
    rows = []
    for lead in (1, 7):
        pf, yf, _ = pull(fit, name, F, D, lead)
        ps, ys, qs = pull(score, name, F, D, lead)
        ok = np.isfinite(yf)
        rel = (yf / pf - 1)[ok]
        n0, _, _ = pull(score, "naive", F, D, lead)
        for r in (1, 2, 3, 5, 10):
            m = np.quantile(rel, r / (1 + r))
            row = dict(lead=lead, shortage_cost=r, margin_pct=100 * m)
            for lab, plan in [
                ("last_week", n0),
                ("forecast_only", ps),
                ("forecast_plus_10pct", ps * 1.1),
                ("learned_margin", ps * (1 + m)),
            ]:
                row[lab], row[lab + "_short"] = cost(plan, ys, r)
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"cost_{score}_{name}.csv", index=False)
    print(f"{name}: average cost per hour in Eid windows, in units of one idle MW ({score})")
    print(
        t.round(
            {
                "margin_pct": 1,
                **{c: 0 for c in t.columns if t[c].max() > 5},
                **{c: 2 for c in t.columns if c.endswith("_short")},
            }
        ).to_string(index=False)
    )
