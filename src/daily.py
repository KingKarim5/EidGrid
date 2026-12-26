"""Is short memory the cause? Repeat the Chronos-2 setups on daily averages, where its memory covers the whole history. Usage: python src/daily.py dev|test"""

import sys, numpy as np, pandas as pd
from common import *
from features import build
import contest as c

NAMES = ["alone", "flag", "flag_weather", "clock", "replay", "replay_all"]
if __name__ == "__main__":
    split = sys.argv[1]
    F, D = build(hourly().demand_mw)
    day = F.index.normalize()
    f = F.groupby(day).mean()
    f["y"] = F.y.groupby(day).agg(lambda v: v.mean() if v.notna().sum() >= 20 else np.nan)
    T = c.targets(D, split)
    pos = {d: i for i, d in enumerate(D.index)}
    y = f.y.to_numpy()
    p = c.pipe()
    rows = []
    for n in NAMES:
        cov = c.SETUPS[n]
        want = {}
        for d in T:
            for l in (1, 7):
                if pos[d] - l + 1 + 7 <= len(f):
                    want.setdefault(pos[d] - l + 1, []).append((d, l))
        idx = sorted(want)
        for s in range(0, len(idx), 64):
            part = idx[s : s + 64]
            items = []
            for i in part:
                x = {"target": y[:i].astype("float32")}
                if cov:
                    x["past_covariates"] = {k: f[k].to_numpy()[:i] for k in cov}
                    x["future_covariates"] = {k: f[k].to_numpy()[i : i + 7] for k in cov}
                items.append(x)
            q, _ = p.predict_quantiles(
                items,
                prediction_length=7,
                quantile_levels=[0.1, 0.5, 0.9],
                batch_size=64,
                context_length=8192,
            )
            for i, z in zip(part, q):
                z = np.asarray(z.float().cpu())[0]
                rows += [
                    (
                        str(d.date()),
                        l,
                        D.group[d],
                        int(D.eid_day[d]),
                        n,
                        abs(z[l - 1, 1] - y[pos[d]]),
                        y[pos[d]],
                    )
                    for d, l in want[i]
                ]
        print(n, "done", flush=True)
    r = pd.DataFrame(rows, columns="day lead group k setup ae y".split()).dropna()
    r.to_csv(OUT / f"daily_{split}.csv", index=False)
    g = r.groupby(["lead", "setup", "group"])
    print(
        (100 * g.ae.mean() / g.y.mean())
        .unstack()
        .loc[lambda x: [(l, n) for l in (1, 7) for n in NAMES]]
        .round(1)
        .to_string()
    )
