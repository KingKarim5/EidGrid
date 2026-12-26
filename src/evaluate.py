"""Score the contest. Usage: python src/evaluate.py dev|test|rehearsal|final. Every setup is scored on exactly the same hours."""

import sys, numpy as np, pandas as pd
from common import *
from features import build

P = OUT / "forecasts"
rng = np.random.default_rng(7)
ORDER = [
    "naive",
    "naive_eid",
    "lightgbm",
    "lightgbm_noreplay",
    "alone",
    "flag",
    "flag_weather",
    "clock",
    "replay",
    "replay_all",
    "splice",
    "effect",
    "effect_gap",
    "blend",
    "blend_effect",
]
LABEL = {
    "naive": "1. Same hour last week",
    "naive_eid": "1b. Last week x average past Eid effect",
    "lightgbm": "2. LightGBM, trained",
    "lightgbm_noreplay": "2b. LightGBM without replay",
    "alone": "3. Chronos-2 alone",
    "flag": "4. + holiday flag",
    "flag_weather": "4b. + holiday flag and weather",
    "clock": "5. + Eid clock and weather",
    "replay": "6. + Eid replay, last year",
    "replay_all": "6b. + Eid replay, average of past years",
    "splice": "6c. + last year's Eid placed in its history",
    "effect": "6d. Eid effect taken out, then replayed",
    "effect_gap": "6e. Eid days hidden, then effect replayed",
    "blend": "7. Average of LightGBM and 6b",
    "blend_effect": "7b. Average of LightGBM and 6d",
}
BLEND = {"blend": ("lightgbm", "replay_all"), "blend_effect": ("lightgbm", "effect")}


def load(split, names=None):
    out = {}
    for n in names or ORDER:
        f = P / f"{split}_{n}.npz"
        if f.exists():
            z = np.load(f)
            out[n] = {(str(d), int(l)): p for d, l, p in zip(z["day"], z["lead"], z["p"])}
    for w in [w for w in BLEND if names is None or w in names]:  # middle forecast of the two models, averaged
        a, b = (out.get(n) or load(split, [n]).get(n) for n in BLEND[w])
        if a and b:
            out[w] = {k: (mid(a[k]) + mid(b[k]))[:, None] / 2 for k in a if k in b}
    return out


def mid(p):
    return p[:, p.shape[1] // 2]


def day_errors(split, F, D, names=None):
    R_ = load(split, names)
    M = pd.DataFrame(F.y.to_numpy(float).reshape(-1, 24), index=[str(d.date()) for d in D.index])
    rows = []
    keys = sorted(set.intersection(*[set(v) for v in R_.values()]))
    g = dict(zip(M.index, D.group))
    k = dict(zip(M.index, D.eid_day))
    e = eids()
    for d, l in keys:
        a = M.loc[d].to_numpy()
        ok = np.isfinite(a) & np.all([np.isfinite(mid(v[(d, l)])) for v in R_.values()], 0)
        if ok.sum() < 20:
            continue
        t = pd.Timestamp(d) - pd.Timedelta(days=int(k[d]))
        ev = f"{e.set_index('date').eid[t]} {t.year}" if g[d] == "eid" else ""
        for n, v in R_.items():
            p = v[(d, l)]
            r = dict(
                day=d,
                lead=l,
                group=g[d],
                eid=ev,
                k=k[d],
                setup=n,
                ae=np.abs(mid(p) - a)[ok].mean(),
                bias=(mid(p) - a)[ok].mean(),
                y=a[ok].mean(),
            )
            if p.shape[1] > 1:
                r["in80"] = ((a >= p[:, 1]) & (a <= p[:, -2]))[ok].mean()
            rows.append(r)
    return pd.DataFrame(rows)


def table(E):
    g = E.groupby(["lead", "setup", "group"]).agg(mae=("ae", "mean"), y=("y", "mean"), n=("day", "nunique"))
    g["pct"] = 100 * g.mae / g.y
    return g


def per_eid(E):
    return E[E.group == "eid"].groupby(["lead", "eid", "setup"]).ae.mean().unstack()


def compare(pe, a, b):
    d = (pe[a] - pe[b]).to_numpy()
    bs = d[rng.integers(0, len(d), (20000, len(d)))].mean(1)
    return d.mean(), *np.percentile(bs, [2.5, 97.5]), int((d < 0).sum()), len(d)


if __name__ == "__main__":
    split = sys.argv[1]
    if split in ("final", "rehearsal"):
        from final_test import series

        y = series()  # generation: the only series published for 2026
    else:
        y = hourly().demand_mw
    F, D = build(y)
    E = day_errors(split, F, D)
    E.to_csv(OUT / f"scores_{split}_by_day.csv", index=False)
    t = table(E)
    names = [n for n in ORDER if n in E.setup.unique()]
    for lead in (1, 7):
        u = t.loc[lead].unstack("group")
        u = u.loc[names]
        s = pd.DataFrame(
            {
                f"{g} {m}": u[m][g].round(0 if m == "mae" else 1)
                for g in ("eid", "ramadan", "ordinary")
                if g in u["mae"]
                for m in ("mae", "pct")
            }
        )
        s.index = [LABEL[n] for n in names]
        print(
            f"\n=== {split}, forecast made {'the day before' if lead == 1 else '7 days ahead'} | average error in MW and % | days: {u['n'].iloc[0].to_dict()}\n{s.to_string()}"
        )
        s.to_csv(OUT / f"scores_{split}_lead{lead}.csv")
    pe = per_eid(E)
    print("\nEid-window error by Eid (MW), 7 days ahead\n", pe.loc[7][names].round(0).to_string())
    pe.round(1).to_csv(OUT / f"scores_{split}_by_eid.csv")
    print(
        "\npaired differences in Eid-window error (negative = first is better) [95% from resampling Eids], wins"
    )
    for lead in (1, 7):
        for a, b in [
            ("alone", "naive"),
            ("flag", "alone"),
            ("flag_weather", "flag"),
            ("clock", "flag_weather"),
            ("replay", "clock"),
            ("replay_all", "clock"),
            ("splice", "clock"),
            ("effect", "flag_weather"),
            ("effect", "replay_all"),
            ("effect", "naive_eid"),
            ("effect", "lightgbm"),
            ("blend_effect", "lightgbm"),
            ("blend_effect", "blend"),
            ("replay_all", "naive_eid"),
            ("replay_all", "lightgbm"),
            ("lightgbm", "lightgbm_noreplay"),
            ("blend", "lightgbm"),
            ("blend", "replay_all"),
        ]:
            if a in names and b in names:
                m, lo, hi, w, n = compare(pe.loc[lead], a, b)
                print(
                    f"  lead {lead}: {a:12s} vs {b:18s} {m:7.0f} MW [{lo:6.0f},{hi:6.0f}]  better in {w} of {n}"
                )
    if "in80" in E:
        c = (
            E[E.setup.isin(["alone", "clock", "replay", "replay_all", "splice", "effect"])]
            .groupby(["lead", "setup", "group"])
            .in80.mean()
            .unstack()
        )
        print("\nshare of hours inside the 80% range\n", (100 * c).round(0).to_string())
