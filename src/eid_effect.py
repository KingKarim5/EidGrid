"""Step 2: demand on each day from 10 days before to 10 days after Eid, against the same weekday and hour
in the 3 weeks before and 3 weeks after that window. Uncertainty: resampling whole Eids, never hours."""

import pathlib, numpy as np, pandas as pd

R = pathlib.Path(__file__).resolve().parent.parent
OUT = R / "outputs"
rng = np.random.default_rng(7)
K = np.arange(-10, 11)
B = 10000
h = pd.read_csv(OUT / "hourly_clean.csv", parse_dates=["datetime"])
h["day"] = h.datetime.dt.normalize()
h["hr"] = h.datetime.dt.hour


def grid(col):
    g = h.pivot(index="day", columns="hr", values=col)
    return g.reindex(pd.date_range(g.index.min(), g.index.max()))


G = {"demand": grid("demand_mw"), "generation": grid("generation_mw")}
eids = pd.read_csv(R / "data/eid_dates_bd.csv", parse_dates=["date"])
eids = eids[eids.flag != "no demand data"].reset_index(drop=True)
# An Eid too close to the end of the file has no "after" weeks. It is reported separately (before-only baseline).
ADHA = {d.year: d for d in eids[eids.eid == "adha"].date}
LAST = G["demand"].dropna(how="all").index.max()
short = eids[eids.date + pd.Timedelta(days=31) > LAST]
eids = eids.drop(short.index).reset_index(drop=True)


def window(center, g, side="both"):
    """actual and baseline arrays, 21 days x 24 hours"""

    def get(k):
        d = center + pd.Timedelta(days=int(k))
        return g.loc[d].to_numpy(float) if d in g.index else np.full(24, np.nan)

    act = np.array([get(k) for k in K])
    base = np.full((21, 24), np.nan)
    for i, k in enumerate(K):
        pre = np.array([get(m) for m in range(-31, -10) if (m - k) % 7 == 0])
        post = np.array([get(m) for m in range(11, 32) if (m - k) % 7 == 0])
        ok = lambda a: np.where(
            (~np.isnan(a)).sum(0) >= 2, np.nansum(a, 0) / np.maximum((~np.isnan(a)).sum(0), 1), np.nan
        )
        P, Q, w = ok(pre), ok(post), (k + 21) / 42
        base[i] = {"both": (1 - w) * P + w * Q, "pre": P, "post": Q}[side]
    return act, base


def daily(act, base):
    m = ~np.isnan(act) & ~np.isnan(base)
    n = m.sum(1)
    a, b = np.where(m, act, 0).sum(1), np.where(m, base, 0).sum(1)
    pct = np.where(n >= 12, 100 * (a / np.where(b == 0, np.nan, b) - 1), np.nan)
    mw = np.where(n >= 12, (a - b) / np.maximum(n, 1), np.nan)
    return pct, mw


def boot(x):
    idx = rng.integers(0, len(x), (B, len(x)))
    return np.nanpercentile(np.nanmean(x[idx], axis=1), [2.5, 97.5], axis=0)


if __name__ == "__main__":
    W = [window(d, G["demand"]) for d in eids.date]
    pct = np.array([daily(*w)[0] for w in W])
    mw = np.array([daily(*w)[1] for w in W])
    hourpct = np.array([100 * (a / b - 1) for a, b in W])
    print(
        "coverage: usable hours per Eid window (max 504):",
        dict(
            zip(
                eids.eid.str[0] + eids.date.dt.year.astype(str),
                [int((~np.isnan(a) & ~np.isnan(b)).sum()) for a, b in W],
            )
        ),
    )
    t = eids[["eid", "date", "flag"]].copy()
    t["eid_day_%"] = pct[:, 10].round(1)
    t["eid_day_MW"] = mw[:, 10].round(0)
    t["lowest_day"] = K[np.nanargmin(pct, 1)]
    t["lowest_%"] = np.nanmin(pct, 1).round(1)
    t["mean_-2..+4_%"] = np.nanmean(pct[:, 8:15], 1).round(1)
    print(t.to_string(index=False))
    rows = []
    for name, sel in [("fitr", eids.eid == "fitr"), ("adha", eids.eid == "adha"), ("all", eids.eid != "")]:
        s = sel.to_numpy()
        m = np.nanmean(pct[s], 0)
        lo, hi = boot(pct[s])
        mm = np.nanmean(mw[s], 0)
        ml, mh = boot(mw[s])
        for i, k in enumerate(K):
            rows.append((name, k, s.sum(), m[i], lo[i], hi[i], mm[i], ml[i], mh[i]))
        on = [k for i, k in enumerate(K) if k <= 0 and (hi[i:11] < 0).all()]
        off = [k for i, k in enumerate(K) if k > 0 and hi[i] >= 0]
        print(
            f"\n{name}: sustained drop starts day {on[0] if on else None}; first later day whose interval reaches zero: {off[0] if off else 'none within 10 days'}"
        )
    r = pd.DataFrame(rows, columns="eid day n pct pct_lo pct_hi mw mw_lo mw_hi".split())
    r.round(2).to_csv(OUT / "eid_effect_by_day.csv", index=False)
    print(
        r.assign(c=r.apply(lambda x: f"{x.pct:6.1f} [{x.pct_lo:6.1f},{x.pct_hi:6.1f}]", axis=1))
        .pivot(index="day", columns="eid", values="c")
        .to_string()
    )
    # Placebo: same calculation on ordinary dates (no Eid window or Ramadan in reach)
    pl = []
    for y in range(2015, 2026):
        a = ADHA[y]
        for s in range(42, 225, 14):
            p, _ = daily(*window(a + pd.Timedelta(days=s), G["demand"]))
            pl.append(
                (
                    a + pd.Timedelta(days=s),
                    p[10],
                    np.nanmean(p[8:15]) if np.isfinite(p[8:15]).any() else np.nan,
                )
            )
    pl = pd.DataFrame(pl, columns=["date", "day0", "wk"]).dropna()
    print(
        f"\nplacebo dates n={len(pl)}: day-0 effect mean {pl.day0.mean():.1f}%, 95% range {np.percentile(pl.day0, 2.5):.1f}..{np.percentile(pl.day0, 97.5):.1f}; -2..+4 mean {pl.wk.mean():.1f}%, range {np.percentile(pl.wk, 2.5):.1f}..{np.percentile(pl.wk, 97.5):.1f}"
    )
    m11 = np.array([rng.choice(pl.day0, 11, replace=False).mean() for _ in range(20000)])
    print(
        "average of 11 random ordinary dates: 95%% range %.1f..%.1f, lowest %.1f"
        % (*np.percentile(m11, [2.5, 97.5]), m11.min())
    )
    pl.to_csv(OUT / "placebo.csv", index=False)
    print("\nsensitivity, Eid-day effect % (mean over Eids [95%]):")
    nc = (eids.flag != "covid").to_numpy()
    for lab, P in [
        ("main", pct),
        ("baseline before only", np.array([daily(*window(d, G["demand"], "pre"))[0] for d in eids.date])),
        ("baseline after only", np.array([daily(*window(d, G["demand"], "post"))[0] for d in eids.date])),
        (
            "generation instead of demand",
            np.array([daily(*window(d, G["generation"]))[0] for d in eids.date]),
        ),
    ]:
        for e in ("fitr", "adha"):
            s = (eids.eid == e).to_numpy()
            l, u = boot(P[s][:, 10])
            print(f"  {lab:30s}{e}: {np.nanmean(P[s][:, 10]):6.1f} [{l:.1f},{u:.1f}]", end="")
        print()
    for e in ("fitr", "adha"):
        s = (eids.eid == e).to_numpy() & nc
        l, u = boot(pct[s][:, 10])
        print(
            f"  without 2020-21               {e}: {np.nanmean(pct[s][:, 10]):6.1f} [{l:.1f},{u:.1f}] n={s.sum()}"
        )
    np.savez(
        OUT / "hour_profile.npz",
        hourpct=hourpct,
        act=np.array([w[0] for w in W]),
        base=np.array([w[1] for w in W]),
        eid=eids.eid.to_numpy(str),
        year=eids.date.dt.year.to_numpy(),
    )
    for e in ("fitr", "adha"):
        m = np.nanmean(hourpct[(eids.eid == e).to_numpy()][:, 10], 0)
        print(f"\n{e} Eid day by hour %:", " ".join(f"{i:02d}:{v:.0f}" for i, v in enumerate(m)))
    for d in short.date:
        p, m = daily(*window(d, G["demand"], "pre"))
        print(f"\nseparate, before-only baseline: adha {d.date()} Eid day {p[10]:.1f}% ({m[10]:.0f} MW)")
    cor = pd.read_csv(OUT / "corrections_log.csv", parse_dates=["datetime"])
    near = [
        ((cor.datetime.dt.normalize() - d).dt.days.abs() <= 10) & (cor.field == "demand_mw")
        for d in eids.date
    ]
    print(
        "demand values repaired or blanked inside the",
        len(eids),
        "Eid windows:",
        int(np.array(near).any(0).sum()),
    )
    rec = (eids.date.dt.year >= 2023).to_numpy()
    print(
        "\n2023-25 mean Eid-day MW drop:",
        {e: round(float(np.nanmean(mw[rec & (eids.eid == e).to_numpy()][:, 10]))) for e in ("fitr", "adha")},
    )
