"""Step 3: the forecasting contest. Usage: python src/contest.py naive|lightgbm|chronos <setup> [dev|test]
Each target day gets one forecast made just before it starts (lead 1) and one made six days earlier (lead 7).
dev = 2016 to 2023, used for every choice. test = 2024 and 2025, run after the choices were frozen."""

import sys, time, numpy as np, pandas as pd
from common import *
from features import build, WIN

P = OUT / "forecasts"
P.mkdir(parents=True, exist_ok=True)
CTX, H = 8192, 168
Q = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def targets(D, split):
    d = D.index
    i = np.arange(len(D))
    if split == "test":
        return d[(d >= "2024-01-01") & (d <= "2025-12-31")]
    m = (d >= "2016-04-25") & (d < "2024-01-01")
    return d[m & ((D.group == "eid") | (i % 6 == 0))]  # every Eid-window day, every sixth other day


def multiplier(F, D):
    """actual / matching days for each Eid day in the window, then the average over earlier Eids of the same kind"""
    from eid_effect import window

    g = pd.DataFrame(F.y.to_numpy(float).reshape(-1, 24), index=D.index)
    rows = []
    for _, r in eids().iterrows():
        if r.date + pd.Timedelta(days=31) > D.index[-1]:
            continue
        a, b = window(r.date, g)
        rows.append((r.eid, r.date, a / b))

    def get(d):
        k = int(D.eid_day.get(d, 99))
        if abs(k) > WIN:
            return np.ones(24)
        t = d - pd.Timedelta(days=k)
        kind = "fitr" if D.which[d] > 0 else "adha"
        past = [m[k + 10] for e, u, m in rows if e == kind and u < t - pd.Timedelta(days=200)]
        return np.nanmean(past, 0) if past else np.ones(24)

    return get


def naive(F, D, T, adjust):
    M = F.y.to_numpy(float).reshape(-1, 24)
    pos = {d: i for i, d in enumerate(D.index)}
    f = multiplier(F, D) if adjust else None
    out = []
    for d in T:
        i = pos[d]
        a, b = M[i - 7], M[i - 14]
        if adjust:
            a, b = a / f(D.index[i - 7]), b / f(D.index[i - 14])
        p = np.where(np.isnan(a), b, a)
        p = p * f(d) if adjust else p
        for lead in (1, 7):
            out.append((d, lead, p[:, None]))
    return out


def lgb_frame(F, D, lead):
    n = len(D)
    M = F.y.to_numpy(float).reshape(-1, 24)
    s = pd.DataFrame(M)
    dm = pd.Series(np.nanmean(M, 1))
    o = lead  # last known day is i - lead
    near = np.abs(D.eid_day.to_numpy()) <= 7
    level = dm.where(~near).rolling(35, min_periods=10).mean().shift(o)
    wk = dm.rolling(7, min_periods=3).mean().shift(o)
    X = {"hour": np.tile(np.arange(24), n)}
    rep = lambda v: np.repeat(np.asarray(v, float), 24)
    X |= {"dow": rep(D.dow), "doy": rep(D.index.dayofyear), "week_level": rep(wk / level)}
    for c in (
        "holiday",
        "eid_to",
        "eid_since",
        "which",
        "ramadan_day",
        "temp",
        "hum",
        "replay",
        "replay_all",
    ):
        X[c] = F[c].to_numpy(float)
    for l in sorted({o, o + 1, 7, 14, 21}):
        X[f"lag{l}"] = (s.shift(l).div(level, axis=0)).to_numpy().ravel()
        X[f"lag{l}_eid"] = rep(pd.Series(D.eid_day.clip(-11, 11).to_numpy()).shift(l))
    t = pd.Series(F.temp.to_numpy(float).reshape(-1, 24).mean(1))
    X["temp_vs_week"] = rep(t - t.rolling(7).mean().shift(o))
    return pd.DataFrame(X, index=F.index), rep(level)


def lightgbm(F, D, T, drop=(), leads=(1, 7), swap=None):
    """swap: score with another calendar's features (used for the uncertain moon date); training never sees it"""
    import lightgbm as lgb

    out = []
    day = F.index.normalize()
    half = lambda d: pd.Timestamp(d.year, 1 if d.month <= 6 else 7, 1)
    tq = pd.DatetimeIndex([half(d) for d in T])  # retrained every January and July on everything before
    for lead in leads:
        X, lev = lgb_frame(F, D, lead)
        X = X.drop(columns=list(drop))
        y = F.y.to_numpy(float) / lev
        Z, zl = (X, lev) if swap is None else lgb_frame(*swap, lead)
        for q in tq.unique():
            cut = q - pd.Timedelta(days=1)
            tr = (day < cut) & np.isfinite(y) & (day >= D.index[60])
            m = lgb.LGBMRegressor(
                objective="l1",
                n_estimators=500,
                learning_rate=0.04,
                num_leaves=47,
                min_child_samples=60,
                colsample_bytree=0.7,
                subsample=0.8,
                subsample_freq=1,
                verbosity=-1,
                n_jobs=6,
                random_state=7,
            ).fit(X[tr], y[tr])
            dd = T[tq == q]
            te = day.isin(dd)
            p = (m.predict(Z[te][X.columns]) * zl[te]).reshape(-1, 24)
            out += [(d, lead, v[:, None]) for d, v in zip(dd, p)]
    return out


SETUPS = {
    "alone": [],
    "flag": ["holiday"],
    "flag_weather": ["holiday", "temp", "hum"],
    "clock": ["holiday", "eid_to", "eid_since", "which", "ramadan_day", "temp", "hum"],
}
SETUPS |= {
    "replay": SETUPS["clock"] + ["replay"],
    "replay_all": SETUPS["clock"] + ["replay_all"],
    "splice": SETUPS["clock"],
    "effect": ["fixed_holiday", "temp", "hum"],
    "effect_gap": ["fixed_holiday", "temp", "hum"],
}
_PIPE = None


def pipe():
    global _PIPE
    if _PIPE is None:
        import torch
        from chronos import Chronos2Pipeline

        _PIPE = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda", dtype=torch.bfloat16)
    return _PIPE


def item(F, D, i, cov, splice):
    """model input for a forecast made just before day i"""
    a, b = max(0, i * 24 - CTX), i * 24
    y = F["y"].to_numpy()
    c = {k: F[k].to_numpy() for k in cov}
    past = {k: v[a:b] for k, v in c.items()}
    tgt = y[a:b]
    if splice:  # put last year's same Eid, 28 days before to 14 after, in front of a shortened recent history, rescaled to today's level
        ks = D.eid_day.to_numpy()[i : i + 7]
        j = i + int(np.abs(ks).argmin())
        if abs(D.eid_day.iloc[j]) <= WIN:
            t = D.index[j] - pd.Timedelta(days=int(D.eid_day.iloc[j]))
            e = eids().set_index("date").eid
            prev = [u for u in e.index[e == e[t]] if u < t]
            if prev:
                p = D.index.get_loc(prev[-1])
                s0, s1 = max(0, p - 28) * 24, (p + 15) * 24
                seg = y[s0:s1]
                a2 = max(b - (CTX - (s1 - s0)), s1)
                lv = np.nanmean(y[max(0, b - 28 * 24) : b]) / np.nanmean(seg[: 14 * 24])
                tgt = np.concatenate([seg * lv, y[a2:b]])
                past = {k: np.concatenate([v[s0:s1], v[a2:b]]) for k, v in c.items()}
    x = {"target": tgt.astype("float32")}
    if cov:
        x["past_covariates"] = past
        x["future_covariates"] = {k: v[b : b + H] for k, v in c.items()}
    return x


def chronos(F, D, T, name, batch=64, leads=(1, 7)):
    cov = SETUPS[name]
    pos = {d: i for i, d in enumerate(D.index)}
    want = {}
    for d in T:
        for lead in leads:
            want.setdefault(pos[d] - lead + 1, []).append((d, lead))
    mult = None
    if name.startswith(
        "effect"
    ):  # take past Eid effects out of the history, forecast a normal week, then put the effect back
        f = multiplier(F, D)
        mult = np.stack([f(d) for d in D.index]).ravel()
        flat = np.where(mult == 1, 1, np.nan) if name == "effect_gap" else 1 / mult
        F = F.assign(y=(F.y * flat).astype("float32"))
        mult = np.concatenate([mult, np.ones(H)])
    F2 = pd.concat([F, F.iloc[-H:].assign(y=np.nan)])
    idx = sorted(want)
    out = []
    t0 = time.time()
    p = pipe()
    for s in range(0, len(idx), 48):
        part = idx[s : s + 48]
        q, _ = p.predict_quantiles(
            [item(F2, D, i, cov, name == "splice") for i in part],
            prediction_length=H,
            quantile_levels=Q,
            batch_size=batch,
            context_length=CTX,
        )
        for i, z in zip(part, q):
            z = np.asarray(z.float().cpu())[0]
            z = z if mult is None else z * mult[i * 24 : i * 24 + H, None]
            out += [(d, l, z[(l - 1) * 24 : l * 24]) for d, l in want[i]]
        if s % 480 == 0:
            print(f"  {name}: {s + len(part)}/{len(idx)} origins, {time.time() - t0:.0f}s", flush=True)
    return out


def save(out, name, split):
    np.savez_compressed(
        P / f"{split}_{name}.npz",
        day=np.array([str(d.date()) for d, _, _ in out]),
        lead=np.array([l for _, l, _ in out]),
        p=np.stack([v for _, _, v in out]).astype("float32"),
    )


if __name__ == "__main__":
    kind, name = sys.argv[1], sys.argv[2]
    F, D = build(hourly().demand_mw)
    for split in sys.argv[3].split(","):
        T = targets(D, split)
        t0 = time.time()
        r = (
            naive(F, D, T, name == "naive_eid")
            if kind == "naive"
            else lightgbm(F, D, T, () if name == "lightgbm" else ("replay", "replay_all"))
            if kind == "lightgbm"
            else chronos(F, D, T, name)
        )
        save(r, name, split)
        print(f"{split} {name}: {len(r)} forecasts in {time.time() - t0:.0f}s", flush=True)
