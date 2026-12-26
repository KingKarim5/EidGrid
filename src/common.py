"""Shared loading, calendar and chart style."""

import pathlib, numpy as np, pandas as pd

R = pathlib.Path(__file__).resolve().parent.parent
OUT = R / "outputs"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]


def hourly():
    return pd.read_csv(OUT / "hourly_clean.csv", parse_dates=["datetime"]).set_index("datetime")


def weather():
    return pd.read_csv(R / "data/raw/weather/weather_hourly.csv", parse_dates=["datetime"]).set_index(
        "datetime"
    )


def eids():
    return (
        pd.read_csv(R / "data/eid_dates_bd.csv", parse_dates=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )


def ramadan():
    return pd.read_csv(R / "data/ramadan_start_bd.csv", parse_dates=["start"]).set_index("year").start


def calendar(days, eid=None, ram=None):
    """One row per day: signed days from the nearest Eid of each kind (clipped at 15), Ramadan day, and the scoring group."""
    e = eids() if eid is None else eid
    r = ramadan() if ram is None else ram
    d = pd.DatetimeIndex(days)
    out = pd.DataFrame(index=d)
    for k in ("fitr", "adha"):
        x = np.array([(d - t).days for t in e[e.eid == k].date])
        out[k] = np.clip(x[np.abs(x).argmin(0), np.arange(len(d))], -15, 15)
    fit = {t.year: t for t in e[e.eid == "fitr"].date}
    rd = np.zeros(len(d), int)
    for y, s in r.items():
        n = (d - s).days + 1
        m = (d >= s) & (d < fit[y])
        rd[m] = n[m]
    out["ramadan_day"] = rd
    near = np.where(out.fitr.abs() <= out.adha.abs(), out.fitr, out.adha)
    out["eid_day"] = near
    out["group"] = np.where((near >= -2) & (near <= 7), "eid", np.where(rd > 0, "ramadan", "ordinary"))
    return out


def style(plt):
    plt.rcParams.update(
        {
            "font.family": ["Segoe UI", "DejaVu Sans"],
            "font.size": 10.5,
            "text.color": INK,
            "axes.edgecolor": AXIS,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.labelcolor": INK2,
        }
    )


def base(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
