"""Two static charts from the outputs of src/eid_effect.py."""

import pathlib, numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = pathlib.Path(__file__).resolve().parent.parent
OUT = R / "outputs"
INK, INK2, GRID, AXIS, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230"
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
z = np.load(OUT / "hour_profile.npz")
r = pd.read_csv(OUT / "eid_effect_by_day.csv")
K = np.arange(-10, 11)
NAME = {"fitr": "Eid al-Fitr", "adha": "Eid al-Adha"}


def base(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, dpi=160)
for ax, e in zip(axs, NAME):
    base(ax)
    d = r[r.eid == e]
    s = z["eid"] == e
    a, b = z["act"][s], z["base"][s]
    m = ~np.isnan(a) & ~np.isnan(b)
    each = 100 * (np.where(m, a, 0).sum(2) / np.where(m, b, 0).sum(2) - 1)
    ax.plot(K, each.T, color=AXIS, lw=0.8, alpha=0.75)
    ax.axhline(0, color=AXIS, lw=1.2)
    ax.fill_between(d.day, d.pct_lo, d.pct_hi, color=BLUE, alpha=0.14, lw=0)
    ax.plot(d.day, d.pct, color=BLUE, lw=2.2, solid_capstyle="round")
    y0 = d[d.day == 0].pct.iloc[0]
    ax.plot(0, y0, "o", ms=9, color=BLUE, mec="white", mew=2)
    ax.annotate(
        f"Eid day {y0:.0f}%".replace("-", "−"),
        (0, y0),
        xytext=(-12, -7),
        textcoords="offset points",
        ha="right",
        weight="bold",
        bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.85),
    )
    ax.set_title(f"{NAME[e]}, {s.sum()} Eids", loc="left", fontsize=11.5, weight="bold")
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_xlabel("Days from Eid")
axs[0].yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%".replace("-", "−") if v else "0%")
axs[0].set_ylabel("Demand against matching days")
fig.suptitle(
    "Bangladesh's electricity demand falls by about a fifth at Eid",
    x=0.012,
    y=0.985,
    ha="left",
    fontsize=15,
    weight="bold",
)
fig.text(
    0.012,
    0.895,
    "Blue: average, with 95% range from resampling whole Eids. Grey: each Eid from 2015 to 2025.",
    color=INK2,
)
fig.text(
    0.012,
    0.012,
    "Matching days: same weekday and hour in the 3 weeks either side of the window. Demand includes load shedding. Source: PGCB hourly data via Mendeley, gaps filled from UCI (both CC BY 4.0).",
    color=INK2,
    fontsize=8.8,
)
fig.tight_layout(rect=(0, 0.035, 1, 0.885))
fig.savefig(OUT / "eid_effect_by_day.png")
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True, dpi=160)
for ax, e in zip(axs, NAME):
    base(ax)
    s = z["eid"] == e
    a, b = z["act"][s][:, 10], z["base"][s][:, 10]
    ok = ~np.isnan(a) & ~np.isnan(b)
    # each Eid scaled by its own expected daily mean, so that later, larger years do not dominate
    sc = np.nanmean(b, 1, keepdims=True)
    A, Bm = [100 * np.nanmean(np.where(ok, v / sc, np.nan), 0) for v in (a, b)]
    ax.plot(range(24), Bm, color=ORANGE, lw=2.2, label="Expected on a matching day")
    ax.plot(range(24), A, color=BLUE, lw=2.2, label="Recorded on Eid day")
    g = A / Bm - 1
    i = int(np.argmin(g))
    ax.annotate(
        f"{100 * g[i]:.0f}% at {i:02d}:00".replace("-", "−"),
        (i, A[i]),
        xytext=(0, -20),
        textcoords="offset points",
        ha="center",
        weight="bold",
    )
    ax.annotate("Expected", (9, Bm[9]), xytext=(-12, 13), textcoords="offset points", ha="center", color=INK2)
    ax.annotate("Eid day", (3, A[3]), xytext=(0, -17), textcoords="offset points", ha="center", color=INK2)
    ax.set_title(NAME[e], loc="left", fontsize=11.5, weight="bold")
    ax.set_xticks([0, 6, 12, 18, 23], ["00:00", "06:00", "12:00", "18:00", "23:00"])
    ax.set_ylim(50, 120)
    ax.set_xlabel("Hour of Eid day")
axs[0].set_ylabel("Demand (100 = expected daily average)")
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc="upper left",
    bbox_to_anchor=(0.004, 0.915),
    ncol=2,
    frameon=False,
    handlelength=1.6,
)
fig.suptitle(
    "The biggest gap is during working hours, not the evening peak",
    x=0.012,
    y=0.985,
    ha="left",
    fontsize=15,
    weight="bold",
)
fig.tight_layout(rect=(0, 0, 1, 0.87))
fig.savefig(OUT / "eid_day_by_hour.png")
plt.close(fig)
