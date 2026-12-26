"""Charts for the contest. Usage: python src/contest_charts.py <chosen model>"""

import sys, numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
from evaluate import load, mid, LABEL, ORDER
from features import build

style(plt)
name = sys.argv[1]
E = pd.read_csv(OUT / "scores_test_by_day.csv")
E = E[E.lead == 7]
F, D = build(hourly().demand_mw)
E26 = pd.read_csv(OUT / "scores_final_by_day.csv")
E26 = E26[E26.lead == 7]
show = [n for n in ORDER if n in set(E.setup) - {"lightgbm_noreplay", "effect_gap", "blend"}]
fig, ax = plt.subplots(1, 3, figsize=(12.5, 0.42 * len(show) + 2.1), dpi=160, sharey=True)
for a, e, g, t in zip(
    ax,
    (E, E26, E),
    ("eid", "eid", "ordinary"),
    ("Eids of 2024 and 2025 (40 days)", "Eids of 2026 (20 days)", "Ordinary days, 2024 and 2025"),
):
    v = e[e.group == g].groupby("setup").ae.mean()[show]
    y = np.arange(len(show))[::-1]
    a.barh(y, v, height=0.55, color=[C[0] if n == name else "#b9c6d6" for n in show])
    for yy, x in zip(y, v):
        a.text(x + v.max() * 0.015, yy, f"{x:,.0f}", va="center", color=INK, fontsize=9.5)
    a.set_yticks(y, [LABEL[n] for n in show])
    a.spines[["top", "right", "bottom"]].set_visible(False)
    a.tick_params(length=0)
    a.set_xticks([])
    a.set_title(t, loc="left", fontsize=11, weight="bold")
    a.set_xlim(0, v.max() * 1.17)
ax[0].tick_params(axis="y", labelcolor=INK)
fig.suptitle(
    "Average error in MW, forecasts made 7 days ahead (lower is better)",
    x=0.012,
    ha="left",
    fontsize=14,
    weight="bold",
)
fig.text(
    0.012,
    0.012,
    "Each panel has its own scale. 2026 is scored on generation, the only series published for it.",
    color=INK2,
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.035, 1, 1))
fig.savefig(OUT / "contest_errors.png")
plt.close(fig)
R_ = load("test", ["alone", name])
M = pd.DataFrame(F.y.to_numpy(float).reshape(-1, 24), index=[str(d.date()) for d in D.index])
fig, ax = plt.subplots(2, 2, figsize=(11.5, 6.6), dpi=160)
for a, (_, r) in zip(ax.ravel(), eids()[lambda x: x.date.dt.year.isin([2024, 2025])].iterrows()):
    ds = [str((r.date + pd.Timedelta(days=k)).date()) for k in range(-2, 8)]
    x = np.arange(240) / 24 - 2
    base(a)
    a.plot(x, np.concatenate([M.loc[d] for d in ds]), color=INK, lw=1.8, label="Actual demand")
    a.plot(
        x, np.concatenate([mid(R_["alone"][(d, 7)]) for d in ds]), color=C[1], lw=1.6, label="Chronos-2 alone"
    )
    a.plot(
        x,
        np.concatenate([mid(R_[name][(d, 7)]) for d in ds]),
        color=C[0],
        lw=1.6,
        label=LABEL[name].split(". ", 1)[-1],
    )
    a.set_title(
        f"{'Eid al-Fitr' if r.eid == 'fitr' else 'Eid al-Adha'} {r.date.year}",
        loc="left",
        fontsize=11.5,
        weight="bold",
    )
    a.set_xticks(range(-2, 8))
    a.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
for a in ax[1]:
    a.set_xlabel("Days from Eid")
fig.legend(
    *ax[0, 0].get_legend_handles_labels(),
    loc="upper left",
    bbox_to_anchor=(0.004, 0.945),
    ncol=3,
    frameon=False,
)
fig.suptitle(
    "Forecasts made 7 days ahead against what happened (MW)", x=0.012, ha="left", fontsize=14, weight="bold"
)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "contest_examples.png")
plt.close(fig)
