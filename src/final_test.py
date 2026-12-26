"""Step 6 of the plan: open the 2026 Eids once. Only generation is published for 2026, so every setup is run on generation.
Usage: python src/final_test.py <setups, comma separated>. Refuses to run twice for the same setup.
Add the word rehearsal to run the same code on the 2025 Eids instead, which are not secret."""

import sys, numpy as np, pandas as pd
from common import *
from features import build
import contest as c


def series():
    """BengalGrid generation, on the hour, with the same spike rule as the demand file (blanked, never repaired)"""
    b = (
        pd.read_csv(
            R / "data/raw/bengalgrid/BengalGrid_data.csv",
            usecols=["datetime", "Generation_MW"],
            parse_dates=["datetime"],
        )
        .drop_duplicates("datetime")
        .set_index("datetime")
        .Generation_MW.astype(float)
    )
    b = b[b.index.minute == 0]
    s = b.reindex(pd.date_range("2015-04-19", b.index.max().floor("D") - pd.Timedelta(hours=1), freq="h"))
    n = pd.concat([s.shift(k) for k in (-3, -2, -1, 1, 2, 3)], axis=1)
    near = n.median(axis=1)
    side = pd.concat([s.shift(1), s.shift(-1)], axis=1).mean(axis=1).fillna(near)
    return s.where(~(((s / near - 1).abs() > 0.25) & ((s / side - 1).abs() > 0.20)))


if __name__ == "__main__":
    F, D = build(series())
    split, year = ("rehearsal", 2025) if "rehearsal" in sys.argv else ("final", 2026)
    T = D.index[(D.group == "eid") & (D.index.year == year)]
    print("target days", len(T))
    for n in sys.argv[1].split(","):
        if split == "final" and (c.P / f"final_{n}.npz").exists():
            print(n, "already run, not repeated")
            continue
        r = (
            c.naive(F, D, T, n == "naive_eid")
            if n.startswith("naive")
            else c.lightgbm(F, D, T, () if n == "lightgbm" else ("replay", "replay_all"))
            if n.startswith("lightgbm")
            else c.chronos(F, D, T, n)
        )
        c.save(r, n, split)
        print("saved", n, flush=True)
