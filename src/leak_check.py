"""Does any forecast use demand from after the moment it was made? Triple all demand from that moment on, forecast again, and compare with the same run on the true data.
Usage: python src/leak_check.py cpu|gpu"""

import sys, numpy as np, pandas as pd
from common import *
from features import build
import contest as c

y = hourly().demand_mw
names = (
    ["naive", "naive_eid", "lightgbm", "lightgbm_noreplay"]
    if sys.argv[1] == "cpu"
    else ["alone", "clock", "replay", "replay_all", "splice", "effect"]
)
bad = 0
F0, D0 = build(y)
e = eids()
days = [t for t in e.date if t.year in (2024, 2025)]
for t in days if sys.argv[1] == "gpu" else days[:1] + days[-1:]:
    for lead in (1, 7):
        start = t - pd.Timedelta(days=lead - 1)
        z = y.copy()
        z[z.index >= start] *= 3
        F, D = build(z)
        T = pd.DatetimeIndex([t])
        for n in names:
            run = lambda F, D: [
                v
                for _, l, v in (
                    c.naive(F, D, T, n == "naive_eid")
                    if n.startswith("naive")
                    else c.lightgbm(
                        F, D, T, () if n == "lightgbm" else ("replay", "replay_all"), leads=(lead,)
                    )
                    if n.startswith("lightgbm")
                    else c.chronos(F, D, T, n, leads=(lead,))
                )
                if l == lead
            ][0]
            d = np.nanmax(np.abs(run(F, D) - run(F0, D0)))
            bad += d > 0.5
            print(f"CHECK {t.date()} lead {lead} {n:18s} largest change {d:8.2f} MW", flush=True)
print("CHECK leaks found:", bad)
