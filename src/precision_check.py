"""How much does the fast number format (bfloat16) change the chosen Chronos-2 setup? Rerun the 2024 and 2025 Eid days at full precision."""

import numpy as np, pandas as pd, torch
from common import *
from features import build
import contest as c
from evaluate import load, mid
from chronos import Chronos2Pipeline

F, D = build(hourly().demand_mw)
T = c.targets(D, "test")
T = T[D.group[T].eq("eid")]
S = load("test", ["effect"])["effect"]
M = pd.DataFrame(F.y.to_numpy(float).reshape(-1, 24), index=D.index)
c._PIPE = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda", dtype=torch.float32)
r = c.chronos(F, D, T, "effect", batch=32)
for l in (1, 7):
    e = [
        (np.nanmean(np.abs(mid(v) - M.loc[d])), np.nanmean(np.abs(mid(S[(str(d.date()), l)]) - M.loc[d])))
        for d, k, v in r
        if k == l
    ]
    print("CHECK lead", l, "error MW, full precision vs saved:", np.mean(e, 0).round(1))
