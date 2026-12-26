"""Run after the final test: is the 2026 generation data sound, and how did those Eids differ?"""

from common import *
from final_test import series
from eid_effect import window

s = series()
raw = (
    pd.read_csv(
        R / "data/raw/bengalgrid/BengalGrid_data.csv",
        usecols=["datetime", "Generation_MW"],
        parse_dates=["datetime"],
    )
    .drop_duplicates("datetime")
    .set_index("datetime")
    .Generation_MW
)
g = pd.DataFrame(s.to_numpy(float).reshape(-1, 24), index=pd.date_range(s.index[0], periods=len(s) // 24))
w = weather().temp_c
rows = []
for _, r in eids()[lambda x: x.date.dt.year >= 2024].iterrows():
    a, b = window(r.date, g)
    e = 100 * (np.nanmean(a / b, 1) - 1)
    d0, d1 = r.date - pd.Timedelta(days=2), r.date + pd.Timedelta(days=8)
    v = raw[(raw.index >= d0) & (raw.index < d1)]
    x = s[(s.index >= d0) & (s.index < d1)]
    rows.append(
        (
            r.eid,
            r.date.date(),
            len(v),
            int(x.isna().sum()),
            int((v.diff() == 0).sum()),
            round(x.min()),
            round(x.max()),
            *[round(e[k + 10], 1) for k in (-2, -1, 0, 1, 2, 3, 5, 7)],
            round(w[(w.index >= d0) & (w.index < d1)].mean(), 1),
            round(w[(w.index >= d0 - pd.Timedelta(days=14)) & (w.index < d0)].mean(), 1),
        )
    )
print(
    pd.DataFrame(
        rows,
        columns="eid date hours blanked repeats min max d-2 d-1 d0 d1 d2 d3 d5 d7 temp temp_2wk_before".split(),
    ).to_string(index=False)
)
