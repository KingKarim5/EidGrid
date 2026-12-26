"""EidGrid planner. Run from the project folder: streamlit run app/dashboard.py"""

import pathlib, numpy as np, pandas as pd, altair as alt, streamlit as st

D = pathlib.Path(__file__).resolve().parent.parent / "outputs"
X = D / "dashboard"
BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#8a8a8a"
st.set_page_config(page_title="EidGrid planner", layout="wide")


@st.cache_data
def load(stamp):  # reloads when the data files change
    f = pd.read_csv(X / "forecasts.csv", parse_dates=["datetime"])
    return (
        f,
        pd.read_csv(X / "margins.csv"),
        pd.read_csv(X / "moon.csv", parse_dates=["datetime"]),
        pd.read_csv(D / "eid_effect_weather_adjusted.csv"),
        pd.read_csv(X / "scores.csv"),
    )


F, MG, MOON, EFF, SC = load((X / "scores.csv").stat().st_mtime + (X / "forecasts.csv").stat().st_mtime)
st.title("EidGrid planner")
st.caption(
    "How much supply should Bangladesh's grid line up around Eid? Forecasts are the average of LightGBM and Chronos-2 with Eid replay, the pair chosen on 2016 to 2023."
)
plan, effect, models = st.tabs(["Plan an Eid", "What Eid does to demand", "How good are the forecasts?"])
with plan:
    a, b, c = st.columns([1.2, 1, 1.4])
    eid = a.selectbox("Eid", list(F.eid.unique())[::-1])
    lead = b.radio(
        "Forecast made",
        [1, 7],
        format_func=lambda v: "The day before" if v == 1 else "7 days ahead",
        horizontal=True,
    )
    r = c.slider("Cost of a missing MW, in idle MW", 1, 15, 5)
    q = r / (1 + r)
    d = F[(F.eid == eid) & (F.lead == lead)].copy()
    unit = d.series.iloc[0]
    unsure = (
        lead == 7
        and eid in set(MOON.eid)
        and st.toggle("The moon hasn't been sighted yet: plan for both possible dates", value=False)
    )
    if unsure:
        m = MOON[MOON.eid == eid][["datetime", "true", "wrong"]]
        d = d.merge(m, on="datetime", how="left")
        d["low"], d["forecast"] = (
            d[["true", "wrong"]].mean(axis=1).fillna(d.forecast),
            d[["true", "wrong"]].max(axis=1).fillna(d.forecast),
        )
    mg = float(np.interp(q, MG[MG.lead == lead].level, MG[MG.lead == lead].margin))
    d["plan"] = d.forecast * (1 + mg)
    ok = d.actual.notna()
    short = (d.actual - d.plan).clip(lower=0)[ok]
    idle = (d.plan - d.actual).clip(lower=0)[ok]
    k = st.columns(4)
    k[0].metric("Highest supply to line up", f"{d.plan.max():,.0f} MW")
    k[1].metric("Safety margin", f"{100 * mg:+.1f}%")
    k[2].metric("Hours short", f"{100 * (short > 0).mean():.0f}%")
    k[3].metric("Average idle supply", f"{idle.mean():,.0f} MW")
    long = (
        d.melt("datetime", ["actual", "forecast", "plan", "last_week"], "line", "MW")
        .replace(
            {
                "line": {
                    "actual": f"Actual {unit}",
                    "forecast": "Forecast",
                    "plan": "Recommended supply",
                    "last_week": "Same hour last week",
                }
            }
        )
        .dropna()
    )
    dom = [f"Actual {unit}", "Forecast", "Recommended supply", "Same hour last week"]
    sel = alt.selection_point(fields=["line"], bind="legend")
    st.altair_chart(
        alt.Chart(long)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("datetime:T", title=None, axis=alt.Axis(format="%d %b", grid=False)),
            y=alt.Y("MW:Q", scale=alt.Scale(zero=False), axis=alt.Axis(format=",.0f")),
            color=alt.Color(
                "line:N",
                scale=alt.Scale(domain=dom, range=[INK, BLUE, ORANGE, "#c2c2c2"]),
                legend=alt.Legend(orient="top", title=None, labelLimit=240),
            ),
            opacity=alt.condition(sel, alt.value(1), alt.value(0.12)),
            tooltip=[
                alt.Tooltip("datetime:T", format="%a %d %b, %H:%M", title="Hour"),
                "line:N",
                alt.Tooltip("MW:Q", format=",.0f"),
            ],
        )
        .add_params(sel)
        .properties(height=400),
        width="stretch",
    )
    st.caption(
        "From 2 days before to 7 days after Eid. The margin is learned from this model's own errors at Eids from 2016 to 2023, so it is a guide, not a guarantee. Weather is what actually happened, so real forecasts would be worse."
        + (
            " Only generation is published for 2026, so that is what is forecast."
            if unit == "generation"
            else ""
        )
    )
    with st.expander("Hourly table"):
        st.dataframe(
            d[["datetime", "actual", "forecast", "plan", "last_week"]].round(0),
            hide_index=True,
            width="stretch",
        )
with effect:
    w = st.radio(
        "Eid",
        ["fitr", "adha"],
        format_func={"fitr": "Eid al-Fitr", "adha": "Eid al-Adha"}.get,
        horizontal=True,
        label_visibility="collapsed",
    )
    e = EFF[EFF.eid == w]
    z = e[e.day == 0].iloc[0]
    st.subheader(f"Demand is {abs(z.adjusted):.0f}% lower on the day itself")
    x = alt.X("day:Q", title="Days from Eid", axis=alt.Axis(grid=False, tickCount=11))
    st.altair_chart(
        (
            alt.Chart(e)
            .mark_area(opacity=0.14, color=BLUE)
            .encode(x=x, y=alt.Y("lo:Q", title="Change in demand, %"), y2="hi:Q")
            + alt.Chart(e)
            .mark_line(strokeWidth=2.5, color=BLUE, point=alt.OverlayMarkDef(size=60, color=BLUE))
            .encode(
                x=x,
                y="adjusted:Q",
                tooltip=[
                    "day",
                    alt.Tooltip("adjusted:Q", format=".1f", title="Change %"),
                    alt.Tooltip("lo:Q", format=".1f", title="Low"),
                    alt.Tooltip("hi:Q", format=".1f", title="High"),
                ],
            )
            + alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=GREY).encode(y="y:Q")
        ).properties(height=380),
        width="stretch",
    )
    st.caption(
        "Against the same weekday and hour in the 3 weeks either side, with temperature and humidity differences taken out. Band: 95% range from resampling whole Eids. 11 Eids, 2015 to 2025."
    )
with models:
    c1, c2 = st.columns(2)
    l = c1.radio(
        "Forecast made",
        [1, 7],
        format_func=lambda v: "The day before" if v == 1 else "7 days ahead",
        horizontal=True,
        index=1,
        key="lead_models",
    )
    s = SC[SC.lead == l]
    yr = c2.radio(
        "Scored on",
        ["eid", "eid26"],
        format_func={"eid": "4 Eids of 2024 and 2025", "eid26": "2 Eids of 2026 (final test)"}.get,
        horizontal=True,
    )
    best = s.loc[s[yr + "_mae"].idxmin()]
    alone = s[s.setup.str.startswith("3.")].iloc[0]
    st.subheader(
        f"Lowest error: {best.setup.split('. ', 1)[1]}, {best[yr + '_mae']:,.0f} MW against {alone[yr + '_mae']:,.0f} for Chronos-2 alone"
    )
    ch = alt.Chart(s).encode(
        y=alt.Y("setup:N", sort=list(s.setup), title=None, axis=alt.Axis(labelLimit=340)),
        x=alt.X(
            f"{yr}_mae:Q",
            title="Average error around Eid, MW (lower is better)",
            axis=alt.Axis(format=",.0f"),
        ),
        tooltip=[
            "setup",
            alt.Tooltip(f"{yr}_mae:Q", format=",.0f", title="Eid MW"),
            alt.Tooltip(f"{yr}_pct:Q", format=".1f", title="Eid %"),
            alt.Tooltip("ordinary_pct:Q", format=".1f", title="Ordinary days %"),
        ],
    )
    st.altair_chart(
        (
            ch.mark_bar(color=BLUE, height=18, cornerRadiusEnd=4)
            + ch.mark_text(align="left", dx=5, color=INK).encode(text=alt.Text(f"{yr}_mae:Q", format=",.0f"))
        ).properties(height=34 * len(s) + 40),
        width="stretch",
    )
    st.caption(
        "From 2 days before to 7 days after Eid. Choices were made on 2016 to 2023 only. 2026 is scored on generation, the only series published for it. Few Eids, so treat small gaps as ties."
    )
    st.dataframe(
        s.drop(columns="lead").rename(
            columns={
                "setup": "Setup",
                "eid_mae": "Eid 2024-25, MW",
                "eid_pct": "Eid 2024-25, %",
                "eid26_mae": "Eid 2026, MW",
                "eid26_pct": "Eid 2026, %",
                "ramadan_mae": "Ramadan, MW",
                "ramadan_pct": "Ramadan, %",
                "ordinary_mae": "Ordinary, MW",
                "ordinary_pct": "Ordinary, %",
            }
        ),
        hide_index=True,
        width="stretch",
    )
