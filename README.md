# EidGrid: can AI forecasters see Eid coming?

**Built with:** Python, SQL (DuckDB), pandas, LightGBM, Chronos-2, PyTorch, Streamlit

**[Open the live dashboard](https://eidgrid-l36pbkplgkqqysryraavpk.streamlit.app/)**

Measuring how Eid changes Bangladesh's electricity demand, then testing whether pretrained forecasting models can predict it.

**Short answer:** not on its own, a week ahead. Chronos-2 missed demand around the 2024 and 2025 Eids by 17%. Taking past Eid effects out of its history and replaying the average effect afterwards cut that to 5.6%, and from 29.9% to 9.4% at the two 2026 Eids, which were opened once at the end.

![Week-ahead forecasts against actual demand](outputs/contest_examples.png)

The two-page report is [report/EidGrid_report.pdf](report/EidGrid_report.pdf).

## Forecasting results

Average error around Eid (2 days before to 7 days after), MW and percent. All setups and groups are in `outputs/scores_*.csv`.

| | 2024-25, day before | 2024-25, 7 days ahead | 2026, day before | 2026, 7 days ahead |
|---|---|---|---|---|
| Same hour last week | 2,103 (17.8) | 2,103 (17.8) | 3,703 (35.5) | 3,703 (35.5) |
| LightGBM, trained | 576 (4.9) | 843 (7.1) | 783 (7.5) | 1,321 (12.7) |
| Chronos-2 alone | 641 (5.4) | 2,010 (17.0) | 956 (9.2) | 3,119 (29.9) |
| Chronos-2, holiday flag and weather | 622 (5.3) | 1,537 (13.0) | 759 (7.3) | 1,858 (17.8) |
| **Chronos-2, Eid effect taken out then replayed (6d)** | **413 (3.5)** | **668 (5.6)** | **515 (4.9)** | **985 (9.4)** |
| Average of 6d and LightGBM (7b) | 434 (3.7) | 637 (5.4) | 607 (5.8) | 1,117 (10.7) |

- Choices were made on 2016 to 2023 and written down first: `outputs/frozen_choice.txt`. The planned pick was 7b; 6d did better in three of the four columns.
- Replay as an extra model input, or last year's Eid placed in the history, helped little.
- 6d does not help in Ramadan, where LightGBM is better a week ahead (4.2% against 6.7%).
- 2026 is scored on generation, because demand is not published for it. Its Eid drops were unusually deep: `outputs/eid_2026_check.txt`.
- Weather is observed, not forecast, so real week-ahead errors would be larger.
- There is no F1 score because this predicts an amount, not a class.

**Moon date:** over ten Eid al-Fitrs, planning for both possible dates (646 MW) was no worse than knowing the true one (698 MW).
**Cost:** if a missing MW costs 5 times an idle one, a margin learned from past Eids cut 2024-25 error costs by 41% the day before and 35% a week ahead. A flat 10% margin does as well a week ahead.

## The Eid effect

Across 22 Eids (2015 to 2025), national demand on Eid day is **20.8% lower** than on matching days (95% interval 17.4% to 24.5%), about 2,110 MW on average.

| | Eid al-Fitr (11) | Eid al-Adha (11) |
|---|---|---|
| Eid day | -22.8% (17.7 to 28.4) | -18.8% (14.9 to 23.5) |
| Clear drop starts | 1 day before | 2 days before |
| Interval reaches zero again | day 8 | day 7 |
| Deepest hour | -32% at 18:00 | -32% at 12:00 |

- "Matching days" are the same weekday and hour in the 3 weeks either side of the 21-day window.
- Intervals come from resampling whole Eids, not hours.
- The same calculation on 11 random ordinary dates averages between -4.9% and +4.2% (95% range).
- Leaving out 2020 and 2021 gives -22.9% (Fitr) and -19.9% (Adha).
- With temperature and humidity differences removed, the Eid-day drop is 21.1% (18.6% to 23.6%).
- Demand looks 5% to 9% high about six days before Eid. About half of that was warm weather.

## What was wrong in the data

1. **The UCI copy's clock is one hour early.** Its solar output centres on about 11:05; the other two files centre on about 12:05, which is solar noon. Moved forward one hour, UCI demand matches the main file on more than 99% of shared hours every year. See `outputs/clock_check.txt`.
2. **The main file has almost no midnight readings.** 3,632 midnights were filled from UCI after the clock fix. 99.4% of the filled hours match BengalGrid's generation. UCI stops on 17 June 2025, so later midnights stay blank.
3. **Typing errors.** 85 demand spikes: 63 repaired from the same row's generation plus load shedding, 22 blanked. All 155 corrections are in `outputs/corrections_log.csv`. Nothing is interpolated.
4. **Recorded demand already includes load shedding.** Do not add it again.

## Folders

| Path | What it holds |
|---|---|
| `report/` | The two-page report |
| `app/dashboard.py` | The planning dashboard |
| `outputs/` | Clean hourly data, correction log, scores, forecasts, charts |
| `sql/clean.sql`, `src/` | Cleaning rules and scripts |
| `data/` | Eid and Ramadan dates with sources, raw files, database |

`data/raw/`, the database, `logs/`, `docs/` and `archive/` stay out of git. Do not edit anything in `data/raw/`.

## Open the dashboard

Use the [live version](https://eidgrid-l36pbkplgkqqysryraavpk.streamlit.app/), or run it on your own computer:

```powershell
pip install -r app/requirements.txt
streamlit run app/dashboard.py
```

## Run it again

Keep the environment outside OneDrive; it is several GB. Chronos-2 needs an NVIDIA GPU (6 GB is enough).

| Step | Commands (from the project folder) |
|---|---|
| Raw data | Download the three datasets below into `data/raw/main`, `data/raw/bengalgrid`, `data/raw/uci`; then `src/unpack_uci.py`, `src/get_weather.py` |
| Clean and explore | `src/clean.py`, `src/eid_effect.py`, `src/charts.py`, `src/eda.py` |
| Baselines | `src/contest.py naive naive dev,test`, same for `naive naive_eid`, `lightgbm lightgbm`, `lightgbm lightgbm_noreplay` |
| Chronos-2 | `src/run_chronos.py dev alone,flag,flag_weather,clock,replay,replay_all,splice,effect,effect_gap`, then `test` |
| Scores | `src/evaluate.py dev`, `test`, `final` |
| Extra steps | `src/moon.py`, `src/cost.py`, `src/daily.py`, `src/final_test.py` |
| Charts, dashboard data | `src/contest_charts.py effect`, `src/export_dashboard.py blend_effect` |

Checks: `src/leak_check.py cpu|gpu` (no forecast may change when later demand is corrupted), `src/precision_check.py`, `src/check_clock.py`, `src/compare_sources.py`, `src/diagnose.py`, `src/look_2026.py`.

## Dates

All Eid dates are confirmed by news reports (`data/eid_dates_bd.csv`). In `data/ramadan_start_bd.csv`, the 2016 start is not confirmed by a dated report and 2015 rests on a contradictory page.

## Data credits

The three grid datasets come from the Power Grid Company of Bangladesh's public portal and are licensed CC BY 4.0.
- Shekh and Rafi (2026), Mendeley Data, doi:10.17632/vpk8spw2mm.1
- BengalGrid, Mendeley Data, doi:10.17632/xx9dhmy9rj.2
- PGCB Hourly Generation Dataset (Bangladesh), UCI, doi:10.24432/C59P6V
- Weather: Open-Meteo historical archive, CC BY 4.0

## Licence

The code is under the [MIT licence](LICENSE). The data keeps the CC BY 4.0 terms above.
