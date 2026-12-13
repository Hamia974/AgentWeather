# Gap recovery report

- Mode: **APPLY**
- Window: 2026-12-11 18:00 -> 2026-12-13 07:00 UTC (38 hours)
- Source for missing hours: Open-Meteo weather + CAMS air quality (modelled)
- Live observations in the window (kept unchanged): 0

## Raw rows to insert into raw_observations: 0
- none

## Feature rows to insert into weather_features: 38
- 2026-12-11 18:00 -> 2026-12-13 07:00 UTC (38 h)

## Placeholder feature rows replaced: 0
- none

## Missing hours Open-Meteo could not supply: 0
- none

## Run history for this recovery (2026-12-13, added by hand)

The section above is the generated report of the **second** apply. The whole recovery took two runs:

| Run (UTC) | Command | raw_observations | weather_features | Result |
|---|---|---|---|---|
| 08:20 | `fill_gaps --start 2026-12-11T18:00 --end 2026-12-13T07:00 --apply` | 38 rows inserted (job SUCCEEDED) | insert failed: `KafkaException ... Failed to get metadata: Local: Timed out` | Stopped; nothing else run |
| 08:45 | same window, dry run | plan: 0 rows | plan: 38 rows | Matched the expected plan |
| 08:47 | same window, `--apply` | 0 rows | 38 rows inserted (job SUCCEEDED) | "0 live row(s) verified unchanged" |
| 08:49 | `fill_gaps --verify` (last 48 h) | 48/48 hours | 48/48 hours | "[OK] No gaps." |

Read-back checks after the retry:
- all 38 recovered hours (2026-12-11 18:00 → 2026-12-13 07:00) exist in both tables;
- no duplicate hours;
- the recovered raw rows have no `aqicn_aqi` or `ow_temp` values, so they remain distinguishable from live observations;
- the only live observation before the refresh (2026-12-06 05:00, AQICN AQI 319, OpenWeather 14.99 °C) is unchanged.
