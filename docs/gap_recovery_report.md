# Gap recovery report

- Mode: **APPLY**
- Window: 2026-12-04 07:00 -> 2026-12-11 17:00 UTC (179 hours)
- Source for missing hours: Open-Meteo weather + CAMS air quality (modelled)
- Live observations in the window (kept unchanged): 1

## Raw rows to insert into raw_observations: 0
- none

## Feature rows to insert into weather_features: 178
- 2026-12-04 07:00 -> 2026-12-06 04:00 UTC (46 h)
- 2026-12-06 06:00 -> 2026-12-11 17:00 UTC (132 h)

## Placeholder feature rows replaced: 0
- none

## Missing hours Open-Meteo could not supply: 0
- none

## Live rows in the window (must not change)

```
                timestamp  aqicn_aqi  ow_temp   aqi  temp
2026-12-06 05:00:00+00:00      319.0    14.99 319.0 14.99
```
