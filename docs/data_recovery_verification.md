# Data recovery verification (Day 15, 2026-12-11)

Recovery window: **2026-12-04 07:00 → 2026-12-11 17:00 UTC (179 hours)**.

Command: `python -m src.features.fill_gaps --start 2026-12-04T07:00 --apply`. Source: Open-Meteo weather + CAMS air quality (modelled).

## What was inserted

| Feature group | Rows inserted | Hours (UTC) | Hopsworks job |
|---|---|---|---|
| `raw_observations` v2 | 178 | 2026-12-04 07:00 → 12-06 04:00 (46 h), 2026-12-06 06:00 → 12-11 17:00 (132 h) | `raw_observations_2_offline_fg_materialization`: SUCCEEDED |
| `weather_features` v2 | 178 | the same hours | materialization job: SUCCEEDED |

The dry run planned 177 hours up to 16:00 UTC. One more complete hour (17:00) had passed by the time of the apply run, as described in the approved plan.

- 0 placeholder rows were replaced.
- 0 hours could not be recovered.
- No schema or version change.

## Verification (re-read from Hopsworks after the insert)

`python -m src.features.fill_gaps --start 2026-12-04T07:00 --end 2026-12-11T17:00 --verify`:

```
raw_observations: 179/179 hours present, 0 missing
weather_features: 179/179 hours present, 0 missing
Live observations in the window: 1
[OK] No gaps.
```

Read-back checks:

| Check | Result |
|---|---|
| Raw rows in the window | 179 = 178 modelled + 1 live |
| Live AQICN observation, 2026-12-06 05:00 | `aqicn_aqi` 319.0, `ow_temp` 14.99, `aqi` 319.0, `temp` 14.99. **Unchanged.** |
| Live row in `weather_features` | `aqi` 319.0. Unchanged. |
| Stored feature values vs planned values | max absolute difference 2.8e-14 (floating point) |
| Recovered rows flagged as imputed | 0 |
| Live-row snapshot before vs after the insert (built into `--apply`) | identical ("1 live row(s) verified unchanged") |

## Incidents during the apply (no data was damaged)

1. **First apply run: Kafka timeout.** The client failed with `KafkaException: Failed to get metadata: Local: Timed out` inside `_kafka_get_offsets`. In hsfs this runs before `_write_dataframe_kafka`, so nothing was sent. Re-running was safe because the plan is rebuilt from the current Hopsworks state and the overlap check runs again.
2. **Second apply run: bug in the feature write.** All 178 raw rows were inserted (job SUCCEEDED). The feature insert then failed in `write_features` with `KeyError: 'timestamp'`, before any data was sent.
   - Cause: `features.loc[DatetimeIndex]` drops the index name.
   - Fix: `.rename_axis("timestamp")` in `plan_gap_fill`, plus a new offline check that runs the real write path (`reset_index` + `_add_keys`).
3. **Third apply run: completed the recovery.** Because raw rows existed now, it planned 0 raw rows and built the 178 feature rows from the stored raw data. Insert SUCCEEDED.
