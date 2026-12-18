# Drift monitoring reliability (Day 17)

This document explains how the Drift Agent (`src/agents/drift_agent.py`) decides whether the data or the models have drifted, and when it may request an extra training run. It records the problems found in the Day 14 version and how Day 17 fixed them.

## 1. What the Drift Agent measures

| Check | Question | Score | ok / warning / drift |
|---|---|---|---|
| Data drift (8 features) | Do live features look different from the training data of the same season? | PSI | < 0.10 / 0.10–0.25 / ≥ 0.25 |
| Model drift (8 metrics) | Is the recent forecast error worse than the champion's validation error? | recent RMSE ÷ validation RMSE | < 1.25 / 1.25–1.5 / ≥ 1.5 |

Each check produces one row in the `drift_log` table. A check without enough reliable evidence is reported as `insufficient_data` and never triggers anything.

## 2. Problems in the Day 14 version

1. **Row counts instead of time.** "Last 7 days" was `features.tail(168)`, which is the last 168 *rows*. When the hourly pipeline had not run for days, those rows reached back into older data. The 2026-12-06 check compared 167 backfill rows and 1 live row with the training data.
2. **Backfill counted as live data.** Historical backfill and hours recovered from Open-Meteo/CAMS come from the same modelled sources as the training data. Counting them as "live" hides real drift, and their imputed gaps add noise.
3. **Non-genuine forecasts in model drift.** Bootstrap forecasts were computed afterwards for past origins (`--bootstrap`), so they do not test what the model predicted live. Only naive fallbacks were excluded.
4. **Actuals could be imputed or modelled.** A forecast was scored against whatever value the feature table held for the target hour, even an interpolated or recovered one.
5. **`drift_log` was never saved.** The insert failed, and the code only printed a warning, so the error text was lost. Because the 24-hour retrain cooldown reads `drift_log`, the cooldown never worked: every run could request retraining again.
6. **Weak retrain safeguards.** AQI data drift is expected by design: live AQI comes from the AQICN station, while training AQI is modelled CAMS data. Yet AQI drift counted towards the "3 features drifted" rule. Retraining could also be requested when the cooldown history could not be read.

## 3. Day 17 rules

### 3.1 Clock-time windows
`time_window(df, now, hours)` keeps rows with timestamp in **(now − hours, now]**, where `now` is the current time and not the newest row. Data drift and model drift both use a 168-hour window.

### 3.2 Genuine live hours only
- `live_source_hours(raw)` defines an hour as **live** when `raw_observations` has `aqicn_aqi` or `ow_temp` for it. Backfill (`history.py`) and gap recovery (`fill_gaps.py`) never fill these columns, so the test is reliable. It uses the raw table because imputation fills these columns in `weather_features`.
- `read_live_hours(now)` reads only those two columns for the window, filtered on the Hopsworks side.
- `observed_values` also drops the hours in which that feature's metric was imputed (`<metric>_imputed` flag). The wind-direction features use `wind_dir_imputed`.
- A feature needs **at least 72 live, observed hours** (`MIN_LIVE_HOURS`) in the window. Otherwise it is `insufficient_data`.
- If the live hours cannot be read (offline mode or a Hopsworks error), nothing counts as live, and every check reports `insufficient_data`.

### 3.3 Eligible forecasts only
`eligible_forecasts(ledger, now)` keeps a ledger row only when all of these hold:
- the target time is in (now − 168 h, now];
- `model_type` is not `naive_fallback`;
- `run_id` does not start with `bootstrap`;
- `created_at − origin_time` ≤ 3 h, which excludes any retro-computed forecast.

It returns counts per exclusion reason, and the agent prints them.

`resolved_forecasts(...)` then attaches the actual value only when the target hour is a live hour and that metric was not imputed there. `rain_prob` uses `precip_imputed`.

A metric needs **at least 24 resolved forecasts from at least 12 different origin hours**. A single run cannot decide model drift.

### 3.4 Retraining safeguards (`decide_actions`)
Retraining is requested only when **all** of these hold:
1. At least one model metric drifts, or at least 3 data features that may trigger retraining drift together.
2. **AQI data drift is alert-only** (`ALERT_ONLY_DATA_FEATURES`). It alerts the team but never counts towards retraining.
3. The history of earlier requests was read successfully (`history_known`). If it could not be read, the cooldown cannot be checked, so the agent does not request retraining (fail safe).
4. No request was made in the last 24 hours. Earlier requests are read from `drift_log`, and from the drift agent's `agent_decision_log` rows (`retrain: true`) when `drift_log` has none. The decision log is already stored reliably in Hopsworks.

A request is only a flag (`retrain=true` in `GITHUB_OUTPUT`). The Drift Agent never trains, registers or replaces a model. Automated retraining stays disabled until Day 21 is approved.

**Day 27:** when no check had enough data, the reason is now "drift not assessed: not enough data" instead of "no drift", and with a mix it says how many checks were assessed. `decide_actions` also returns `assessed` and `not_assessed`, and `drift_check_finished` records them. The retraining rule is unchanged.

### 3.5 Drift log persistence
- `to_log_frame` builds the frame with explicit types: string, UTC timestamp, double, bigint.
- The column formerly called `feature` is now `feature_name`. Every agent table that does exist in Hopsworks uses plain column names, and `feature` was the one unusual name in the frame that never arrived. The table did not exist, so this is not a schema change of an existing feature group.
- A new `n_samples` column records how many hours or forecasts each check used.
- `save_drift_log(frame, logger)`:
  1. appends a local backup to `logs/drift_log.jsonl`;
  2. uploads with `write_fg(..., wait=True)`, so a failed Hopsworks job raises here instead of failing in the background;
  3. on failure, prints `[ERROR] ...` with the exception type and message, and records a `drift_log_upload_failed` decision with the error text. That decision is uploaded with the decision log, which works.
- `storage.read_fg_if_exists` returns `None` for a table that does not exist yet. A connection error still raises.

## 4. Diagnosis of the `drift_log` failure (evidence)

Read-only checks on 2026-12-12:
- Agent tables in Hopsworks: `alerts`, `weather_reports`, `agent_call_log` and `agent_decision_log` exist. `drift_log` does not. `agent_failure_log` also does not exist, but only because no LLM call has failed yet.
- `agent_decision_log` contains the drift agent's decision from run `202612061212`, the only non-dry drift run. That run's `drift_log` insert happened just before the decision-log upload and used the same `write_fg` helper. So the connection and credentials worked, and the failure was specific to the `drift_log` insert.
- hsfs 5.2.3 infers the drift frame's schema locally without error (string, timestamp, double). So the failure happened on the Hopsworks side, either when creating the feature group or in its insert, and the old code discarded the error text.

**Conclusion:** the exact server error was not recorded and cannot be recovered. The fix removes the one unusual column name, makes every future failure visible and recorded (`wait=True`, error in the decision log, local backup), and removes the cooldown's dependence on `drift_log`. **Verified 2026-12-13:** an approved live run created `drift_log`. The insert job SUCCEEDED, and all 16 rows (run `202612121855`) and both decision-log rows (`drift_check_finished`, `drift_log_saved`) were read back from Hopsworks. No retraining was requested.

## 5. How to verify

```
python -m src.agents.drift_test                      # offline, 12 check groups
python -m src.agents.drift_agent --offline --dry-run # fail-safe path: everything insufficient_data
python -m src.agents.drift_agent --dry-run           # reads Hopsworks, writes nothing
python -m src.agents.drift_agent                     # needs approval: creates drift_log, uploads the decision log
```
