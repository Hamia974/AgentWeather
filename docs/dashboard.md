# Dashboard (Days 25–28)

A Streamlit app with three pages. **Overview** (Day 25) shows Lahore's weather and air quality, how far the data can be trusted, and the next 24 hours for all 8 metrics. **Forecast** (Day 26) explores one metric in detail. **Monitoring** (Day 27) shows what the agents, the drift checks, the retraining controller and the hourly runs recorded. It only reads: it never writes to Hopsworks, trains or registers models.

## Run it

```powershell
pip install -r requirements.txt -c constraints.txt     # once: streamlit and altair are new on Day 25
streamlit run dashboard/app.py                          # from the repository root
```

Streamlit prints the address, normally http://localhost:8501. Use `.venv\Scripts\python -m streamlit run dashboard/app.py` when the virtual environment is not active.

The hosted version (Day 28) runs on Streamlit Community Cloud with `dashboard/requirements.txt` and a Hopsworks key in the platform's secrets: see `docs/deployment.md`.

## Where the data comes from

The visitor chooses in the sidebar. A coloured badge and a notice at the top always say what is shown.

| Mode | Features | Models | Network |
|---|---|---|---|
| **Saved data (replay)** | `data/features_cache.csv`, seen from a chosen day and hour | `models/registry_upload/` | No |
| **Live (Hopsworks)** | The last 96 hours of `weather_features` | The Model Registry | Reads only |
| **Demo data** | Invented numbers from `dashboard/demo.py`, dated 15 January 2025 | `models/registry_upload/`, if present | No |

- **Default:** saved data when the file exists, otherwise the demo. `AGENTWEATHER_DASHBOARD_MODE` (`replay`, `live` or `demo`) changes it.
- **Replay is offered only where the saved file exists** (Day 28, `data.available_modes`). A deployment has no `data/`, so it offers live and demo.
- **Why live is not available** is named on the page (Day 28, `data.describe_failure`): no key configured, key not accepted, no answer in time, or not reachable. The error text itself is never shown.
- **Replay** uses only rows up to the chosen hour, so it shows what the system would have shown then. A notice appears when the models were trained on that period (the forecast then looks better than a real one) or were chosen with it (the validation period, July to December 2026).
- **Live falls back** to saved data, and then to the demo, when Hopsworks cannot be used. Each read stops after 120 seconds, because the Hopsworks client can wait for many minutes when the network is down. Results are cached: features 15 minutes, models 6 hours. "Refresh" reads again.
- **Without models** (a fresh clone) every forecast is a labelled fallback.

The page choice is under the title, so it is also visible on a phone, where the sidebar is closed.

## The Overview page

1. **Notices**, most serious first: old data, live data not available, forecast hidden, simplified forecast, replay or demo.
2. **Conditions:** AQI with its category, advice and scale; temperature, humidity, wind speed and direction, precipitation, chance of rain, UV index. The title says "Current" only for live data less than 3 hours old.
3. **Data status:** last observation, freshness, coverage, models in use.
4. **Hourly charts** for 8 metrics: the last 24 observed hours in grey, the forecast in blue, a line where the forecast starts, and orange dots for fallback hours. Each chart names its model. The **Table** tab has the same numbers.
5. **Models and data checks:** the newest forecast, model, status and training date of each metric, and problems found in the data.

## The Forecast page

Choose one metric, how far ahead to look (6, 12 or 24 h) and how many observed hours to show (none, 24 or 72 h).

1. **Status line:** last observation, freshness, hours covered.
2. **What it is:** name, unit, a plain description, and a badge: model forecast, fallback, or a mix. A fallback is explained in words.
3. **Key figures** for the chosen period: next hour, highest and lowest with their hour. Rain shows the total, chance of rain the number of likely hours, wind direction the prevailing direction.
4. **Tabs:**
   - *Timeline:* observed and forecast. AQI and UV have lines where a category starts. Rain is shown together with its chance, and wind speed with wind direction, as two charts (never two scales in one chart).
   - *Compare with the day before:* the forecast against the observation 24 hours earlier. In replay it also shows what was **observed afterwards**, and how far the forecast was off compared with the simple rule "same as the day before".
   - *Hourly values:* the same numbers as a table.
5. **What this means for you** (AQI, UV): forecast hours per category with the advice, and the full scale.
6. **One hour in detail:** a slider shows all 8 metrics at one forecast hour.
7. **The model behind this forecast:** type, version, training data, and the average error measured when the model was made.

Where its numbers come from, and what it does not claim:
- **Model errors** are read from the model file (`InferenceEngine`, field `evaluation`). When a file has none, the card says "Not recorded". They were measured on past Open-Meteo and CAMS data, and the page says so.
- **"Observed afterwards"** exists only in replay. It is kept in `View.outcome`, apart from the observations known at the chosen time, and is never given to a model.
- **AQI has two sources:** the AQICN station and the CAMS model, which can differ by 60 points or more in the same hour. The page says how many hours came from each. The check against later observations leaves out every hour where the source is not the same as 24 hours before, and says how many it left out.
- **One day is not an evaluation.** The comparison describes the chosen day only.
- The health advice is general information, not medical advice.

## The Monitoring page

It shows recorded facts only. A line at the top says where the records come from and how old the newest one is. When it is more than 3 hours old, a sentence says that the page describes the system as it was.

| Where the records come from | Saved data and replay | Live | Demo |
|---|---|---|---|
| `logs/*.jsonl`, `logs/hourly/*/summary.json` (every run, test runs included; not in Git) | Yes | Yes | No |
| Hopsworks tables `agent_decision_log`, `agent_call_log`, `agent_failure_log`, `drift_log`, `retrain_log`, `alerts`, `weather_reports` (real runs only) | No | Yes | No |
| Invented records in `demo.py`, labelled "Invented example records" | No | No | Yes |

A replay shows only what had been recorded at the chosen time. A table that cannot be read gives a sentence at the top; the other sections still render. Published alerts and reports exist only in Hopsworks, so they appear only in live mode.

Five summary cards (last agent run, drift, models, retraining, last hourly run), then six tabs:
1. **Agent runs:** the recent runs with their result (completed, skipped, failed, not recorded) and whether they were test runs, then the steps of one run in execution order. A step that did not run says why: old data, a failed Alert Agent, no report needed, drift turned off.
2. **Alerts and reports:** active published alerts (hazard still ahead, forecast at most 24 hours old), the latest report, what the Alert and Report Agents did, and the LLM calls: successful, failed, and how many texts came from templates.
3. **Drift:** the latest saved check, with data drift and model drift in separate tabs: a score chart with the drift threshold (only checks that were assessed), and a table with result, score, data used, time window and the recorded reason. Then later checks that kept only a summary.
4. **Models:** the model of each metric with its version, training date, the tested error stored in the model file, the simple rule's error and the recent error from the drift check. A bar chart compares each model with the simple rule, and a SHAP chart shows which inputs matter most (`docs/explain/`).
5. **Retraining:** four counts that are never mixed up (requests, runs, trained, registered), and the latest run with each eligibility check and its reason.
6. **Pipeline:** data freshness and the latest hourly run with its stages and errors.

Rules of this page:
- **"Not enough data" is not "no drift".** A check without enough live hours or forecasts is shown as "Not assessed" or "Not enough data", is left out of the score chart, and never counts as a pass. Before Day 27 the Drift Agent wrote "no drift" in that case; the page reads the recorded counts instead, and the agent now writes "drift not assessed: not enough data".
- **Drift checks from before 12 December 2026** used the Day 14 method, which also counted recovered hours. They are marked.
- **A missing value is "Not recorded",** never a guessed status. Older runs did not record whether they were test runs; since Day 27 the graph records it (`dry_run` in `run_finished`).
- **No number is calculated as a score.** Errors come from the model files, drift scores from the drift log.

## Rules for honest numbers

- A missing or filled-in (imputed) value is shown as "–" and as a gap in the chart, never as 0 or as an observation.
- Chance of rain is a forecast and has the label "Forecast": it cannot be observed.
- The forecast is hidden when the newest data is more than 3 hours old or fewer than 18 of the next 24 hours can be forecast (`result.usable`, Day 24).
- All times are Pakistan time, whatever the visitor's time zone is.

## Code

| File | Job |
|---|---|
| `app.py` | Entry point: settings, sidebar, caching, choice of page |
| `overview.py` | The Overview page: the order of the sections |
| `forecast_page.py` | The Forecast page: its controls and the order of its sections |
| `explore.py` | The calculations of the Forecast page: figures, comparisons, AQI sources, categories, model facts (no Streamlit) |
| `monitor_page.py` | The Monitoring page: its tabs and the order of its sections |
| `records.py` | Reads the records: local logs, Hopsworks tables (live, read only), demo; `for_view()` (no Streamlit) |
| `monitor.py` | The calculations of the Monitoring page: runs, steps, drift, LLM, retraining, models, SHAP, in plain words (no Streamlit) |
| `components.py` | Cards, notices, titles; returns HTML, loads nothing |
| `charts.py` | The hourly chart of a metric, the comparison chart, and horizontal bars (Day 27) |
| `data.py` | Sources, fallbacks, observed history, forecast table, notices; `build_view()` returns a `View` |
| `formatting.py` | Values, units, times and reasons as text |
| `theme.py`, `.streamlit/config.toml` | Colours (light and dark) and spacing |
| `demo.py` | The invented demo table and demo monitoring records |
| `test_doubles.py` | Small stand-in models and tables, used only by the tests |
| `hosting.py` | Day 28: copies the platform's secrets (`st.secrets`) into the environment; only `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `AGENTWEATHER_DASHBOARD_MODE` (no Streamlit) |
| `requirements.txt` | Day 28: the packages of a deployment, nothing for training or agents |

Forecasts come from `InferenceEngine.predict` (`src/forecast/inference.py`). The dashboard has no forecasting or model-loading code; its test checks that.

**To add a page:** write a module with `render(view, colors)` and add one line to `PAGES` in `app.py`. The page choice then shows it. The Monitoring page also gets its records: `PAGES` passes `view_records(view)`.

## Tests

All four are offline and part of `python -m src.ci.run_tests`.

`python -m dashboard.dashboard_test` checks formatting, missing and invalid values, old data, fallbacks, every source and a hanging connection, the chart definitions, and runs the real page in all three modes with Streamlit's test tool.

`python -m dashboard.forecast_page_test` checks the calculations of the Forecast page (right hour, wind direction around north, AQI sources, replay outcome), missing values, fallbacks and old data, that model facts come only from the model file, the comparison chart, and the real page for all 8 metrics.

`python -m dashboard.monitor_page_test` checks reading the logs (damaged lines, missing files, nothing from after the chosen time), every source and its failures, that not enough data is never shown as no drift, runs and steps, the LLM counts, active alerts, the four retraining counts, model facts and SHAP shares, and the real page in all three modes, without real logs and without logging in.

`python -m dashboard.hosting_test` (Day 28) checks the secrets bridge (only the three names, a local value wins, a missing store is empty), the failure messages (a refused key, a timeout and anything else differ and never show the error text), a failed model load, a slow read, replay hidden without saved data, the Monitoring page without a logs folder, and the real page in live mode without a key.
