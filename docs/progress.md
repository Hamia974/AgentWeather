# AgentWeather: Progress Log

Data Science Shine Internship Program. Lahore, Pakistan.

This file is the record of what has actually been built. It has five parts:

1. **Status summary**: one line per day.
2. **Master roadmap (Days 1–30)**: objectives and deliverables for every day.
3. **Daily log**: what was done each day, including the issues and fixes that feed the project report.
4. **Verification snapshots**: dated audits of the real project state.
5. **Entry template**: the required fields for every new daily entry (Day 15 onwards).

Rules for this file: never mark a task completed unless it was implemented, tested and verified. Never invent details for days that were not documented. Correct earlier entries with a dated "Correction" note instead of rewriting them.

---

## 1. Status summary

Last updated: 2026-12-26 (formal report and three dashboard additions, committed as `70eb69d`, deployed and verified by the owner in the hosted app on 2026-12-26; see the two "After Day 30" entries). Current position: **All 30 days are done. The dashboard is deployed (Day 28, verified by the owner on 2026-12-20), system testing (Day 29) and the final documentation (Day 30) are done. Hopsworks writes are still blocked by an external Hudi issue, so no new data has been collected since 13 December 2026.**

Commit dates come from `git log`. Days 2–14 are development days, not calendar days.

| Day | Title | Status | Commit dates |
|---|---|---|---|
| 1 | Project initialization and environment setup | Not separately documented | 2026-11-29 ("Initial commit", "Initial project structure") |
| 2–4 | Data collection and feature engineering | Completed | 2026-11-29 to 2026-12-03 |
| 5 | Historical data backfill | Completed | 2026-12-03 |
| 6 | Exploratory data analysis | Completed | 2026-12-03 |
| 7–9 | Machine learning development | Completed | 2026-12-04 |
| 10 | Model Registry | Completed | 2026-12-04 |
| 11 | Forecasting system | Completed, with known correctness issues (fixed on Day 16) | 2026-12-06 |
| 12 | Explainable AI | Completed | 2026-12-06 |
| 13 | Alert Agent | Completed | 2026-12-06 |
| 14 | Weather Report and Drift Agents | Completed, with known reliability issues (fixed on Day 17) | 2026-12-06 |
| 15 | Data recovery and pipeline reliability | Completed | 2026-12-11 |
| 16 | Forecast and agent correctness | Completed | 2026-12-11 |
| 17 | Drift monitoring reliability | Completed | 2026-12-13 |
| 18 | LangGraph implementation | Completed | 2026-12-13 |
| 19 | Complete agent integration | Completed | 2026-12-13 |
| 20 | Training pipeline hardening | Completed | 2026-12-13 |
| 21 | Automated retraining | Completed (disabled until approved) | 2026-12-13 (e390dd2) |
| 22 | Hourly GitHub Actions workflow | Completed (`collect` blocked by Hopsworks) | 2026-12-13 (8d52688) |
| 23 | CI/CD and automated quality checks | Completed (first GitHub CI run to be confirmed) | 2026-12-17 (4aa8745) |
| 24 | Reusable inference layer | Completed (Hopsworks source verified on Day 26) | 2026-12-17 (b48e987) |
| 25 | Streamlit dashboard foundation | Completed (live read verified on Day 26) | 2026-12-17 (3dd7810) |
| 26 | Weather and air-quality forecast dashboard | Completed | 2026-12-17 (398994d) |
| 27 | AI agent and model monitoring dashboard | Completed | 2026-12-18 (92fb94b) |
| 28 | Dashboard deployment | Completed (deployed; verified by the owner on 2026-12-20) | 2026-12-18 (a04ba52), verified 2026-12-20 |
| 29 | Complete system testing | Completed, with documented limitations (ingestion into Hopsworks untestable while writes are blocked) | 2026-12-20 |
| 30 | Final documentation and demonstration | Completed (repository deliverables) | 2026-12-20 |

---

## 2. Master roadmap (Days 1–30)

### Project objective

An agentic weather and air-quality forecasting system for Lahore. It forecasts the next 24 hours, writes alerts and weather reports, monitors data and model drift, and shows everything on a dashboard. Data is collected, engineered and stored in Hopsworks. Models are trained, evaluated and registered in Hopsworks. Agents are orchestrated with LangGraph. Workflows are automated.

### Forecast outputs (as implemented)

The roadmap lists AQI, temperature, precipitation, rain probability, humidity, UV index, wind speed and wind direction. Wind speed and wind direction are separate outputs. The code produces **8 outputs**, one registered champion each: `aqi`, `temp`, `precip`, `rain_prob`, `humidity`, `uv_index`, `wind_speed`, `wind_dir`. `rain_prob` is stored as a probability from 0 to 1. Show it as a percentage in the dashboard and reports. Keep all existing metric definitions and model outputs.

### Phase 1: Data reliability and forecasting

#### Day 1: Project initialization and environment setup
Status: **Not separately documented.** Git shows an initial commit and an initial project structure on 2026-11-29. No progress entry was written, so no further details are recorded here.

#### Days 2–4: Data collection and feature engineering
Status: **Completed.**
Deliverables: API integrations (OpenWeather, AQICN, Open-Meteo), data fusion, imputation, feature engineering, hourly Hopsworks pipeline.

#### Day 5: Historical data backfill
Status: **Completed.**
Deliverables: Open-Meteo historical weather, CAMS historical air quality, historical feature engineering, data quality report, time-aligned forecasting targets.

#### Day 6: Exploratory data analysis
Status: **Completed.**
Deliverables: EDA scripts, charts, statistical analysis, correlation and autocorrelation analysis.

#### Days 7–9: Machine learning development
Status: **Completed.**
Deliverables: naive baseline, Ridge, Random Forest, SARIMAX, LSTM, model evaluation and comparison.

#### Day 10: Model Registry
Status: **Completed.**
Deliverables: champion selection, eight registered models, registry integration, model versioning and comparison reports.

#### Day 11: Forecasting system
Status: **Completed, with known correctness issues to fix** (Day 16).
Deliverables: forecast generation, model loading, naive fallback, Forecast Ledger.

#### Day 12: Explainable AI
Status: **Completed.**
Deliverables: SHAP, LIME, explanation reports and charts.

#### Day 13: Alert Agent
Status: **Completed.**
Deliverables: weather hazard detection, LLM-generated alert wording, deterministic fallbacks, agent logging.

#### Day 14: Weather Report and Drift Agents
Status: **Completed, with known reliability issues to fix** (Day 17).
Deliverables: Weather Report Agent, Drift Agent, PSI data drift, forecast-based model drift, retraining decision logic.

#### Day 15: Data recovery and pipeline reliability
Status: **Completed** (2026-12-11).
Objectives:
1. Implement filtered Hopsworks history reads.
2. Create a safe `fill_gaps.py` module.
3. Recover missing hourly records.
4. Protect existing live observations.
5. Persist all missing hourly feature records.
6. Improve hourly pipeline efficiency.
7. Update CLAUDE.md and progress.md.

Deliverables: `src/features/fill_gaps.py`; updated `src/features/feature_store.py` and `src/features/run_pipeline.py`; updated `src/features/targets.py` if required; offline tests for gap recovery; dry-run report; data recovery verification report.

Safety: dry run is the default. Never overwrite existing observations. Never replace live AQICN AQI with CAMS historical AQI. Do not change feature group versions without justification. Live Hopsworks inserts need explicit approval. Preserve existing data and model artifacts.

Done when: the gap-recovery logic, hourly persistence and verification tests all work correctly.

#### Day 16: Forecast and agent correctness
Status: **Completed** (2026-12-11).
Objectives:
1. Implement a shared `future_curve` helper.
2. Ensure forecasts contain only future target timestamps.
3. Check data freshness.
4. Skip alerts and reports when data is stale.
5. Require sufficient forecast coverage.
6. Correct the Weather Report Agent's current-weather information.
7. Update tests.

Deliverables: updated `src/forecast/forecast.py`, `src/agents/alert_agent.py` and `src/agents/report_agent.py`; new or updated tests; forecast correctness documentation.

#### Day 17: Drift monitoring reliability
Status: **Completed** (2026-12-13), including a verified live `drift_log` upload.
Objectives:
1. Calculate drift using actual hourly time windows.
2. Count live observations separately from historical backfill.
3. Exclude bootstrap forecasts.
4. Exclude naive-fallback forecasts from model drift.
5. Compare forecasts against appropriate actual observations.
6. Investigate and fix the missing `drift_log` upload.
7. Implement retraining eligibility safeguards.
8. Test drift decisions.

Deliverables: updated `src/agents/drift_agent.py`, fixed `drift_log` persistence, drift test cases, drift monitoring report, retraining eligibility rules.

Do not enable automatic retraining until enough real live observations and resolved forecasts exist.

### Phase 2: LangGraph agent orchestration

#### Day 18: LangGraph implementation
Status: **Completed** (2026-12-13).
Objectives:
1. Install and configure LangGraph.
2. Design a shared `AgentState`.
3. Create graph nodes for forecast processing, the Alert Agent, the Weather Report Agent and the Drift Agent.
4. Define the graph edges.
5. Implement conditional routing.
6. Handle failures and fallback decisions.
7. Preserve existing standalone agent functionality.

Deliverables: LangGraph dependencies, `src/agents/graph.py`, `src/agents/state.py`, graph tests, architecture documentation. Do not rewrite existing agent logic unnecessarily.

#### Day 19: Complete agent integration
Status: **Completed** (2026-12-13), including the fresh-data verification after the approved data refresh.
Objectives:
1. Integrate all agents into the graph.
2. Define the execution order.
3. Connect agent outputs.
4. Add decision logging.
5. Add error recovery.
6. Test complete graph execution.
7. Verify alert and report generation.
8. Verify drift decisions.

Deliverables: working LangGraph orchestration, integration tests, sample agent execution logs, updated architecture diagram.

### Phase 3: Training automation and MLOps

#### Day 20: Training pipeline hardening
Status: **Completed** (2026-12-13). Improve the existing scripts in `src/training/` (`train_classical.py`, `train_lstm.py`, `train_sarimax.py`, `select_best.py`, `champions.py`, `registry.py`, `scoring.py`). Do not create duplicates.
Objectives:
1. Make training reproducible.
2. Validate training datasets.
3. Check missing values and feature compatibility.
4. Ensure time-based train/validation splitting.
5. Evaluate against the naive baseline.
6. Preserve the champion selection rules.
7. Verify Hopsworks Registry uploads.
8. Record model versions and metrics.

Deliverables: verified training pipeline, reproducible training commands, model evaluation reports, registry upload verification, training tests. Do not replace a champion unless the candidate passes the existing validation criteria.

#### Day 21: Automated retraining
Status: **Completed** (2026-12-13). The controller exists and is tested. Automatic retraining is **disabled** (`RETRAIN_ENABLED` is not set), as required.
Objectives:
1. Connect the Drift Agent's retraining decisions to training execution.
2. Implement a controlled retraining workflow.
3. Add data sufficiency checks.
4. Run training when eligible.
5. Compare candidates against the existing champions.
6. Register only qualifying models.
7. Record model versions and decisions.

Deliverables: retraining workflow, eligibility checks, model evaluation artifacts, registry verification, failure handling. Automatic retraining stays disabled until enough live data exists and the project owner approves enabling it.

#### Day 22: Hourly GitHub Actions workflow
Status: **Completed** (2026-12-13). The workflow is not active on GitHub until the secrets and the variable `AGENTWEATHER_MODE` are set (needs approval).
Objectives:
1. Create an hourly scheduled workflow.
2. Configure Python 3.12.
3. Install only the necessary dependencies.
4. Configure repository secrets.
5. Run the sequence `fill_gaps` → `run_pipeline` → `run_forecast` → LangGraph agent execution.
6. Add concurrency controls.
7. Add timeout handling.
8. Preserve execution logs.
9. Handle missed scheduled runs through gap recovery.

Deliverables: `.github/workflows/hourly_pipeline.yml`, updated environment documentation, GitHub Secrets instructions, workflow test report.

#### Day 23: CI/CD and automated quality checks
Status: **Completed** (2026-12-17). The result of the first CI run on GitHub still has to be confirmed.
Objectives:
1. Add automated offline tests.
2. Configure a GitHub Actions test workflow.
3. Pin important dependency versions.
4. Verify a clean install on Python 3.12.
5. Check imports from a fresh clone.
6. Add code-quality checks where appropriate.
7. Add workflow artifacts.
8. Document deployment and rollback procedures.

Deliverables: CI workflow, dependency configuration, automated test results, clean-install verification, CI/CD documentation.

### Phase 4: Inference and user interface

#### Day 24: Reusable inference layer
Status: **Completed** (2026-12-17, offline).
Objectives:
1. Create a reusable prediction interface.
2. Load the registered champion models.
3. Validate input features.
4. Generate 24-hour predictions.
5. Handle unavailable models.
6. Return structured forecast results.
7. Keep inference independent of the dashboard.

Deliverables: reusable inference module, inference tests, model loading verification, example prediction output. FastAPI is optional: build it only if a separate API is genuinely needed.

#### Day 25: Streamlit dashboard foundation
Status: **Completed** (2026-12-17).
Objectives:
1. Set up Streamlit.
2. Design the dashboard layout.
3. Add the project title and city information.
4. Display current weather conditions.
5. Display the current AQI.
6. Add metric cards.
7. Connect the dashboard to the inference and data layers.

Deliverables: `dashboard/app.py`, dashboard components, responsive layout, working data integration.

#### Day 26: Weather and air-quality forecast dashboard
Status: **Completed** (2026-12-17).
Objectives:
1. 24-hour temperature forecast.
2. AQI forecast.
3. Humidity forecast.
4. Rainfall and rain probability.
5. UV forecast.
6. Wind speed and direction.
7. Interactive charts.
8. Forecast timestamps and data freshness.

Deliverables: interactive forecasting dashboard, weather and AQI charts, forecast data integration.

#### Day 27: AI agent and model monitoring dashboard
Status: **Completed** (2026-12-18).
Objectives:
1. Active weather alerts.
2. Generated weather reports.
3. Agent decisions.
4. LLM success and failure information.
5. Data drift and model drift.
6. Model performance metrics.
7. SHAP explainability visualizations.
8. Model version and last update.

Deliverables: monitoring dashboard with sections for agent activity, drift visualizations, model performance and explainability.

#### Day 28: Dashboard deployment
Status: **Completed** (2026-12-20 update in the daily log).
Objectives:
1. Select a deployment platform.
2. Configure environment variables and secrets.
3. Deploy the Streamlit app.
4. Connect it to the required data sources.
5. Verify model and feature access.
6. Test the app remotely.
7. Document deployment instructions.

Deliverables: deployed dashboard, deployment configuration, secrets documentation, deployment verification report. No API keys or Hopsworks credentials in source code.

### Phase 5: Final testing and project delivery

#### Day 29: Complete system testing
Status: **Completed, with documented limitations** (see the daily log).
Objectives: test the following.
1. Offline tests.
2. Data ingestion.
3. Feature engineering.
4. Forecasting.
5. Model loading.
6. LangGraph orchestration.
7. Alert Agent.
8. Weather Report Agent.
9. Drift Agent.
10. Retraining safeguards.
11. GitHub Actions.
12. Dashboard functionality.
13. Failure scenarios and recovery.

Deliverables: end-to-end test report, bug-fix documentation, final verification checklist, updated README.

#### Day 30: Final project documentation and demonstration
Status: **Completed** for the repository deliverables (see the daily log).
Objectives: document the following.
1. Complete project documentation.
2. System architecture.
3. The data pipeline.
4. Model development and evaluation.
5. Hopsworks Feature Store and Model Registry.
6. LangGraph agent orchestration.
7. Monitoring and retraining.
8. Deployment.
9. Limitations and future improvements.
10. Demonstration steps.

Deliverables: complete README.md, final project report, architecture diagram, model comparison summary, agent workflow documentation, deployment guide, final demo checklist, clean GitHub repository.

---

## 3. Daily log

Entries for Days 2–14 are kept exactly as originally written. Only headings, commit dates and dated correction notes were added.

### Day 1

Not separately documented.

### Day 2 (commits: 2026-11-29)

Day 2: Wrote fetch_data.py that collects current weather, air pollution and UV for Lahore from three APIs. If one API fails it returns missing values instead of crashing. I added Open-Meteo for UV because OpenWeather's UV is paid, and it will also help with historical backfill later.

### Day 3 (commits: 2026-11-30)

Day 3: Built fusion (source priority, AQICN first for AQI with PM2.5 fallback), imputation (hourly grid, interpolation up to 6 hours, median fallback, _imputed flags) and feature engineering (hour/day/month, sin/cos encodings, rolling means, rate of change). Found that OpenWeather and AQICN disagree on PM2.5/AQI, so raw columns are kept as separate features.

Issue: pip install hopsworks failed on Python 3.13 ("No matching distribution found"). Fix: created a Python 3.12 virtual environment. This goes in the report's "issues and fixes" section.

### Day 4 (commits: 2026-12-02 to 2026-12-03)

Day 4 done: Hourly feature pipeline runs end to end and saves to Hopsworks (raw_observations v2, weather_features v2).
Issues and fixes (for the report):

pip install hopsworks failed on Python 3.13, so I used a Python 3.12 virtual environment.
"Could not find any project" happened because the API key was created without a project, so I created the project on the website.
"delta library is not installed" was fixed by installing deltalake.
Direct DELTA writes from my laptop failed with "RPC listener disconnected", so I switched to HUDI format, which writes through a cloud job.

### Day 5 (commits: 2026-12-03)

Day 5: Built the historical backfill. Open-Meteo supplies 180 days of hourly weather and air quality for Lahore. It runs through the same impute and feature code as the live pipeline, and a data quality report is saved. Targets are made by shifting time by 24 hours (not row counts), so gaps can't misalign them. The newest 24 hours are kept for forecasting only. A test proves this.
Report notes: History uses modelled CAMS AQI, while live uses AQICN station AQI, so a bias check is planned once enough live data exists. Models will use only core metrics and engineered features, because history can't supply aqicn_* and ow_* columns.

### Day 6 (commits: 2026-12-03)

Day 6: Wrote the EDA script. For each metric it draws a time series, distribution, hour-of-day and monthly patterns, and autocorrelation, and it computes outliers, a stationarity test and the naive 24-hour baseline score. Special handling: rain is zero-inflated (rainy-hour charts), wind direction is circular (wind rose, sin/cos). Charts are in docs/eda/ and will be reused on the dashboard.

### Day 7 (commits: 2026-12-04)

Day 7: Built the training pipeline: time-based 80/20 split with a 24h gap, naive baseline (value 24h before the target), Ridge and Random Forest for all metrics, scored with RMSE, MAE and R². Wind direction is predicted as sin/cos and scored with circular error. Rain probability uses a classifier (also scored by AUC). month and day_of_week are excluded from features because only about 6 months of data exist. Results in docs/training_results.md.
Day 7b: First results showed ML models losing to the naive baseline because training (Jun to Oct) and validation (Nov) were different seasons, and tree models can't extrapolate. Fixes: backfilled 730 days so training includes a full winter, and models now predict the change from the current value. Rain validation was almost rain-free, so rain metrics were unreliable then.

### Day 8 (commits: 2026-12-04)

Day 8: Added SARIMA(1,0,1)(0,1,1,24) per metric. Parameters are fitted once on the last 60 training days and then rolled forward with real observations, never re-fitted. Compared with naive, Ridge and Random Forest on the same origins via shared prediction files. SARIMAX gives no rain probability.

### Day 9 (commits: 2026-12-04)

Day 9: Added a multi-output PyTorch LSTM (2 layers, 64 units, 48-hour input). It predicts the 24h change for 8 quantities plus rain probability. Inputs are scaled with training-period statistics only. Early stopping uses the last 15% of the training period, not the validation period. Compared against naive, Ridge, Random Forest and SARIMAX on the same forecast origins.

### Day 10 (commits: 2026-12-04)

Day 10: Added the Model Registry step. For each of the 8 outputs the best of Ridge and Random Forest is stored as agentweather_<metric> in Hopsworks. A new model replaces the champion only if it scores better on the same validation data, because the champion is re-scored on today's validation set each time. SARIMAX and LSTM stay in the model comparison but are not registered, since they can't run cheaply in the hourly job and they won 1 and 0 metrics. Decisions are logged in docs/registry_decisions.md. Tested with unit tests and a full local-registry run.
For the report: Hopsworks library calls for the registry were not covered by local tests; the decision logic was.

### Day 11 (commits: 2026-12-06)

Day 11: Added the hourly forecast job. It loads the newest features and the 8 champion models from the Model Registry, predicts every metric 24 hours ahead, and writes one row per metric to the Forecast Ledger (a Hopsworks feature group with origin time, target time, metric, value, model type and version). Fallbacks: a missing, failed or not-better-than-naive champion, or a row with missing inputs, uses "same as now" and is labelled naive_fallback. It warns when data is more than 3 hours old. The next-24-hours curve is built from ledger rows whose target time is in the future. --bootstrap fills the last 24 origins once (retro-computed, flagged by run ID).

> **Correction (2026-12-11):** No code builds the next-24-hours curve from future ledger rows. The Alert and Report agents call `make_forecast(..., n_origins=24)` on the last 24 feature *rows* and never keep only targets after now. With gaps in the data, the curve can contain past target hours. **Fixed on Day 16** with `forecast.future_curve`.

### Day 12 (commits: 2026-12-06)

Day 12: Added explainability with SHAP (global importance and beeswarm charts, from 400 validation hours) and LIME (reasons for the newest forecast). Linear champions use exact LinearExplainer; forest champions use TreeExplainer. Models predict the 24h change, so explanations describe the change. Wind direction is explained via sin/cos parts. Related features share credit (for example aqi, aqi_roll_3h, aqi_roll_24h), so I group them when interpreting. Outputs are in docs/explain/. Tested that both methods find the real driver in synthetic models.

### Day 13 (commits: 2026-12-06)

Day 13: Built the logging foundation (agent call log with prompt, response, latency and status; failure log; decision log, all uploaded once per run and backed up locally) and the Alert Agent. Fixed rules in one file decide hazards (AQI, heat, cold, UV, wind, heavy rain, rain likely, fog, humid heat) on the worst hour of the next 24 hours. The LLM (Groq, openai/gpt-oss-20b) only writes the wording for three audiences. Fallbacks: retries on timeouts, 429 and 5xx, no retry on a wrong key, and deterministic templates when the call fails, the JSON is invalid, or the text contains a number that isn't in the facts. A "new alert" flag marks hazards that are new or more severe than the previous run.
Issue and fix: Groq deprecated the Llama models I planned to use (August 2026), so the model is configurable in .env and defaults to openai/gpt-oss-20b.
For the report: measure from the logs: LLM success rate, failures by status, latency, and how often LLM text is rejected for invented numbers.

### Day 14 (commits: 2026-12-06)

Day 14: Added the Weather Report Agent (news-style report from the forecast and alerts; LLM text is rejected for broken JSON, wrong length, invented numbers or a missing alert; template fallback; runs daily after 06:00 Pakistan time and after a new alert) and the Drift Agent. Data drift uses PSI on 8 features, comparing the last 7 days with training data from the same season. Model drift divides recent forecast RMSE (forecasts matched with actual observations from the Forecast Ledger) by the champion's validation RMSE. Thresholds: PSI 0.10 and 0.25, ratio 1.25 and 1.5. Retraining is requested when any model drifts or 3 or more data features drift together, at most once per 24 hours. Every check goes to the drift log; the team alert is written to drift_report.md.
For the report: live AQI (AQICN station) differs from training AQI (modelled CAMS), so AQI data drift is expected to appear; model drift needs about a day of hourly forecasts before it can be judged.

> **Correction (2026-12-11):** The `drift_log` feature group does not exist in Hopsworks, although the drift agent ran in non-dry mode (it wrote `drift_report.md`). The upload failed and the code only printed a warning, so the 24-hour retrain cooldown never takes effect. The "last 7 days" are the last 168 *rows*, not hours, so the 2026-12-06 check compared 167 backfill rows and 1 live row. To be fixed on Day 17.

> **Correction (2026-12-12):** Fixed on Day 17: clock-time windows, live-only hours, the drift log saved with `wait=True` and a recorded error, and a cooldown that falls back to the decision log. See `docs/drift_monitoring.md`.

### Day 15: Data recovery and pipeline reliability (2026-12-11)

Status: **Completed.** The live recovery was approved, inserted and verified. Details: `docs/data_recovery_verification.md`.

Objectives:
- Filtered Hopsworks reads.
- A safe `fill_gaps.py` (dry run by default).
- Recover the missing hours without touching live observations.
- Save every missing hourly feature row.
- Make the hourly pipeline more efficient.

Implementation details:
- **`feature_store.py`**:
  - `read_window(name, start, end, columns)` filters on the Hopsworks side, so only the time window is downloaded, not the whole table. It reads with `get_feature_group`, which never creates a group, and retries 3 times.
  - `read_raw_window` reads raw rows for a time window, and `existing_hours` returns the timestamps a group already has.
  - `read_raw_history` now uses the filtered read.
  - `write_raw` and `write_features` got a `wait=` option.
- **`targets.py`**: `load_features(hours=N)` reads only the last N hours. The default (`None`) still reads everything, for training, so existing callers behave exactly as before.
- **`history.py`**: new `fetch_range(start_date, end_date)`. `fetch_history` now uses it and returns the same result as before.
- **New `fill_gaps.py`**:
  - `plan_gap_fill` is a pure function, tested offline. It plans raw rows only for hours missing in `raw_observations`, using Open-Meteo weather and CAMS air quality.
  - Feature rows are built with the same impute and engineer code as the live pipeline, with 48h of context so rolling features are correct. They are written only for missing hours, plus placeholder rows that now have recovered data.
  - `check_no_overlap` refuses to write any existing hour. It runs while planning and again just before the insert.
  - `--apply` takes a snapshot of the live rows before and after the insert and stops with an error if they differ.
  - The current hour is never filled; it belongs to the live pipeline.
  - Outputs: `docs/gap_recovery_report.md`, `data/fill_gaps/planned_raw.csv` and `data/fill_gaps/planned_features.csv`.
- **`run_pipeline.py`**:
  - reads 72h of raw history with a time filter instead of the whole table;
  - `rows_to_save` saves the newest hour plus every hour of the last 48h that `weather_features` is missing;
  - an hour with no raw data is saved as a placeholder (all `<core>_imputed` flags True), which `fill_gaps` replaces later;
  - if the existing-hours read fails, it falls back to saving only the newest hour, the old behaviour.
- **No schema or feature group version changed.** Planned feature columns are identical to the existing `weather_features` columns.
- **How to tell live rows from modelled rows:** in `raw_observations`, `aqicn_aqi` or `ow_temp` is filled only by the live APIs, so no new column was needed.

Files created:
- `src/features/fill_gaps.py`
- `src/features/fill_gaps_test.py`
- `docs/gap_recovery_report.md` (the report from the latest run; regenerated every run)
- `docs/data_recovery_verification.md` (verification of the live recovery)

Files modified:
- `src/features/feature_store.py`
- `src/features/run_pipeline.py`
- `src/features/targets.py`
- `src/features/history.py`
- `CLAUDE.md`
- `docs/progress.md`

Commands executed:
- Offline test: `python -m src.features.fill_gaps_test`
- Regression tests: `pipeline_test`, `targets_test`, `forecast_test`, `drift_test`
- Dry run, read-only: `python -m src.features.fill_gaps --start 2026-12-04T07:00`
- Read-only Hopsworks probe of the filtered query types (a scratch script, not part of the project)
- Live recovery, approved: `python -m src.features.fill_gaps --start 2026-12-04T07:00 --apply`. It took 3 runs; see the issues below.
- Verification: `python -m src.features.fill_gaps --start 2026-12-04T07:00 --end 2026-12-11T17:00 --verify`, plus a read-back comparison
- Full offline suite: all 11 test modules

Test results (actual output):
- `fill_gaps_test`: "All gap recovery checks passed." It has 12 checks:
  - only missing raw hours are planned, and no existing hour;
  - the live AQICN row keeps AQI 300;
  - recovered hours carry Open-Meteo values and are not flagged as imputed;
  - placeholders are replaced and real feature rows are kept;
  - the rolling 3h mean uses real context;
  - hours Open-Meteo lacks are reported, not written;
  - nothing is written when nothing is missing;
  - the overlap guard raises an error;
  - the current hour is excluded;
  - `rows_to_save` keeps the newest hour plus missing hours of the last 48h only;
  - a raw gap becomes a placeholder.
- **Full offline suite: all 11 test modules pass.** That is the 10 existing ones plus `fill_gaps_test`.
- **Live recovery:**
  - 178 raw rows and 178 feature rows inserted for 2026-12-04 07:00 → 12-06 04:00 and 2026-12-06 06:00 → 12-11 17:00 UTC. That is 177 from the dry run, plus the 17:00 hour that had completed by the time of the apply run.
  - Both Hopsworks jobs SUCCEEDED.
- **`--verify`:** both feature groups have 179/179 hours, 0 missing.
- **Read-back:**
  - the live row (2026-12-06 05:00) is unchanged: `aqicn_aqi` 319.0, `ow_temp` 14.99;
  - stored feature values equal the planned values (largest difference 2.8e-14);
  - 0 recovered rows are flagged as imputed.
- **Dry run** (window 2026-12-04 07:00 → 2026-12-11 16:00 UTC, 178 hours):
  - 177 raw rows and 177 feature rows planned: 2026-12-04 07:00 → 2026-12-06 04:00 (46 h) and 2026-12-06 06:00 → 2026-12-11 16:00 (131 h).
  - 0 unrecoverable hours.
  - 1 live row excluded and kept unchanged: 2026-12-06 05:00, AQICN AQI 319.
  - Planned feature columns are identical to `weather_features`.
  - 0 imputed flags and 0 NaN in the model inputs.
  - At the join with the backfill, AQI is 261 at 06:00 (existing) and 261 at 07:00 (recovered).

Issues encountered and fixes applied (for the report):
- **Windows console encoding.** The first dry run crashed printing "→" (UnicodeEncodeError, cp1252). Fix: plain ASCII "->" in printed output.
- **Query service timeout.** The second dry run failed with "Deadline Exceeded" from the Hopsworks Query Service on its first query. A probe showed the first query of a session took 32 s, while the later filtered reads took 2–3 s each: timestamp only, 5 columns, and all columns. So it was a cold-start timeout, not a filter problem. Fix: `read_window` retries 3 times with 10 s and 20 s waits.
- **Kafka timeout on the first apply run.** The Hopsworks client failed with `KafkaException: Failed to get metadata: Local: Timed out` while getting Kafka offsets. In hsfs this happens before any data is sent, so nothing was written. Re-running was safe, because the plan is rebuilt from the current Hopsworks state and the overlap check runs again.
- **Bug found in the live write path on the second apply run.** All 178 raw rows were inserted (job SUCCEEDED). The feature insert then failed with `KeyError: 'timestamp'` before sending any data, because `features.loc[DatetimeIndex]` drops the index name.
  - Fix: `rename_axis("timestamp")`, plus a new offline check that runs the real write path (`reset_index` + `_add_keys`).
  - The third run planned 0 raw rows, because they now existed, and inserted the 178 feature rows from the stored raw data. This shows the recovery repairs itself after a partial failure.
  - Lesson for the report: test the exact write path offline, not just the planning logic.
- **Station vs modelled AQI.** The live AQICN AQI at 2026-12-06 05:00 is 319, while CAMS gives 187 and 182 for the hours on either side. This confirms the station-vs-model bias noted on Day 5, and is why recovered CAMS values must never replace live rows.

Remaining tasks:
- None for Day 15.
- Until the hourly workflow exists (Day 22), new gaps appear whenever the pipeline is not run. Run `fill_gaps --apply` before `run_pipeline` to repair them.

### Day 16: Forecast and agent correctness (2026-12-11)

Status: **Completed.**

Objectives:
- A shared `future_curve` helper.
- Forecasts contain only future target hours.
- Check data freshness, and skip alerts and reports when the data is stale.
- Require enough forecast coverage.
- Correct the report's current-weather line.
- Update the tests.

Implementation details (full explanation: `docs/forecast_correctness.md`):
- **`forecast.py`: `future_curve(features, champions, now)`.**
  - If the newest row is more than 3 h old (`MAX_AGE_HOURS`), it returns `stale_data` and an empty curve.
  - Otherwise it picks origins **by time**, every hour in (now − 24h, now], and drops every row whose `target_time <= now`.
  - It counts the distinct future hours. Fewer than 18 (`MIN_FUTURE_HOURS`) returns `low_coverage`.
  - It returns `(curve, status)`.
- **`forecast.py`: `current_conditions(features, now)`.** It returns the newest row within 3 h whose reported values were not imputed, plus `observed_at`, or `None` when there is no such row.
- **`alert_agent.py`:**
  - `main` uses `future_curve`.
  - The new `curve_usable(status, logger, agent)` logs `forecast_curve_ok`, `skipped_stale_data` or `skipped_low_coverage` to the decision log. When the curve is not usable, the agent publishes nothing.
- **`report_agent.py`:**
  - `main` uses `future_curve` and `curve_usable`, and builds the current-weather line with `current_conditions`.
  - `build_facts` now states when the data is from: "Now (latest data, <time> Pakistan time): ...". When coverage is below 24 hours, it adds a fact saying how many hours the forecast covers.
- **No change to the `alerts` or `weather_reports` columns**, and no feature group versions changed.

Files created:
- `docs/forecast_correctness.md`

Files modified:
- `src/forecast/forecast.py`, `src/forecast/forecast_test.py`
- `src/agents/alert_agent.py`, `src/agents/alert_test.py`
- `src/agents/report_agent.py`, `src/agents/report_test.py`
- `CLAUDE.md`, `docs/progress.md`

Commands executed:
- Tests: `python -m src.forecast.forecast_test`, `python -m src.agents.alert_test`, `python -m src.agents.report_test`, and the full offline suite.
- `python -m src.agents.alert_agent --offline --dry-run --no-llm`: stale-data path.
- `python -m src.agents.report_agent --dry-run --no-llm --trigger manual`: reads Hopsworks, writes nothing.
- `python -m src.forecast.run_forecast --dry-run --offline`

Test results (actual output):
- `forecast_test` has 5 new checks:
  - fresh data gives 24 future hours, now + 1h to now + 24h;
  - **regression check for the old bug:** with a 20-hour gap, `make_forecast(n_origins=24)` produces past targets, while `future_curve` produces none and reports `low_coverage` (10 h);
  - data 4 h old is `stale_data`; exactly 3 h is still fresh, with 21 future hours;
  - a future-stamped row is not used as an origin;
  - `current_conditions` skips an imputed newest row and returns `None` when the data is too old.
- `alert_test` and `report_test`: `curve_usable` logs the three decisions; the facts carry the observation time and the coverage note.
- **Full offline suite: all 11 test modules pass.**
- **Offline dry run** (local cache ending 2026-12-06): "Newest data is 133.6 hours old (limit 3 h). Nothing published."
- **Online dry run on the recovered Hopsworks data** (17,706 feature rows):
  - "Forecast curve covers 23 of the next 24 hours (newest data 1.6 h old)." The newest row is 17:00 UTC, so one of the 24 target hours had already passed and is correctly excluded.
  - A complete template report was produced for future hours only: an AQI 164 warning and a fog advisory.
- **`run_forecast --dry-run`:** all 8 metrics now use their champion models (Ridge or Random Forest v1). The only previous live forecast, on 2026-12-06, used `naive_fallback` for all 8. This is a direct result of the Day 15 recovery, because the 24h lag inputs exist again.

Issues encountered and fixes applied (for the report):
- **Model Registry connection drop.** The first online dry run failed with `requests.exceptions.ConnectionError: RemoteDisconnected` while opening the Model Registry, after the features had loaded. It was a transient network error; the retry succeeded. Day 22 (hourly workflow) should retry Hopsworks connections.
- **Test-file insertion.** A heredoc turned `\\n` into a real line break and caused a syntax error in `report_test.py`. Fixed directly in the file.

Remaining tasks:
- The agents still read the whole `weather_features` table through `load_features_any`, which takes about 1–2 minutes. `targets.load_features(hours=N)` exists since Day 15. Use it when the hourly workflow is built (Day 22); it needs about 72 h for the lag features.
- The Report Agent's `main` runs the Alert Agent's logic but does not save the alerts. That is existing behaviour; LangGraph will connect them on Days 18–19.

### Day 17: Drift monitoring reliability (2026-12-12)

Status: **Completed.** Code, offline tests and dry runs were done on 2026-12-12. The live `drift_log` upload was verified on 2026-12-13 (approved live run; see "Live verification" below).

Before starting: the Day 16 changes were committed as `e676d30` ("Day 16: future-only forecast curve with freshness and coverage checks") and pushed. Local `main` and `origin/main` were at the same commit.

Objectives:
- Measure drift over real time windows.
- Count only genuine live-source hours.
- Exclude bootstrap, naive-fallback and retro-computed forecasts.
- Compare forecasts only with observed actuals.
- Fix the `drift_log` upload.
- Add retraining safeguards.
- Test the drift decisions.

Implementation details (full explanation: `docs/drift_monitoring.md`):
- **Time windows.** `time_window(df, now, hours)` keeps (now − 168 h, now] by clock time. It replaces `features.tail(168)`.
- **Live hours.**
  - `live_source_hours(raw)`: an hour is live when `raw_observations` has `aqicn_aqi` or `ow_temp`.
  - `read_live_hours(now)` reads only those two columns for the window.
  - `live_rows` keeps the in-window live rows. `observed_values` also drops hours where that metric was imputed; the flags are parsed safely from bool or text.
  - A feature needs ≥ 72 such hours. If the live hours are unknown (offline or a read error), nothing is judged.
- **Eligible forecasts.**
  - `eligible_forecasts` drops `naive_fallback`, `bootstrap-*` run IDs and retro-computed rows (`created_at − origin_time` > 3 h), and keeps targets in the window. It returns counts per reason.
  - `resolved_forecasts` scores only targets that are live hours with that metric observed (`rain_prob` uses `precip_imputed`).
  - Model drift needs ≥ 24 resolved forecasts from ≥ 12 origin hours.
- **Retraining safeguards** (`decide_actions`):
  - AQI data drift is alert-only and does not count towards the 3-feature rule.
  - No retrain is requested when earlier requests cannot be read (`history_known=False`).
  - Only rows that trigger retraining get `retrain_requested`.
  - The outcome also reports `wants_retrain`.
  - The agent only sets the `retrain` flag. No training job and no registry change.
- **Cooldown source.**
  - `read_last_retrain_request` reads `drift_log` and the drift agent's rows in `agent_decision_log` (which is stored reliably), via the new `storage.read_fg_if_exists`.
  - A missing table counts as "no history". A read error counts as "unknown".
- **`drift_log` persistence.**
  - `to_log_frame` builds explicit types. The column is renamed `feature` → `feature_name` (the table never existed, so no schema version changes), and a new `n_samples` column is added.
  - `save_drift_log` writes the local backup `logs/drift_log.jsonl`, then calls `write_fg(..., wait=True)`.
  - On failure it prints `[ERROR]` and records a `drift_log_upload_failed` decision with the error text.
  - `storage.write_fg` gained an optional `wait` argument. Its default is unchanged for the other agents.
- **Diagnosis of the old failure** (read-only):
  - `drift_log` does not exist in Hopsworks.
  - The `agent_decision_log` row from the same non-dry run (`202612061212`) did arrive, so the connection and credentials worked.
  - hsfs 5.2.3 infers the drift frame's schema locally without error.
  - So the insert failed on the Hopsworks side, and the old code discarded the message. The exact cause cannot be recovered. Future failures are now recorded.

Files created:
- `docs/drift_monitoring.md`

Files modified:
- `src/agents/drift_agent.py`, `src/agents/drift_test.py`, `src/agents/storage.py`
- `CLAUDE.md`, `docs/progress.md`

Commands executed:
- `git commit` / `git push origin main` (Day 16), then `git fetch` and a HEAD comparison.
- Read-only Hopsworks checks: which agent feature groups exist, and the `agent_decision_log` contents.
- `python -m src.agents.drift_test` and the full offline suite (11 modules).
- `python -m src.agents.drift_agent --offline --dry-run --local`
- `python -m src.agents.drift_agent --dry-run` (reads Hopsworks, writes nothing)

Test results (actual output):
- **`drift_test`:** 12 check groups pass:
  - PSI and seasonal baseline;
  - clock-time windows, including a regression test where `tail(168)` reaches back across a 130 h hole;
  - live-source hours;
  - data drift on live, observed hours, including imputed flags given as text and the 2026-12-06 regression case (167 backfill hours + 1 live hour → `insufficient_data`);
  - eligible forecasts, with exact counts per exclusion reason;
  - resolved forecasts, where a recovered hour and an imputed actual are dropped;
  - model drift, with too few origin hours → not judged;
  - retrain rules and safeguards: AQI alert-only, unknown history → no request, cooldown;
  - last-request lookup from either table;
  - outputs and log frame types;
  - drift log persistence: failure recorded, success recorded, backup written both times.
- **Full offline suite:** all 11 modules pass.
- **Offline dry run:** every check `insufficient_data`; "no drift"; no retrain.
- **Online dry run** (2026-12-12):
  - "Last 168 h: 143 feature rows, 1 of them genuine live hours." The other 142 are recovered Open-Meteo/CAMS hours.
  - Ledger: `{'in_window': 8, 'naive_fallback': 8, 'bootstrap': 0, 'retro_computed': 0, 'eligible': 0, 'resolved': 0}`.
  - All 16 checks `insufficient_data`; decision "no drift"; no retrain requested.
  - On 2026-12-06 the old code requested retraining for 5 features from 167 backfill rows and 1 live row.

Issues encountered and fixes applied (for the report):
- **The full `weather_features` read timed out** ("Deadline Exceeded", Hopsworks query-service cold start) during the online dry run. The agent fell back to `data/features_cache.csv` for the training baseline. The live-hours and ledger reads came from Hopsworks, so the result is still correct. Day 22 should read the training baseline once, from a cached snapshot, or retry.
- **The `drift_log` error text was lost** because the old code only printed it. Fixed: every failure is now recorded in the decision log and backed up locally.

Live verification (2026-12-13, approved run of `python -m src.agents.drift_agent`):
- "Loaded 17706 rows from Hopsworks". The full read worked this time.
- "Last 168 h: 143 feature rows, 1 of them genuine live hours."
- All 16 checks `insufficient_data`. "Decision: no drift. Extra training run requested: False".
- "Feature Group created successfully". The `drift_log` insert job was `drift_log_1_offline_fg_materialization`, final status **SUCCEEDED**.
- "[OK] Saved 16 drift checks to the drift_log feature group."
- Read back from Hopsworks:
  - `drift_log` exists with 16 rows for run `202612121855`;
  - types: string, timestamp, double (`score`, `threshold`), bigint (`n_samples`);
  - 8 data and 8 model rows, all `insufficient_data` / `none`.
- `agent_decision_log` went from 4 to 6 rows. The 2 new rows for the run are `drift_check_finished` (`retrain: false`, `wants_retrain: false`, `live_hours: 1`, `eligible: 0`) and `drift_log_saved` (`rows: 16`).
- Local backup `logs/drift_log.jsonl` was written.
- No `drift_report.md` was written (no drift), and no `GITHUB_OUTPUT` was set (not running in CI).
- **The `drift_log` failure is resolved.** The old error text was never recorded, so the original cause stays unconfirmed. With the `feature` → `feature_name` rename and the insert waiting for the job, the upload works.

Remaining tasks:
- Drift can only be judged after at least 72 live hours exist, about 3 days of hourly pipeline runs. Model drift also needs ≥ 24 champion forecasts from ≥ 12 hourly origins. Both depend on the hourly workflow (Day 22).
- The training baseline still needs the whole `weather_features` table, which is slow and can time out.

Commit: `10bfe61` "Day 17: drift monitoring on live hours with eligible forecasts and retrain safeguards", pushed to `origin/main` on 2026-12-13. Local and remote were at the same commit afterwards.

### Day 18: LangGraph implementation (2026-12-13)

Status: **Completed.**

Objectives:
- Install and configure LangGraph.
- Design a shared `AgentState`.
- Create nodes for forecast processing and the Alert, Report and Drift Agents.
- Define the edges and conditional routing.
- Handle failures.
- Keep the standalone agents working.

Implementation details (full explanation and diagram: `docs/agent_graph.md`):
- **Dependency.** `langgraph` was added to `requirements.txt`; version 1.3.3 is installed, with langchain-core 1.9.4. It stays unpinned like the other dependencies until Day 23.
- **`src/agents/state.py`: `AgentState`**, a `TypedDict` with:
  - run settings: `run_id`, `now`, `dry_run`, `use_llm`, `offline`, `trigger`, `run_drift`, `logger`;
  - data: `features`, `champions`;
  - forecast: `curve`, `curve_status`;
  - alerts: `alerts`, `new_alerts`;
  - report: `report_trigger`, `report`;
  - `drift`;
  - `steps` and `errors`, which accumulate through `operator.add`.
- **`src/agents/graph.py`: 7 nodes**, `load_data → forecast → alert → plan_report → report → drift → finish`.
  - Each node wraps existing functions: `future_curve`, `curve_usable`, `run_alert_agent`, `report_needed`, `run_report_agent`, `current_conditions` and `run_drift_checks`. No agent logic was rewritten.
- **Routing.**
  - A curve with status `stale_data` or `low_coverage`, or a failed forecast, **skips alert and report** and goes to drift (or to finish with `--no-drift`).
  - `plan_report` applies the existing `report_needed` rule for `--trigger auto`.
  - A failed alert step skips the report.
- **Failure handling.** `guarded(name, on_error)` turns an exception into `state["errors"]`, a `node_failed` decision and safe default values, so the run always reaches `finish`.
- **Logging.** One `AgentLogger` per run, flushed once in `finish`. `finish` also logs a `run_finished` decision listing the steps and errors.
- **Testability.**
  - A `Services` dataclass holds every read and write. `Services.default(local)` connects the real functions; the tests pass fakes.
  - `run_graph` defaults to `dry_run=True`.
- **`drift_agent.py`.** The body of `main` was extracted into `run_drift_checks(features, champions, now, logger, offline, dry_run, scale)`, so the graph and the CLI share it. `main` still loads the data, calls it and flushes. Its behaviour and CLI are unchanged.
- **Unchanged:** the standalone CLIs of `alert_agent` and `report_agent`, all feature groups and schemas, and the models.

Files created:
- `src/agents/state.py`, `src/agents/graph.py`, `src/agents/graph_test.py`
- `docs/agent_graph.md`

Files modified:
- `src/agents/drift_agent.py` (the extraction only)
- `requirements.txt`, `CLAUDE.md`, `docs/progress.md`

Commands executed:
- `pip install langgraph==1.3.3`
- `python -m src.agents.graph_test`, then the full offline suite (12 modules).
- `python -m src.agents.graph --offline --local --dry-run --no-llm --trigger manual`
- `python -m src.agents.graph --mermaid`

Test results (actual output):
- **`graph_test`: 10 check groups pass:**
  - full path in order, with one alert saved, one report saved, drift run and **one** log flush;
  - dry run: nothing saved, logs not uploaded, drift told it is a dry run;
  - **stale data:** `load_data → forecast → drift → finish`, nothing saved, `skipped_stale_data` logged;
  - **low coverage:** the same skip; with `run_drift=False` the run goes straight to finish;
  - report triggers: no report before 06:00 Pakistan time without hazards; `new_alert` with a hazard; `daily` after 06:00; no report when one was already written today;
  - a failing alert step: error recorded, `node_failed` logged, no report, drift still runs;
  - failing load, forecast or drift steps are all contained;
  - a run through the **real** `forecast.future_curve` with 10-hour-old features is routed as `stale_data`;
  - the routing functions on their own;
  - the Mermaid diagram lists every node, and the standalone agents and `run_drift_checks` exist.
- **Full offline suite: all 12 modules pass.**
- **Offline graph dry run on the real cached data** (17,706 rows): "Newest data is 26.6 hours old (limit 3 h). Nothing published." Then `Graph run: load_data:17706 rows -> forecast:stale_data -> drift:no drift -> finish:logged {'agent_call_log': 0, 'agent_failure_log': 0, 'agent_decision_log': 3}`. Alert and report were correctly skipped, because the hourly pipeline has not run since the Day 15 recovery.

Issues encountered and fixes applied (for the report):
- `requirements.txt` had no trailing newline, so appending `langgraph` produced the line `limelanggraph`. This was spotted in the diff and fixed before committing.
- The fresh-data path (alerts and a report published from a usable curve) cannot be shown on real data until the hourly pipeline runs again. The newest feature row is more than 24 h old, and running the pipeline writes to Hopsworks, which needs approval. That path is covered by the offline tests.

Remaining tasks:
- An online dry run of the graph (`python -m src.agents.graph --dry-run --no-llm`) was not repeated. It reads the same Hopsworks data and would take the same stale-data path. Repeat it on Day 19 once fresh data exists.
- `load_data` reads the whole `weather_features` table, because drift needs the training baseline. It is slow and can hit the cold-start timeout (Day 22).
- The graph does not write Forecast Ledger rows yet. `run_forecast` still does that (Day 19).

Commit: `ba0a1dc` "Day 18: LangGraph orchestration of alert, report and drift agents", pushed to `origin/main` on 2026-12-13. Local and remote were at the same commit afterwards.

### Day 19: Complete agent integration (2026-12-13)

Status: **Completed.** The code and offline tests were done first. The end-to-end verification on fresh data was done after the approved data refresh; see "Data refresh, retry and fresh-data verification" below. The graph has not been run in live mode yet; that needs a separate approval.

Objectives worked on today:
- A LangGraph node that writes Forecast Ledger rows, reusing the existing forecast and ledger code.
- Only valid forecasts recorded, with correct origin and target times.
- Duplicate protection.
- Naive fallbacks and invalid rows excluded from model drift.
- Offline tests.
- Existing commands preserved.

Implementation details:
- **`src/forecast/ledger.py`** (new functions; `write_ledger` gained an optional `wait`):
  - `validate_ledger_rows(rows, now)` rejects:
    - `future_origin`;
    - `stale_origin` (origin more than 3 h old: a retro-computed forecast);
    - `bad_horizon` (target ≠ origin + 24 h);
    - `unknown_metric`;
    - `invalid_value` (missing or non-finite);
    - `duplicate_in_batch`, judged among the valid rows only, so a valid copy of a broken row is kept.
  - `plan_ledger_write(rows, now, existing_keys)` is a pure function. It validates, then drops every `(origin_key, metric)` already in the ledger. `existing_keys=None` (could not be checked) means nothing is written. It returns a report with `valid`, `rejected` by reason, `champion`, `naive_fallback`, `missing_metrics`, `already_in_ledger` and `to_write`.
  - `existing_ledger_keys(origin_times)` reads only `origin_key` and `metric` for those origins, filtered on the Hopsworks side. It never creates the feature group.
- **`src/agents/graph.py`: new node `record_forecast`**, between `forecast` and the curve routing.
  - Its rows come from `forecast.make_forecast(features, champions, n_origins=1, run_id)`, exactly what `run_forecast` writes.
  - It reads the ledger only when there are valid rows. It writes with `wait=True` and only in live mode.
  - Offline it never writes.
  - It logs `ledger_<status>`: `written`, `dry_run`, `duplicate`, `nothing_valid`, `not_checked` or `disabled`.
  - Failures are contained, and alerts and reports still run.
  - `--no-ledger` (or `record_ledger=False`) disables it. New `Services` fields: `ledger_forecast`, `read_ledger_keys`, `write_ledger`.
- **`src/agents/state.py`:** new keys `record_ledger` and `ledger`.
- **`src/agents/drift_agent.py`:** `eligible_forecasts` also excludes **invalid** rows (non-finite value, or a target that is not origin + 24 h) and reports an `invalid` count.
- **Decision:** naive-fallback rows are still written to the ledger with their label, as `run_forecast` always did, so the ledger records what the system actually forecast. They are excluded from model drift. Champion and fallback rows are counted separately in the node's report.
- **Unchanged:** `run_forecast` (CLI and behaviour), the standalone agents, the `forecast_ledger` schema and its primary key.

Files modified:
- `src/forecast/ledger.py`, `src/forecast/forecast_test.py`
- `src/agents/graph.py`, `src/agents/graph_test.py`, `src/agents/state.py`
- `src/agents/drift_agent.py`, `src/agents/drift_test.py`
- `CLAUDE.md`, `docs/agent_graph.md`, `docs/progress.md`

Commands executed:
- Tests:
  - `python -m src.forecast.forecast_test`
  - `python -m src.agents.graph_test`
  - `python -m src.agents.drift_test`
  - the full offline suite (12 modules).
- Offline dry runs:
  - `python -m src.forecast.run_forecast --offline --local --dry-run`
  - `python -m src.agents.graph --offline --local --dry-run --no-llm --trigger manual`
- Read-only checks for the refresh plan:
  - `python -m src.features.fill_gaps`, a dry run. Its regenerated `docs/gap_recovery_report.md` was copied to the session scratchpad, and the committed Day 15 report was restored with `git checkout`.
  - `python -m src.features.fetch_data`

Test results (actual output):
- **`forecast_test`, new Day 19 section:**
  - real `make_forecast` output validates (8 valid, 0 rejected);
  - fallback rows are counted as such;
  - each rejection reason is detected (`{"duplicate_in_batch": 4, "invalid_value": 2, "bad_horizon": 1, "unknown_metric": 1}`, 8 valid rows kept);
  - a 3 h old origin is accepted and 3 h 1 min is `stale_origin`;
  - existing keys are skipped (2 of 8), all existing → `duplicate`, unknown keys → `not_checked`, nothing written.
- **`graph_test`: 11 check groups**, the earlier 10 now including `record_forecast`, plus a new one:
  - successful write (8 rows: 7 champion, 1 fallback);
  - dry run (no write, one key read);
  - stale origin (no read, no write);
  - partial duplicates (5 of 8 written);
  - full duplicates (nothing written);
  - failed key read and failed insert (contained; the report still produced);
  - offline (`not_checked` live, `dry_run` with `duplicates_checked=False`);
  - an invalid value (7 of 8 written);
  - disabled.
- **`drift_test`:** invalid ledger rows (a NaN value, a 14 h horizon) are excluded: `{"in_window": 7, ..., "invalid": 2, "eligible": 2}`.
- **Full offline suite: all 12 modules pass.**
- **`run_forecast` offline dry run:** "[OK] Dry run: 8 rows prepared, nothing written." Unchanged.
- **Graph offline dry run** on the cached data: `load_data:17706 rows -> forecast:stale_data -> record_forecast:nothing_valid (0 written, 0 new) -> drift:no drift -> finish`. The 38.5 h old origin was correctly refused as a ledger row.
- **`fill_gaps` dry run** (2026-12-13, window 2026-12-11 07:00 → 2026-12-13 06:00 UTC):
  - 37 raw rows and 37 feature rows would be inserted (2026-12-11 18:00 → 2026-12-13 06:00);
  - 0 live observations in the window, 0 placeholders, 0 hours Open-Meteo could not supply;
  - recovered AQI 153–179, temperature 9.0–18.1 °C.
- **`fetch_data`:** all three live sources answered for 2026-12-13 07:00 UTC (`aqicn_aqi` 94, `ow_temp` 14.99, `uv_index` 3.7).

Issues encountered and fixes applied (for the report):
- **A mask type error** in `validate_ledger_rows` (a numpy array has no `.to_numpy()`), found by `graph_test`. Fixed.
- **Duplicates judged before validity.** The first duplicate rule discarded a valid second copy when the first copy was invalid; `forecast_test` found it. Fixed: duplicates are now judged among the valid rows only.
- **A wrong test assertion:** it expected saved alerts from a curve without hazards. The assertion was corrected.
- **`run_forecast` has no origin-age or duplicate check.** Live, it would write a 38 h old origin and upsert over existing keys. Left unchanged (preserved command), and documented: the graph node is the safe writer, and the two should not both run for the same hour (Day 22).

Commit: `a7dbfcc` "Day 19: Forecast Ledger integration with validation and duplicate protection", pushed to `origin/main` on 2026-12-13. Local and remote were at the same commit afterwards.

**Data refresh (2026-12-13, approved): stopped after a failed insert.**
- `fill_gaps` dry run at 07:53 UTC planned 37 hours.
- A second dry run at 08:13 UTC planned **38 hours**, 2026-12-11 18:00 → 2026-12-13 07:00 (07:00 had become a complete hour):
  - 38 raw and 38 feature rows;
  - 0 live observations in the window, 0 placeholders, 0 unsupplied hours;
  - reviewed: 38 consecutive unique hours, 0 `aqicn_aqi` / `ow_temp` values in the planned rows.
- `fill_gaps --start 2026-12-11T18:00 --end 2026-12-13T07:00 --apply`:
  - **raw_observations: 38 rows inserted.** The job `raw_observations_2_offline_fg_materialization` finished SUCCEEDED.
  - **weather_features: the insert failed** with `cimpl.KafkaException: KafkaError{code=_TIMED_OUT,val=-185,str="Failed to get metadata: Local: Timed out"}`. hsfs raised it while checking the Kafka offsets for the materialization job, in `kafka_engine._kafka_get_offsets`.
  - The post-insert "live rows unchanged" check did not run because of the exception.
- Read-only state check afterwards:
  - `raw_observations` has the 38 recovered rows: contiguous, no duplicate hours, no live-source values.
  - `weather_features` has **0** of them; it still ends at 2026-12-11 17:00.
  - The only live raw observation since 2026-12-03 (2026-12-06 05:00, `aqicn_aqi` 319, `ow_temp` 14.99) is unchanged.
- **Not run, per the stop rule:** `fill_gaps --verify`, `run_pipeline` and the graph dry run.

**Data refresh, retry and fresh-data verification (2026-12-13, approved).** Full run history: `docs/gap_recovery_report.md`.
1. **Dry run** (`--start 2026-12-11T18:00 --end 2026-12-13T07:00`): 0 raw rows and 38 feature rows planned. This matched the expected plan exactly. The rows were 38 consecutive unique hours with no live-source values.
2. **Retry with `--apply`:** 38 feature rows inserted. `weather_features_2_offline_fg_materialization` finished SUCCEEDED, and the output read "[OK] Inserted. 0 live row(s) verified unchanged." The Kafka timeout did not recur.
3. **`fill_gaps --verify`:** "raw_observations: 48/48 hours present, 0 missing; weather_features: 48/48 hours present, 0 missing. [OK] No gaps." Read-back checks:
   - all 38 hours exist in both tables, with no duplicate hours;
   - the recovered raw rows have 0 `aqicn_aqi` / `ow_temp` values;
   - the 2026-12-06 05:00 live row is unchanged (AQI 319, 14.99 °C).
4. **`run_pipeline`.** Before the run, 08:00 UTC existed in neither table (`existing_hours` check). It was run once at 08:50 and printed "[OK] Saved hour 2026-12-13 08:00:00+00:00 | AQI=94.0".
   - The OpenWeather *weather* request timed out (15 s), so `ow_temp`, `wind_dir` and `precip` were not observed. The pipeline continued, as designed.
   - Raw 08:00 row: `aqicn_aqi` 94, `aqicn_pm25` 94, `ow_pm2_5` 47.68, `uv_index` 3.0. Temp 15.0, humidity 89 and wind speed 1.5 come from AQICN.
   - Feature 08:00 row: the same core values. `wind_dir` 277 and `precip` 0.0 are flagged imputed; the other 5 core metrics are observed.
   - It is a genuine live hour (`aqicn_aqi` present).
5. **`python -m src.agents.graph --dry-run --no-llm --trigger manual`:**
   - "Loaded 17745 rows from Hopsworks", and "Forecast curve covers 24 of the next 24 hours (newest data 0.9 h old)".
   - Path: `load_data -> forecast:ok -> record_forecast:dry_run (0 written, 8 new) -> alert:2 alerts, 2 new -> plan_report:manual -> report:template -> drift:no drift -> finish`.
   - **Ledger plan:** 8 prepared, 8 valid, 0 rejected, **8 champion, 0 naive fallback**, 0 already in the ledger, duplicates checked. The 24 h lag inputs exist again, so every metric used its champion.
   - **Alerts:** AQI warning (AQI 175 around Sun 19:00 Pakistan time) and a fog advisory (90 % humidity at 11 °C around Mon 03:00). Both new, both template text.
   - **Report:** template, trigger manual, headline "Air quality warning for Lahore: AQI 175 expected around Sun 19:00".
   - **Drift:** "Last 168 h: 168 feature rows, 1 of them genuine live hours." All 16 checks `insufficient_data`. Ledger: 8 in window, all naive fallbacks from 2026-12-06, so 0 eligible. No drift, and no retrain requested.
   - Nothing was written to Hopsworks.

Remaining tasks (Day 19):
- A live graph run (writes ledger rows, alerts, a report and logs) needs a separate approval.
- Drift stays `insufficient_data` until there are at least 72 live hours (hourly runs, Day 22).
- Two network timeouts were seen today: Kafka metadata during an insert, and the OpenWeather read. The hourly workflow (Day 22) should retry Hopsworks inserts and API calls.
- `fill_gaps` can leave raw and feature tables out of step if the second insert fails. A re-run repairs it (shown today). Recorded for later hardening.

Superseded plan (kept for the record):
- **Needs approval:** finish the data refresh. Re-run `fill_gaps` (dry run; it should plan 0 raw rows and the missing feature rows), then `--apply`, then `--verify`, then `run_pipeline` for the current hour, then the graph dry run. Original plan: the data refresh (`fill_gaps --apply`, then `run_pipeline`), then an online `graph --dry-run` to verify alert, report, ledger and drift on fresh data, then (separately approved) one live graph run.
- Afterwards: add the sample execution logs and record the verification here.

### Day 20: Training pipeline hardening (2026-12-13)

Status: **Completed.** No retraining, no registration and no change to any model or champion. A live registration (and so `verify_registration` against Hopsworks) has not been exercised; it needs approval, and today nothing qualifies for registration.

Objectives:
- Reproducible training.
- Validated training data.
- Missing values and feature compatibility.
- A leak-free time split.
- Evaluation against the naive baseline.
- Champion rules preserved.
- Registry uploads verified.
- Model versions and metrics recorded.

Implementation details (full explanation: `docs/training_pipeline.md`). Every change is in the existing scripts; there is no new training module.
- **`src/training/data.py`:**
  - `drop_placeholder_rows`: placeholder hours (all 7 `<core>_imputed` true) and rows whose 24 h target is a placeholder are dropped, and the count is reported.
  - `validate_training_frame` raises `TrainingDataError` listing every problem:
    - missing feature or target columns;
    - NaN or infinite values;
    - a non-UTC index, duplicate or unsorted timestamps;
    - fewer than 1,000 rows.

    It also reports the longest gap and gaps over 6 h.
  - `load_training_data` applies both (`return_report=True` returns the report).
  - `check_time_split` raises on an empty part, overlapping periods, or a training target at or after the start of validation. `time_split` always calls it.
  - `training_manifest` and `frame_hash` record rows, ranges, SHA-256 hashes of the data, library versions and `SEED = 42`.
  - These apply to all four trainers, because they share these functions.
- **`src/training/select_best.py`** (selection rule unchanged):
  - a candidate model file whose `n_features_in_` differs from the current feature count is skipped with a warning;
  - `missing_features` names a champion's missing features in the reason;
  - `verify_registration` reads the registry back after each registration (newest version = the new one, and predictions on 48 validation rows equal the candidate's). A failure prints `[ERROR]` and is shown in the report;
  - the bundle `info` carries the manifest;
  - `write_decisions` adds "Beats naive" and "Verified" columns, the data line, and a `.json` copy;
  - new option `--report PATH`.
- **`src/training/train_classical.py`:** uses `SEED` from `data.py`, validates through `load_training_data`, and writes `models/training_manifest.json` plus a reproducibility line in `docs/training_results.md` (only when training runs).

Files created:
- `docs/training_pipeline.md`

Files modified:
- `src/training/data.py`, `src/training/select_best.py`, `src/training/train_classical.py`
- `src/training/training_test.py`, `src/training/registry_test.py`
- `CLAUDE.md`, `docs/progress.md`

Commands executed:
- `python -m src.training.training_test` and `python -m src.training.registry_test`
- The full offline suite (12 modules).
- `load_training_data(offline=True, return_report=True)` plus `time_split` on the real cache.
- `python -m src.training.select_best --offline --dry-run --report <scratchpad>/registry_decisions_day20.md`. It reads the Hopsworks registry and registers nothing. `docs/registry_decisions.md` was not touched.

Test results (actual output):
- **`training_test`, 5 new check groups:**
  - a clean frame passes; missing column + NaN + inf are reported together; duplicate, unsorted, non-UTC and too-short frames are refused; a 10-hour hole is reported as an 11 h gap;
  - placeholders: 1 placeholder hour gives 2 rows dropped (the hour itself and the row whose target it is); a one-metric imputation is kept; text flags are parsed;
  - leakage: a 10-hour gap (less than 24 h), an overlap and an empty part are all refused;
  - the manifest is identical for the same data, and a 1e-9 change alters the hash;
  - seeded models: identical trees, and predictions within 1e-12.
- **`registry_test`, 3 new check groups:**
  - registration verified; wrong version and different model detected; a lossy registry → `verified=False` with "VERIFICATION FAILED"; an unreadable registry → "could not be read back"; dry run → `None`;
  - a champion with a missing feature is named (`old_feature`) and replaced, as the rule says;
  - the report has the new columns, the data line and the JSON copy.
- **Full offline suite: all 12 modules pass.**
- **Real data:** "Training data: 17697 rows (2024-12-05 00:00:00+00:00 -> 2026-12-12 08:00:00+00:00), 0 placeholder row(s) dropped, longest gap 1 h." Split: 14,133 training rows to 2026-07-16 20:00, 3,540 validation rows from 2026-07-17.
- **Dry-run selection against the Hopsworks registry:**
  - all 8 candidates have exactly the RMSE of their v1 champions on the same data (aqi 25.460, temp 1.411, precip 0.698, rain_prob 0.253, humidity 7.258, uv_index 0.484, wind_speed 0.734, wind_dir 69.911);
  - all 8 beat naive; every action "kept current champion";
  - this read-only check confirms that the downloaded champions are the same models as the local candidate files;
  - data hash `1701e944c2ee4804`, scikit-learn 1.9.1.

Issues encountered and fixes applied (for the report):
- **Random Forest predictions differed between two identical fits** by up to 3.3e-16. Diagnosis: the fitted trees are identical; `n_jobs=-1` sums the tree outputs in a varying order. The test now checks the trees exactly and the predictions to 1e-12.
- **An indentation error** introduced in `train_classical.py` while adding the manifest write was caught by `training_test` and fixed.
- **A pandas FutureWarning** (downcasting in `fillna`) was replaced by `reindex(..., fill_value=False)`.

Remaining tasks:
- The first live `select_best` registration should be watched for its "Verified" column.
- SARIMAX and the LSTM get the validation and leakage checks through the shared functions, but do not write a manifest; they are comparison models only and are never registered.
- Day 21 (automated retraining) must keep retraining disabled until approved.

### Day 21: Automated retraining (2026-12-13)

Status: **Completed.** Automatic retraining is **disabled** (the switch `RETRAIN_ENABLED` is not set), as the roadmap requires. No production model was trained, registered or changed. The live paths (training on Hopsworks data with `--execute`, registration with `--register`, the `retrain_log` upload) have not been exercised; each needs approval.

Objectives:
- Connect the Drift Agent's retraining decisions to training execution.
- A controlled retraining workflow.
- Data sufficiency checks.
- Run training when eligible.
- Compare candidates against the existing champions.
- Register only qualifying models.
- Record model versions and decisions.

Implementation details (full explanation: `docs/retraining.md`):
- **New `src/training/retrain.py`**, the retraining controller. It reuses `train_classical` and `select_best`; it does not copy their logic. The run has five stages:
  1. **gather:**
     - the newest drift retrain request (`drift_agent.read_last_retrain_request`);
     - earlier retraining runs (`logs/retrain_log.jsonl` + the Hopsworks table `retrain_log`);
     - the champions;
     - the validated training data;
     - the genuine live hours since the champions' data ended (`drift_agent.read_live_hours`);
  2. **check:** `check_eligibility` is a pure function and lists every check with ok/required/detail:
     - `enabled`: the switch `RETRAIN_ENABLED=true` (drift trigger only);
     - `drift_request`: a request from the last 24 h that no earlier run handled (drift trigger only);
     - `cooldown`: at most one training run per 24 h; an unreadable history blocks;
     - `training_data`: `load_training_data` validation (Day 20);
     - `champions`: the registry is readable;
     - `new_live_data`: ≥ 168 genuine live hours after the champions' data. It is required for the drift trigger and advisory for a manual run by the owner;
  3. **train:** `train_classical.main` into `models/candidates/<run_id>/`, so `models/`, `docs/training_results.md` and `data/predictions/` are never overwritten;
  4. **compare:** `select_best.run` on the same validation data, with the **unchanged rule**. It is a dry run unless `--register`; registration includes `verify_registration`;
  5. **record:** one record per run (checks, decisions, versions, manifest, status, error) goes to `logs/retrain_log.jsonl` and `<run folder>/retrain_record.json`. Only a `--register` run uploads it to the Hopsworks table `retrain_log` (v1, created on first insert), and an upload failure is recorded, not hidden.
- **Modes:**
  - `plan` (default): checks only;
  - `train` (`--execute`): trains and compares, registers nothing;
  - `register` (`--execute --register`): needs approval.
- **Triggers:**
  - `drift` (default): needs the switch, a fresh request and enough live data;
  - `manual`: the owner starts the run.
- **Statuses:** `not_eligible`, `eligible_plan_only`, `candidates_compared`, `registered`, `no_improvement`, `verification_failed`, `failed`. The exit code is 1 for `failed` and `verification_failed`. `GITHUB_OUTPUT` gets `retrain_status=...` for Day 22.
- **Failure handling:** any exception stops the run at its stage (recorded as `stage` and `error`), and nothing is registered after it.
- **Small, backward-compatible options on existing scripts** (defaults keep the old behaviour):
  - `champions.load_candidate(..., models_dir=None)`;
  - `train_classical.main(..., models_dir, results_path, save_preds, data)`, which now returns `{manifest, results, models_dir}`;
  - `select_best.run(..., models_dir, data, registry)`.

Files created:
- `src/training/retrain.py`, `src/training/retrain_test.py`, `docs/retraining.md`

Files modified:
- `src/training/champions.py`, `src/training/train_classical.py`, `src/training/select_best.py`
- `CLAUDE.md`, `docs/progress.md`

Commands executed:
- `python -m src.training.retrain_test`
- The full offline suite (13 modules).
- `python -m src.training.retrain` (plan mode, drift trigger). It reads Hopsworks and writes nothing there. It appended one record to `logs/retrain_log.jsonl`.
- A read-only check that the Hopsworks table `retrain_log` does not exist (see Issues).

Test results (actual output):
- **`retrain_test`, 15 check groups, all passed:**
  - the switch is off by default;
  - drift-trigger eligibility: switch off, no or unknown or stale or already-handled request, cooldown, unknown history, bad data, unreadable champions, too little or unknown live data;
  - manual trigger: no request or switch needed, the live-data warning does not block, the safety checks still block;
  - helpers: champions' data end from a Day 20 manifest and from the older text range; last training run ignores plan runs and runs that failed before training;
  - with fake services:
    - the default run trains nothing;
    - an eligible plan run trains nothing;
    - train mode compares without registering or uploading;
    - register mode registers and uploads the record;
    - `no_improvement`; `verification_failed`;
    - bad data or champions block training;
    - a training error stops before comparing and is recorded;
    - an upload failure is kept in the local record;
    - the cooldown applies from history;
  - **real `train_classical` + `select_best`** on synthetic data with a temporary local registry: all 8 metrics registered and verified into an empty registry; the run folder holds the models, manifest, results and decisions; a same-data rerun gives equal scores, and with `--min-gain 0.001` every champion is kept.
- **Full offline suite: all 13 modules pass.** None of them logs in to Hopsworks.
- **Plan run on real data** (output): "Retraining run 202612130917-22518e | trigger drift | mode plan":
  - `[FAIL] enabled`: automatic retraining is disabled;
  - `[FAIL] drift_request`: the newest request (2026-12-06 12:14) is older than 24 h;
  - `[ok] cooldown`: no earlier training run;
  - `[ok] training_data`: 17,697 rows, 0 placeholders, longest gap 1 h;
  - `[ok] champions`: their data ends 2026-12-03 23:00;
  - `[FAIL] new_live_data`: 2 genuine live hours since then (need 168);
  - Status: `not_eligible`. `models/` is unchanged (files dated 2026-12-04), and `models/candidates/` was not created.

Issues encountered and fixes applied (for the report):
- **The first test run reached Hopsworks.** The synthetic-data test services inherited the real `upload`. The insert was refused before any data was sent ("Provided event_time feature timestamp doesn't exist"), and a read-only check confirmed that the table `retrain_log` was not created. Fixes:
  - the test services now override `upload`, `read_request` and `read_history`, and the suite reports 0 Hopsworks logins for every module;
  - the record row now has the `timestamp` event-time column that `write_fg` needs.
- **A retrained Random Forest can "beat" an identical champion by floating-point noise.** It is the same effect as the Day 20 issue (`n_jobs=-1` sums in a varying order). On the same data, `uv_index` was registered as v2 in the temporary test registry with an RMSE equal to 1e-16. The selection rule was **not** changed (as instructed); the existing `--min-gain` option prevents this (0.001 kept every champion). Recommendation for the owner: use `--min-gain 0.001` or more for retraining runs.
- **A wrong test expectation:** a request newer than the last run only fails the cooldown. The test was corrected.

Remaining tasks (each needs approval):
- A first `--trigger manual --execute` run on Hopsworks data. It trains into `models/candidates/` (about the cost of `train_classical`), registers nothing, and writes only local files.
- A `--register` run. It changes production champions only where a candidate is strictly better (plus `--min-gain`), and it creates the Hopsworks table `retrain_log`.
- Enabling automatic retraining (`RETRAIN_ENABLED=true`) once ≥ 168 genuine live hours exist after the champions' data (2 today). The hourly workflow (Day 22) supplies those hours.
- Day 22 can call `retrain` after the drift step. It stays disabled without the switch.

### Day 22: Hourly GitHub Actions workflow (2026-12-13)

Status: **Completed.** The workflow and its runner exist and are tested offline, and a local end-to-end run in `dry-run` mode passed. Nothing is active on GitHub yet: scheduled runs are skipped until the repository variable `AGENTWEATHER_MODE` is set, and the secrets have not been added. No Hopsworks write was made today. Retraining stays disabled.

Day 21 commit: `e390dd2` "Day 21: controlled retraining with eligibility checks, isolated candidates and run records", pushed to `origin/main`; local and remote were synchronized.

Objectives (roadmap section 2):
- An hourly schedule, Python 3.12 and only the necessary dependencies.
- Repository secrets.
- The sequence `fill_gaps` → `run_pipeline` → forecast → LangGraph agents.
- Concurrency control, timeouts and preserved logs.
- Recovery of missed runs.
- Retries for temporary failures, filtered reads, and no silent incomplete forecasts.

Implementation details (full explanation: `docs/hourly_workflow.md`):
- **New `.github/workflows/hourly_pipeline.yml`:**
  - triggers: cron `7 * * * *` plus a manual run with a mode choice;
  - the job is skipped on schedule unless `AGENTWEATHER_MODE` is `dry-run`, `collect` or `live`;
  - `concurrency: hourly-pipeline` (no cancelling a running write); `timeout-minutes: 55`; `permissions: contents: read`;
  - Python 3.12 with a pip cache; `pip install -r requirements-hourly.txt`;
  - the feature cache is kept with `actions/cache` (one entry per day);
  - secrets are passed only to the step that runs the stages; `RETRAIN_ENABLED: "false"`;
  - the logs are uploaded as an artifact (`if: always()`, kept 14 days).
- **New `src/workflow/hourly.py`, the runner.** The workflow calls only this module, so the order and the safety rules are testable Python:
  - stages: preflight (required secrets present, names only) → `fill_gaps` → collect → agents (graph) → retrain plan (only if drift requested it);
  - modes: `off`, `dry-run`, `collect` (writes data), `live` (also writes agent outputs);
  - retries only on temporary errors (timeouts, connections, 429/5xx, "Deadline Exceeded", Kafka/RPC, `SourceUnavailable`), with growing waits, and never for the live graph;
  - per-stage timeouts (exit 124 = temporary); a stage whose inputs failed is skipped;
  - logs go to `logs/hourly/<run_id>/<stage>.log` with secret values redacted, plus `summary.json`, `summary.md` and the GitHub step summary;
  - the exit code is 1 when any stage failed;
  - empty secret variables (an unset GitHub secret is "") are removed, so code defaults such as `GROQ_MODEL` still apply; without a Groq key the agents use templates;
  - `run_forecast` is not called: the graph's `record_forecast` is the single ledger writer (CLAUDE.md rule).
- **`run_pipeline.py`:** new opt-in flags `--wait`, `--keep-existing` (never overwrite an hour already in `raw_observations`; write nothing if this cannot be checked) and `--require-live` (save only if AQICN or OpenWeather answered, else `SourceUnavailable`). The defaults are unchanged.
- **`training/data.py`:** `load_features_incremental` (cache + metadata, a 72 h overlap re-read, a full refresh after 7 days, and an empty read keeps the cache) and `load_features_any(..., incremental=False)`. **`targets.load_features(start=...)`** gives a filtered read from a time.
- **`graph.py`:** new `--incremental` flag; `main` returns exit code 1 when any node failed (previously the CLI always exited 0).
- **`fill_gaps.py`:** new `--report PATH`. The runner writes the report to its log folder, so the hand-kept `docs/gap_recovery_report.md` is not overwritten every hour.
- **New `requirements-hourly.txt`:** without torch, shap, lime, statsmodels and matplotlib; with pyyaml for the workflow test.

Files created:
- `.github/workflows/hourly_pipeline.yml`, `requirements-hourly.txt`
- `src/workflow/__init__.py`, `src/workflow/hourly.py`, `src/workflow/hourly_test.py`
- `docs/hourly_workflow.md`

Files modified:
- `src/features/run_pipeline.py`, `src/features/fill_gaps.py`, `src/features/targets.py`
- `src/training/data.py`, `src/agents/graph.py`
- `CLAUDE.md`, `docs/progress.md`

Commands executed:
- `python -m src.workflow.hourly_test`
- The full offline suite (14 modules).
- `python -m src.workflow.hourly --mode live --plan` (prints the stages only).
- A read-only comparison of an incremental read with a full read, using a scratch cache.
- `python -m src.workflow.hourly --mode dry-run --no-llm` (reads only).

Test results (actual output):
- **`hourly_test`, 15 check groups, all passed:**
  - stages, flags and order per mode (recovery before the pipeline; no `--execute`, `--register` or `run_forecast` in any mode; the live graph has 1 try);
  - temporary vs permanent error detection;
  - secret names, redaction of values, preflight;
  - mode resolution (off by default, invalid modes rejected);
  - the runner with a fake process launcher: a normal run; the retrain plan only when drift asked; a temporary error retried with growing waits; a permanent error not retried while later stages still run and the run is reported as failed; the retry limit; a timeout retried; the live graph not retried and the retrain plan skipped after a graph failure; missing secrets run nothing; empty secrets dropped and templates used without Groq;
  - the workflow file: cron, manual mode, permissions, concurrency, timeout, Python 3.12, `requirements-hourly.txt`, every secret referenced by name only and only in the run step, `RETRAIN_ENABLED=false`, logs kept `always()`;
  - `run_pipeline` flags with a fake fetch and a fake Hopsworks: wait passed through; an existing hour is not overwritten (features only); no live source → `SourceUnavailable` and nothing written; an unreadable check → nothing written;
  - the incremental cache: full read first; then 76 rows read instead of 203; a recovered row replaced; same values as a full read; an empty read keeps the cache; a refresh after 7 days; broken metadata → full read;
  - the hourly imports load none of torch, shap, lime, statsmodels or matplotlib.
- **Full offline suite: all 14 modules pass**, and none logs in to Hopsworks.
- **Incremental vs full read on Hopsworks (read-only):**
  - full: 17,745 rows in 63 s; incremental: 73 rows read in 5 s, 17,745 rows after the merge;
  - the timestamps are identical; the largest numeric difference after `prepare_features` is 5.7e-14 (CSV float round trip); the 7 imputation flags are identical; only the integer width of hour/day/month differs (int64 vs int32).
- **Local run `--mode dry-run --no-llm`: all stages ok in 1 min 39 s:**
  - `fill_gaps` (plan): 48 hours checked (2026-12-11 14:00 → 2026-12-13 13:00), 1 live observation kept, 5 raw + 5 feature rows would be recovered (09:00–13:00), with the report written to `logs/hourly/20261213T140911Z/`;
  - collect: `fetch_data` answered (AQICN AQI 157);
  - agents: "load_data:17745 rows -> forecast:stale_data -> record_forecast:nothing_valid (0 written, 0 new) -> drift:no drift -> finish". The data is 6 h old, so alerts and the report were skipped, as intended;
  - retrain plan: not needed.

Issues encountered and fixes applied (for the report):
- **`fill_gaps` always rewrote the tracked `docs/gap_recovery_report.md`**, which has a hand-written run history. Fixed by adding `--report`; the runner writes the report into its log folder.
- **An unset GitHub secret is an empty string,** and `os.getenv("GROQ_MODEL", default)` then returns "" instead of the default. Fixed: the runner removes empty secret variables.
- **The graph CLI always exited 0,** even when a node failed, so the workflow could not see the failure. It now exits 1.
- **The runner did not read `.env` for local runs** (the preflight reported missing secrets). Fixed with `load_dotenv()`, which never overrides variables already set.
- **A test fake recorded an extra call,** making a "nothing written" assertion fail. The test was fixed; the code was correct.

Remaining tasks (each needs approval):
- Add the repository secrets on GitHub (a GitHub settings change, done by the owner in the web interface).
- A first manual `dry-run` run on GitHub Actions.
- Set `AGENTWEATHER_MODE=collect`, which starts hourly Hopsworks data writes (`fill_gaps --apply`, `run_pipeline`).
- Set `AGENTWEATHER_MODE=live`, which also turns on the graph's live writes (ledger, alerts, report, logs, drift log). This is the pending live graph approval.
- Day 23: pinned versions, a test workflow, and a clean-install check of `requirements-hourly.txt` on Python 3.12.

### Day 22 follow-up: first GitHub runs and the Hopsworks issue (2026-12-13 to 2026-12-17)

Correction to the Day 22 entry: it was committed as `8d52688`, and the GitHub secrets have since been added by the owner.

- **Manual `dry-run` on GitHub** (run 49125339645): every stage passed.
- **Manual `collect` on GitHub** (run id `20261213T152656Z`): `fill_gaps` wrote 09:00–14:00 to both tables; the `collect` stage then failed while saving the 15:00 raw row.
- **Cause, from the Hopsworks executor log supplied by the owner:** `HoodieUpsertException`, caused by `ArrayIndexOutOfBoundsException: Index 9 out of bounds for length 7` in `HoodieMetadataPayload`, inside Hudi's internal `column_stats` metadata of `raw_observations` v2. The raw schema did not change, and the insert a few minutes earlier succeeded, so the evidence points to the platform's metadata table and not to our data. Hopsworks has not confirmed this yet.
- **Read-only check** (`fill_gaps --verify`, 08:00–15:00): 08:00–14:00 are present in `raw_observations` and `weather_features`; 15:00 is in neither.
- **Status:** Hopsworks support has been contacted. No writes until they answer. `AGENTWEATHER_MODE` stays unset.

### Day 23: CI/CD and automated quality checks (2026-12-17)

Status: **Completed**, with one open check: the repository is private, so the first CI run on GitHub could not be read from the development machine. The owner has to confirm it on the Actions page. No Hopsworks connection, model registration or training run on real data was made today.

Objectives (roadmap section 2):
- Automated offline tests and a GitHub Actions test workflow.
- Pinned versions, a clean install on Python 3.12, imports from a fresh clone.
- Code-quality checks and workflow artifacts.
- Documented deployment and rollback.

Implementation details (full explanation: `docs/ci_cd.md`):
- **`.github/workflows/ci.yml`**, separate from the hourly workflow, on push to `main`, pull requests and manual start. It has no secrets and read-only permissions. Three jobs: compile and lint; full install + `pip check` + all tests + report artifact; clean install of `requirements-hourly.txt` + the tests of the hourly path.
- **`src/ci/run_tests.py`:** finds every `*_test.py`, runs each in its own process and writes `junit.xml`, `summary.md` and one log per module. Zero tests found is an error.
- **`src/ci/offline_guard.py`:** blocks non-local connections during the tests. An attempt fails the module even if the code catches the error. The runner also empties the API keys and does not pass on GitHub's output files or `PYTHONOPTIMIZE` (which would remove every assert).
- **Pinned versions:** all direct packages in the requirements files, and all direct and indirect packages in `constraints.txt` (from the tested `.venv`). `requirements.txt` now includes `requirements-hourly.txt`, so each version is written once. The hourly workflow installs with the constraints too.
- **`ruff.toml`:** rules `E9` and `F` only (real mistakes, no style).

Dependency review:
- Every package was unpinned. On 2026-12-13 the newest `hopsworks` was 5.2.5, so GitHub most likely installed that and not 5.2.3 (to be confirmed in the install log of that run). Since then 5.3.0 and 5.3.1 were released, and the next run would have used them. Now pinned to 5.2.3. This is not expected to fix the Hudi error, which happens in the Hopsworks server job.
- Conflict found: on Linux, `hopsworks[python]` installs `hops-deltalake`, which provides the same module as our `deltalake` requirement, so one overwrote the other. `deltalake` is now installed on Windows only.
- `pip check` on the local environment: no broken requirements.

Tests added (19 modules in total, 14 before):
- `fetch_test` (new): live sources and Open-Meteo history with faked HTTP, every kind of failure.
- `feature_store_test` (new): raw schema, primary key, inserts, the agreed feature group definition, filtered reads, retries.
- `inference_test` (new): bundle → registry → forecast gives the same values as in training; labelled fallbacks; unreadable registry; clipping.
- `process_test` (new): the hourly runner with real child processes: exit codes, timeout, retry, redaction, the Hudi error and "Connection closed" are not retried.
- `ci_test` (new): runner, guard, CI workflow, pins, all modules import.
- `pipeline_test`: only printed values and could never fail; now asserts fusion, AQI breakpoints, each imputation rule, the engineered features and that they never look ahead.
- `drift_test`, `graph_test`, `retrain_test`: the whole drift check with unreadable sources; the exit codes of the graph; the retrain command line (`--register` alone is refused).

Files created:
- `.github/workflows/ci.yml`, `constraints.txt`, `requirements-ci.txt`, `ruff.toml`, `docs/ci_cd.md`
- `src/ci/__init__.py`, `src/ci/run_tests.py`, `src/ci/offline_guard.py`, `src/ci/ci_test.py`
- `src/features/fetch_test.py`, `src/features/feature_store_test.py`, `src/training/inference_test.py`, `src/workflow/process_test.py`

Files modified:
- `requirements.txt`, `requirements-hourly.txt`, `.github/workflows/hourly_pipeline.yml` (install step only)
- `src/features/fetch_data.py` (AQICN "-"), `src/features/fill_gaps.py` and `src/features/fill_gaps_test.py` (lint)
- `src/features/pipeline_test.py`, `src/agents/drift_test.py`, `src/agents/graph_test.py`, `src/training/retrain_test.py`, `src/workflow/hourly_test.py`
- `CLAUDE.md`, `docs/progress.md`, `docs/hourly_workflow.md`

Commands executed:
- `python -m src.ci.run_tests --jobs 3` in the project and in a fresh `git clone`
- `python -m compileall -q src`, `python -m pyflakes src` (the same checks as ruff's `F` rules), `pip check`
- A read-only PyPI query for every pinned version

Test results (actual output):
- Project: **19 passed, 0 failed, 19 modules** (66 s). No module tried to reach the network.
- Fresh clone (no `data/`, `models/`, `logs/` or `.env`): **19 passed, 0 failed, 19 modules**.
- pyflakes: 3 findings (unused import, unused variable, f-string without a value), all fixed.
- PyPI query: all 127 pinned versions exist and none is withdrawn; 126 have a ready Linux package for Python 3.12, and `lime` installs from source.

Issues encountered and fixes applied (for the report):
- **AQICN "-" crashed the hourly step.** AQICN sends "-" when a station has no reading; `to_raw_frame` then raised `ValueError: could not convert string to float: '-'` and the whole hour was lost, including good OpenWeather values. It is now a missing value, and AQI falls back to the PM2.5 estimate.
- **The local clean install was not possible:** downloads from PyPI ran at about 5–10 KB/s. The clean install on Python 3.12 is done by CI on GitHub, and ruff itself runs for the first time there.

Remaining tasks:
- Owner: confirm the first CI run on GitHub (all three jobs green).
- Owner: compare the `hopsworks` version in the install log of the failed `collect` run with 5.2.3, for the support ticket.
- Hopsworks: fix the `raw_observations` v2 metadata table. Until then no writes.
- Proposed on 2026-12-13 and still waiting for approval: show the real exception (not the last log line) in the hourly summary, and log each insert separately.

### Day 24: Reusable inference layer (2026-12-17)

Status: **Completed**, offline. The Hopsworks model source uses the existing registry code but was not run today, because no Hopsworks connection was allowed.

Objectives (roadmap section 2): a reusable prediction interface; load the champions; validate features; 24-hour predictions; handle unavailable models; structured results; independent of the dashboard.

Scope: as planned. FastAPI, which the roadmap calls optional, was not built: the Streamlit dashboard can import the module directly.

Implementation details (full explanation: `docs/inference.md`):
- **`load_engine(source)`** loads the 8 champions from `hopsworks`, `local` or `snapshot` (`models/registry_upload/`). `check_bundle` verifies each one: its parts, its metric, the feature names and their order, and one trial prediction. A refused model is reported with the reason.
- **`validate_features`** cleans a copy of the table and lists every problem. Missing columns, NaN, infinities and text become missing values; nothing is guessed. Out-of-range readings are reported but kept.
- **`InferenceEngine.predict`** returns a `ForecastResult`: one forecast per metric with its model or fallback reason, the 24-hour curve, current conditions, data age, issues, and `to_dict()` for JSON.
- It reuses `load_champions`, `make_forecast`, `future_curve` and `current_conditions`. Champion selection and the fallback rule are unchanged. The graph and the agents were not edited.

Files created: `src/forecast/inference.py`, `src/forecast/inference_layer_test.py`, `docs/inference.md`.

Files modified: `src/forecast/forecast.py` (two fixes below; optional `reasons=True`), `CLAUDE.md`, `docs/progress.md`, `docs/ci_cd.md`.

Commands executed:
- `python -m src.forecast.inference --offline`, also with `--as-of 2026-12-13T14:30` and `--as-of 2026-12-13T08:30 --json PATH`
- `python -m src.ci.run_tests --jobs 3` in the project and in a fresh clone; `python -m compileall -q src`; `python -m pyflakes src`

Test results (actual output):
- Project: **20 passed, 0 failed, 20 modules**.
- Fresh clone (no `data/`, `models/`, `logs/` or `.env`): **20 passed, 0 failed, 20 modules**; the check with the real champions is skipped there.
- Model loading: all 8 real champions load, pass verification and predict. The snapshot files are byte-identical (MD5) to the version 1 champions downloaded earlier from the registry.
- The changed `forecast.py` against the committed version, 500 real hours × 8 metrics (4,000 forecasts, one champion removed on purpose): same labels; largest difference 1.7e-16 (Random Forest rounding).
- Example: replay of 2026-12-13 08:30 UTC gives status `ok`, with 24 of 24 future hours. At the real current time the status is `stale_data` (105 h old), which is correct while ingestion is stopped.

Issues encountered and fixes applied (for the report):
- **One missing column stopped all 8 forecasts.** `metric_forecast` selected the model columns outside its error handling, so a `KeyError` ended the run. Each affected metric now gets a labelled fallback.
- **Infinite values were not detected.** Only NaN was checked. Inputs with ±infinity, and NaN returned by a model, now also give a labelled fallback.
- **The snapshot files do not record their registry version.** The version is shown as unknown instead of being guessed.

Remaining tasks:
- Run `python -m src.forecast.inference --check --models hopsworks` (read only) when a Hopsworks connection is allowed.
- Day 25 needs clearly labelled cached or sample data while ingestion is stopped. Neither the cache nor the snapshot models are in the repository, so a deployed dashboard must read from Hopsworks.
- Still open from Day 23: the owner's check of the first CI run, the Hopsworks write fix, and approval of the clearer error messages.

### Day 25: Streamlit dashboard foundation (2026-12-17)

Status: **Completed**, with one open check: Hopsworks could not be reached from the development machine today, so a live screen with real Hopsworks data has not been seen yet. The failure path was seen.

Objectives (roadmap section 2): set up Streamlit; layout; title and city; current conditions; current AQI; metric cards; connection to the inference and data layers.

Scope: the roadmap objectives plus, at the owner's request, hourly charts for all 8 metrics. The charts overlap with Day 26, which can now focus on more interaction and detail. No FastAPI.

Implementation details (full explanation: `docs/dashboard.md`):
- **Entry point:** `streamlit run dashboard/app.py`. Data loading, formatting, charts, components and the page are separate modules; only `app.py` and `overview.py` use Streamlit.
- **Three modes:** saved data with replay of a chosen hour, live Hopsworks (reads only), and demo data. Live falls back to saved data and then to the demo, and the page says so.
- **Forecasts** come from `src/forecast/inference.py`. The dashboard does not load models or forecast itself.
- **Honest display:** imputed values are gaps; old data gives a red notice and hides the forecast; fallback forecasts are named, marked in the charts and starred in the table; demo data has a fixed date in January 2025.
- **Design:** one colour system for light and dark mode (checked with a colour-blindness validator), cards that reflow on a phone, and a table with the numbers of every chart.

Files created: `dashboard/__init__.py`, `app.py`, `overview.py`, `components.py`, `charts.py`, `data.py`, `formatting.py`, `theme.py`, `demo.py`, `dashboard_test.py`; `.streamlit/config.toml`; `docs/dashboard.md`.

Files modified: `requirements.txt` and `constraints.txt` (streamlit 1.68.0, altair 6.4.0 and 11 packages they need; no existing version changed), `src/ci/run_tests.py` and `src/ci/ci_test.py` (also cover `dashboard/`), `.github/workflows/ci.yml` (compile and lint `dashboard/`), `CLAUDE.md`, `docs/progress.md`, `docs/ci_cd.md`.

Commands executed:
- `pip install streamlit==1.68.0 -c constraints.txt`, `pip check`
- `python -m streamlit run dashboard/app.py` in the three modes, with screenshots in Chrome (1400 px light and dark, 390 px phone width)
- `python -m src.ci.run_tests --jobs 3` in the project and in a fresh clone; `python -m compileall -q src dashboard`; `python -m pyflakes src dashboard`

Test results (actual output):
- Project: **21 passed, 0 failed, 21 modules**.
- Fresh clone (no `data/`, `models/`, `logs/` or `.env`): **21 passed, 0 failed, 21 modules**.
- `pip check`: no broken requirements. pyflakes: no findings.
- Browser: 8 charts, no sideways scrolling at either width, no console errors; the hover readout shows value, hour and type.
- Live mode: `c.app.hopsworks.ai` did not accept a connection. The page gave up after the time limit and showed the saved data with its warnings.

Issues encountered and fixes applied (for the report):
- **A live read could hang.** With the network down, the Hopsworks login was still waiting after 9 minutes, and the page would have loaded forever. Live reads now stop after 120 seconds and the page falls back.
- **The chart readout did not appear**, because the hover area was a line 1 pixel wide. Each hour now has a 14-pixel hover area.
- **Old data was described as a forecast:** the first version still said "The next 24 hours" and "models in use" when the forecast was hidden. Titles, legend and model names now follow the status.
- **Visible in the replay of 13 December, 13:00:** AQI falls from 157 to 94 in one hour, where the data changes from recovered CAMS values to the live AQICN station. It is a change of source and not of the air. The page has a note about this.

Remaining tasks:
- Open the live mode once when Hopsworks can be reached (read only).
- Day 28: choose how a deployed dashboard gets its data. `data/` and `models/` are not in the repository, so without Hopsworks a deployed page can show only the demo with fallback forecasts.
- Still open: the owner's check of the CI runs on GitHub (this push installs the new packages on Linux for the first time), the Hopsworks write fix, and approval of the clearer error messages.

**Correction (2026-12-17, Day 26):** the Day 25 replay notice said "the models already know this period" for every date before the training date, also for 10 July to 3 December 2026. The models were not trained on those months; they were tested on them. The notice now tells the two periods apart.

### Day 26: Weather and air-quality forecast dashboard (2026-12-17)

Status: **Completed.**

Objectives (roadmap section 2): 24-hour forecasts of temperature, AQI, humidity, rainfall and rain probability, UV, wind speed and direction; interactive charts; forecast timestamps and data freshness.

Scope: Day 25 already had a chart for every metric. Day 26 adds a second page, **Forecast**, to explore one metric in detail. The Overview page is unchanged, except that the page choice is now under the title.

Implementation details (full explanation: `docs/dashboard.md`):
- **Exploration:** choice of metric, of 6, 12 or 24 forecast hours and of 0, 24 or 72 observed hours; key figures; an hourly table; a slider that shows all 8 metrics at one hour.
- **Comparison:** the forecast next to the day before. In replay also what was observed afterwards, with the average error of the forecast and of the rule "same as the day before" for that day.
- **Interpretation:** a description of each metric, AQI and UV categories with advice and hours per category, rain amount shown with its chance, and the reason for a fallback in plain words.
- **Model facts:** type, version, training period, test period and stored error. They come from the model files through a new `evaluation` field of the inference layer. No error is calculated or estimated by the dashboard, and a missing one is shown as "Not recorded".
- **Fair AQI comparison:** hours from the AQICN station and from the CAMS model are told apart and never compared with each other.

Files created: `dashboard/forecast_page.py`, `dashboard/explore.py`, `dashboard/forecast_page_test.py`, `dashboard/test_doubles.py` (test stand-ins moved out of `dashboard_test.py`, so both tests share them).

Files modified: `dashboard/app.py`, `overview.py`, `data.py`, `charts.py`, `components.py`, `formatting.py`, `theme.py`, `dashboard_test.py`; `src/forecast/inference.py` (`evaluation`); `CLAUDE.md`, `docs/dashboard.md`, `docs/inference.md`, `docs/ci_cd.md`, `docs/progress.md`. No new package.

Commands executed:
- `python -m src.ci.run_tests --jobs 3` in the project, `--jobs 2` in a fresh clone; `python -m compileall -q src dashboard`; `python -m pyflakes src dashboard`
- `python -m streamlit run dashboard/app.py` with screenshots in Chrome (1400, 1200 and 390 px; light and dark; replay, fallback forecast, old live data)
- One live read of `dashboard.data.build_view("live")` (read only)

Test results (actual output):
- Project: **22 passed, 0 failed, 22 modules**.
- Fresh clone (no `data/`, `models/`, `logs/` or `.env`): **22 passed, 0 failed, 22 modules**.
- pyflakes: no findings. Browser: no sideways scrolling and no console errors.
- **Live read, successful for the first time:** 96 hourly rows and all 8 champions (v1) came from Hopsworks. The newest row is 2026-12-13 14:00 UTC, so the page shows "The data is old" and hides the forecast, as intended. This closes the open live checks of Days 24 and 25.

Issues encountered and fixes applied (for the report):
- **A wrong notice from Day 25** about the period the models know (see the correction above).
- **The new page test logged in to Hopsworks** (read only) when it was started on its own with a key in `.env`. The test now empties the key first, like the Day 25 test. The test runner always did this.
- **The page choice was in the sidebar**, which is closed on a phone. It is now under the title.

Remaining tasks:
- A live page with a *current* forecast can be seen only when new data is collected again (blocked by the Hopsworks write issue).
- The observed-afterwards view judges one day. Errors over many live days belong to Day 27 (model monitoring) and need live ledger data.
- Still open: the owner's check of the CI runs on GitHub, the Hopsworks write fix, approval of the clearer error messages, and the data source of a deployed dashboard (Day 28).

### Day 27: AI agent and model monitoring dashboard (2026-12-18)

Status: **Completed.** The page works with the saved records, the demo, and live Hopsworks reads. A live read of the agent tables was partly successful (see the test results).

Objectives (roadmap section 2): active weather alerts; generated weather reports; agent decisions; LLM success and failure; data drift and model drift; model performance metrics; SHAP visualizations; model version and last update. The owner's request added: graph steps and their order, skipped work and its reason, drift windows and sample sizes, retraining eligibility, and the hourly pipeline.

Implementation details (full explanation: `docs/dashboard.md`, section "The Monitoring page"):
- **A third page, Monitoring,** with five summary cards and six tabs: Agent runs, Alerts and reports, Drift, Models, Retraining, Pipeline.
- **Records** (`dashboard/records.py`): the local logs (`logs/*.jsonl`, hourly summaries), the Hopsworks agent tables in live mode (read only, `read_fg_if_exists`, which never creates a table), or invented demo records. They are merged by id and filtered to the time shown, so a replay never shows later records. A table that cannot be read adds a sentence and the other sections still render.
- **Interpretation** (`dashboard/monitor.py`): the state of every run and step, with the reason a step did not run; LLM calls and template use; active alerts; the latest drift check, data and model drift apart, with window, data used and reason; the four retraining counts (requests, runs, trained, registered); model facts; SHAP shares with plain feature names.
- **No invented numbers:** errors come from the model files and drift scores from the drift log. A missing value is "Not recorded".

Production changes (small, tested):
- `drift_agent.decide_actions`: when no check had enough data, the reason was "no drift". It is now "drift not assessed: not enough data", and a mix says how many checks were assessed. Retraining decisions are unchanged. `drift_test` has the new cases.
- `graph.py`: `run_finished` also records `dry_run`. Before Day 27 a test run could not be told from a real one; older runs are shown as "Not recorded".

Files created: `dashboard/monitor_page.py`, `dashboard/monitor.py`, `dashboard/records.py`, `dashboard/monitor_page_test.py`.

Files modified: `dashboard/app.py` (third page, cached record reads), `charts.py` (bar chart), `components.py`, `theme.py`, `demo.py` (demo records), `dashboard_test.py` (stricter separation check: no agent writers, only `read_fg_if_exists` from `src.agents.storage`); `src/agents/drift_agent.py`, `drift_test.py`, `graph.py`; `CLAUDE.md`, `docs/dashboard.md`, `docs/drift_monitoring.md`, `docs/agent_graph.md`, `docs/ci_cd.md`, `docs/progress.md`.

Commands executed:
- `python -m src.ci.run_tests --jobs 3` in the project and in a fresh clone; `python -m compileall -q src dashboard`; `python -m pyflakes src dashboard`
- `python -m streamlit run dashboard/app.py` with screenshots in Chrome (1200 and 1400 px, 390 px phone; light and dark; replay and demo; all six tabs)
- Read only: `dashboard.data.build_view("live")` and `dashboard.records.read_hopsworks_safely()`

Test results (actual output):
- Project: **23 passed, 0 failed, 23 modules**.
- Fresh clone (no `data/`, `models/`, `logs/` or `.env`): **23 passed, 0 failed, 23 modules**.
- pyflakes: no findings. Browser: no sideways scrolling, no console errors.
- **Live read (read only):** the feature read timed out on the Hopsworks side ("Deadline Exceeded" after 3 attempts) and the page fell back to the saved data, as designed. A separate read of the agent tables returned 5 of 7 tables (`agent_decision_log` 6 rows, `drift_log` 16, `alerts` 2 from 6 December, `agent_failure_log` and `retrain_log` not created yet). `agent_call_log` and `weather_reports` timed out and were named on the page. Each table now gets one retry.
- **What the real records say:** 19 runs from 6 to 13 December. Every drift check since 12 December is "not assessed" (1 live hour of 72 needed, 0 of 24 forecasts). Three retraining requests on 6 December came from the old drift method. One retraining run (13 December) only checked and was not eligible. No model was trained or registered.

Issues encountered and fixes applied (for the report):
- **"No drift" when nothing was assessed.** Records since 12 December said "no drift" although no check had enough data. Fixed in the Drift Agent, and the page reads the recorded counts, so old records are also shown correctly.
- **Test runs could not be recognised.** The graph now records `dry_run`.
- **A replay showed records from after the chosen time** in the first version. Records are now filtered to the time shown.
- **A test used the wrong year:** the time filter hid the records of a June test view. The test now uses a December view.

Remaining tasks:
- Published alerts and reports appear only in live mode; a full live screen still needs a Hopsworks session without query timeouts.
- Model performance on live data ("Recent error") will appear once at least 24 forecasts per metric have a known outcome. This needs data collection, which is blocked by the Hopsworks write issue.
- Day 28: a deployed dashboard has no `logs/`, so its Monitoring page can show only the Hopsworks tables (live) or the demo.
- Still open: the owner's check of the CI runs on GitHub, the Hopsworks write fix, and approval of the clearer error messages.

### Day 28: Dashboard deployment (2026-12-18)

Status: **Partially completed.** The deployment is prepared, tested and documented; the platform is chosen. The app is not deployed yet: that needs the owner's sign-in on Streamlit Community Cloud (steps in `docs/deployment.md`). No hosted URL has been verified.

Objectives (roadmap section 2): select a platform; configure environment variables and secrets; deploy the app; connect the data sources; verify model and feature access; test remotely; document. Objectives 3 and 6 wait for the owner.

Implementation details (full explanation: `docs/deployment.md`):
- **Platform: Streamlit Community Cloud.** Compared with Hugging Face Spaces and Render on Streamlit support, private repositories, secrets, limits, data access and cost. It runs the app unchanged from the private repository and has a secrets store. No framework change, no server or container.
- **Packages** (`dashboard/requirements.txt`): only what the dashboard imports, pinned to `constraints.txt`. Community Cloud uses this file before the root one, so torch, statsmodels, SHAP and LangGraph are not installed. `ci_test` checks the pins; a new CI job installs the file on a clean machine and runs the dashboard tests.
- **Secrets** (`dashboard/hosting.py`): the platform gives secrets as `st.secrets`, the project reads environment variables. `app.py` copies three names (`HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `AGENTWEATHER_DASHBOARD_MODE`) into the environment before anything reads the settings; a value that is already set (a local `.env`) wins, other names are ignored, nothing is printed. `.streamlit/secrets.toml.example` lists the names only.
- **Clear failure reasons** (`data.describe_failure`): a refused key, a timeout and anything else now give different sentences ("Hopsworks did not accept the API key", "did not answer in time", "could not be reached"). The error text is never shown. The model load (`live_engine`) is now guarded like the feature read.
- **No saved data on a server:** "Saved data (replay)" is offered only when `data/features_cache.csv` exists (`data.available_modes`). Local replay is unchanged.
- **No logs on a server:** the Monitoring page says there is no logs folder and shows only the Hopsworks agent tables (live) or the labelled demo. Nothing is invented.
- **Models are not committed.** The 3 MB snapshot is a generated copy of the registry; live mode reads the registry.

Files created: `dashboard/hosting.py`, `dashboard/hosting_test.py`, `dashboard/requirements.txt`, `.streamlit/secrets.toml.example`, `docs/deployment.md`.

Files modified: `dashboard/app.py` (secrets bridge, modes in the sidebar), `dashboard/data.py` (`describe_failure`, guarded `live_engine`, `available_modes`), `dashboard/records.py` (failure reasons, logs message), `src/ci/ci_test.py` (pins of the new file), `.github/workflows/ci.yml` (job "Clean install of the dashboard requirements"), `CLAUDE.md`, `docs/dashboard.md`, `docs/ci_cd.md`, `docs/progress.md`.

Commands executed:
- `python -m src.ci.run_tests --jobs 3` in the project and in a fresh clone; `python -m pyflakes src dashboard`
- Clean install, twice, in new Python 3.12 environments: `pip install -r dashboard/requirements.txt -c constraints.txt`, `pip check`
- In that minimal environment, from a fresh clone without `.env`, `data/`, `logs/`, `models/`: `python -m src.ci.run_tests --only dashboard`, and `streamlit run dashboard/app.py` (no key; live without a key; a fake key in `.streamlit/secrets.toml`)
- Read only, minimal environment, project folder with the local `.env`: `streamlit run dashboard/app.py` in live mode
- Screenshots in headless Chrome: 1400 px and 390 px, light and dark, all three pages

Test results (actual output):
- Project: **24 passed, 0 failed, 24 modules**. Fresh clone: **24 passed, 0 failed, 24 modules** (no `.env`, `data/`, `logs/`, `models/`). pyflakes: no findings.
- Clean install: the first attempt stopped with a pip "ResolutionImpossible" message (numpy/scikit-learn); the same command run again and a second fresh environment both installed cleanly, and `pip check` found no broken requirements. The first failure could not be reproduced.
- Minimal environment, fresh clone: **4 passed, 0 failed** (the dashboard tests).
- No key: demo data with "no Hopsworks API key is configured and there is no saved data on this computer"; replay not offered.
- Fake key from `.streamlit/secrets.toml`: the key reached the app through the bridge, Hopsworks refused it, the page said "Hopsworks did not accept the API key" and showed the labelled demo. The extra `GROQ_API_KEY` in that file was not copied.
- **Real live read (read only) with the minimal packages:** the last 96 h of features read (newest hour 13 December 19:00, so "The data is old" and the forecast is hidden, as designed), 8 of 8 registry models ready, 6 of 7 agent tables read (`weather_reports` timed out and was named on the page).
- Layout: no sideways scrolling and no browser errors at 1400 px and 390 px, light and dark. One local test server stopped with a Windows socket error (WinError 64 in asyncio); it was restarted and the check repeated.
- Security review of the change set: no key values in any changed file; no `.env`, `data/`, `logs/`, `models/` or secrets file staged.

Issues encountered and fixes applied (for the report):
- **An invalid key read as "could not be reached".** The owner could not tell a wrong key from a network problem. Fixed with `describe_failure`.
- **A failed model load could stop the page,** because only the feature read was guarded. Now guarded.
- **A server would offer replay with no saved data.** Now hidden there.
- **First version of `hosting.py` imported Streamlit**, which the dashboard's separation test forbids. Moved the `st.secrets` read into `app.py`.

Remaining tasks:
- **Owner:** deploy on share.streamlit.io (main file `dashboard/app.py`, Python 3.12, secret `HOPSWORKS_API_KEY`), then share the URL or make the app public. Then: verify the hosted URL, startup, the three pages, the fallbacks and (only if seen) live data, and record it here.
- The first GitHub run of the new CI job is to be checked on GitHub.
- Live data stays old until the Hopsworks write problem is fixed and collection resumes.
- Still open: the owner's check of the CI runs on GitHub, the Hopsworks write fix, and approval of the clearer error messages in the hourly summary.

**Update (2026-12-20): deployment verified. Day 28 is now Completed.**
- The owner deployed the app on Streamlit Community Cloud: <https://agentweather-yvse6i9hmynqopewomxv6j.streamlit.app/>.
- The owner checked it in a browser on 2026-12-20:
  - the Overview and Forecast pages load, and the Monitoring page is deployed;
  - live mode is active and reports old data from 13 December 2026;
  - the forecast is hidden because the data is older than 3 hours;
  - the model information of all champions loads;
  - no raw errors or secrets are shown.
- Developer check on the same day: the URL redirects to the Streamlit sign-in page (`share.streamlit.io/-/auth/app`). The app is shared by invitation, not publicly, so it could not be opened without the owner's account. The hosted check above is therefore the owner's.
- To match the hosted configuration, the same commit (`a04ba52`) was run from a fresh clone with only `dashboard/requirements.txt` installed, no local data, logs or models, and a Hopsworks key in the environment. Result:
  - live features read (newest observation 13 Dec 2026, 19:00 Pakistan time);
  - 8 of 8 registry models loaded;
  - agent records read from Hopsworks;
  - "data is old" and "forecast hidden" shown.

  These captures are in `docs/screenshots/`.
- **Data collection limitation, separate from the deployment:** the dashboard is deployed and working. It cannot show current conditions or a live forecast because no new data has been saved since the Hopsworks write failure (Day 22 follow-up). This is not a deployment fault.
- **GitHub CI:** the owner reports having checked the GitHub Actions results manually on 2026-12-20. The job-level results were not supplied to this log, so it does not record which jobs passed.
- **Two cosmetic dashboard issues** were found in the screenshots and left unchanged (no code changes were approved):
  - the axis of the "How much better than the simple rule" chart reads `1e+1, 2e+1, 3e+1` instead of 10, 20, 30;
  - the Monitoring source line says "Records from Hopsworks and this computer" even where there is no logs folder.

### Day 29: Complete system testing (2026-12-20)

Status: **Completed, with documented limitations.**
- Every item on the Day 29 list was tested offline, and where possible against the real services in read-only mode.
- Saving data into Hopsworks (ingestion end to end) and live agent writes could not be tested, because Hopsworks writes are blocked (Day 22 follow-up).
- No production data, models, registry entries, feature groups or GitHub settings were changed.

Objectives and results (roadmap section 2):

| # | Area | How it was tested | Result |
|---|---|---|---|
| 1 | Offline tests | `python -m src.ci.run_tests --jobs 3` | **24 passed, 0 failed, 24 modules** |
| 2 | Data ingestion | `python -m src.features.fetch_data` (fetch only, no writes) | AQICN, OpenWeather and Open-Meteo all answered for 2026-12-20 17:00 UTC. **Saving is blocked** (Hudi) |
| 3 | Feature engineering | `pipeline_test`, `targets_test` | passed |
| 4 | Forecasting | `python -m src.forecast.inference --offline --models snapshot --as-of 2026-12-13T08:00` | status `ok`, 24 of 24 future hours, all 8 outputs from the trained models |
| 5 | Model loading | the same replay (snapshot); the hosted-style live run (Model Registry) | 8 of 8 models loaded from both sources |
| 6 | LangGraph orchestration | `python -m src.agents.graph --dry-run --no-llm --offline --local` | load_data (17,745 rows) → forecast `stale_data` → record_forecast (0 written) → drift → finish. Routing around stale data works. Nothing sent to Hopsworks; the dry run added 5 records to the local `logs/agent_decision_log.jsonl`, as designed |
| 7 | Alert Agent | `alert_test` | passed. Not run live: stale data stops it, as designed |
| 8 | Weather Report Agent | `report_test` | passed. Same as above |
| 9 | Drift Agent | `drift_test`; the dry run above | passed; live result "drift not assessed: not enough data" (correct: 1 live hour of the 72 needed) |
| 10 | Retraining safeguards | `retrain_test` (eligibility, cooldown, isolated candidates, no registration without the option) | passed. Live training and registration not exercised (disabled by design) |
| 11 | GitHub Actions | `ci_test` (workflow structure, pins, timeouts); the owner's manual check of the Actions page | structure verified offline; the owner reports having checked the runs (job results not supplied) |
| 12 | Dashboard functionality | `dashboard_test`, `forecast_page_test`, `monitor_page_test`, `hosting_test`; browser captures of all three pages, live and replay, desktop and phone | passed; screenshots in `docs/screenshots/` |
| 13 | Failure scenarios and recovery | `hosting_test` (missing key, refused key, slow read, failed model load); Day 28 checks with no key and a fake key; `process_test` (non-retried errors); `fill_gaps_test` (overlap protection) | passed |

Model evaluation re-check (read only): the 8 saved champions were re-scored on the validation period of the cached data and reproduced the recorded RMSE to within about 1% (`docs/final_submission_audit.md`, section 3).

Bug-fix documentation: no new defects were fixed today. The two cosmetic dashboard issues above are recorded, not fixed.

Files created: `docs/final_submission_audit.md` (end-to-end test report and final verification checklist).

Remaining tasks: none for Day 29 within the available scope. End-to-end ingestion and live agent writes need the Hopsworks fix.

### Day 30: Final project documentation and demonstration (2026-12-20)

Status: **Completed** for the repository deliverables. The written university project report is the owner's own submission document; it can draw on the README and the audit.

Objectives (roadmap section 2) and where they are met:
- Complete project documentation: `README.md`, rewritten from 2 lines into a full project README.
- System architecture: a Mermaid system architecture diagram in the README, checked against the code (sources → pipeline → Hopsworks → training/registry → inference layer → LangGraph agents → dashboard).
- Data pipeline: README section "Data pipeline"; details in `CLAUDE.md`.
- Model development and evaluation: README section "Models and evaluation". It keeps the registry evaluation (3,496 validation rows) and the five-family comparison (1,166 shared origins) apart, and explains why Random Forest is the UV champion although SARIMAX scored best in the comparison (Day 10 rule: only Ridge and Random Forest are registered).
- Hopsworks Feature Store and Model Registry: README architecture and pipeline sections.
- LangGraph agent orchestration: README "Multi-agent system" and an end-to-end workflow diagram (hourly stages and graph routing, matching `src/workflow/hourly.py` and `src/agents/graph.py`).
- Monitoring and retraining: README agent table; `docs/drift_monitoring.md`, `docs/retraining.md`.
- Deployment: README "Deployment" with the hosted URL; `docs/deployment.md`.
- Limitations and future improvements: README sections, including an honest account of the Hopsworks write failure.
- Demonstration steps: README "Demonstration checklist", with commands verified today.

Other deliverables:
- dashboard screenshots: `docs/screenshots/`, 8 genuine captures;
- references, dataset citations and acknowledgements in the README, including Open-Meteo under CC BY 4.0 and CAMS;
- final audit `docs/final_submission_audit.md`;
- a clean repository: no secrets, data, models or logs tracked.

Files created: `docs/screenshots/01_overview_live_desktop.png` … `08_forecast_replay_desktop.png`, `docs/final_submission_audit.md`.
Files modified: `README.md`, `CLAUDE.md` (status), `docs/progress.md`.

Remaining tasks:
- External: Hopsworks write fix, then resume collection (with approval).
- Owner: the written university report, and making the app public or inviting the examiners as viewers.

### After Day 30: Report and dashboard additions (2026-12-25)

Status: **Completed locally, not deployed and not committed.** (Update, 2026-12-26: since committed as `70eb69d`, deployed and verified in the hosted app; see the next entry.) This is extra work after the 30-day roadmap, done at the owner's request. No Hopsworks writes, no model or registry changes, no retraining, no workflow, secret or deployment changes.

Objectives:
- Write the formal project report (`docs/report.md`) and link it from the README.
- Add three dashboard improvements: historical forecasts from the Forecast Ledger, an EDA page, and LIME next to SHAP.
- Correct the wording about historical forecasts, update the documentation, and check the test fixtures and the hosted configuration.

Implementation details:
- **Past forecasts page** (`dashboard/past_page.py`, `dashboard/history.py`).
  - It reads `forecast_ledger` v1 through `read_fg_if_exists` only, under the 120 s deadline. Without a key or a working Hopsworks read it shows a failure category, never records.
  - `check_ledger` rejects bad times, horizons other than 24 h, unknown metrics, non-finite or out-of-range values and repeats.
  - Every run shows three times: input data hours (origins), computed and saved (`created_at`), and target hours.
  - A run saved more than 3 h after its newest origin is labelled **"Retrospective historical forecast reconstruction"**.
- **What the ledger holds** (read-only export, 192 rows):
  - `bootstrap-202612060533`, 184 rows: input data hours 2026-12-03 08:00 to 2026-12-04 06:00 UTC (23 origins), computed on 2026-12-06 05:35 UTC, 48 h after the newest input hour, with the saved Ridge and Random Forest v1 models. It covers 23 of 24 target hours. The target hour 2026-12-04 07:00 UTC is missing, because origin 2026-12-03 07:00 is absent; it stays missing.
  - Recomputing the 184 values with the snapshot v1 models reproduced them (largest difference 5.7e-14). This shows reproducible historical model inference, not live forecast availability or real-time operational forecasting.
  - `202612060543`, 8 rows: input hour 2026-12-06 05:00 UTC, computed 05:44 UTC. One hour, all naive fallbacks.
- **Data analysis page** (`dashboard/eda_page.py`, `dashboard/eda.py`): the 16 committed figures in `docs/eda/` with captions, the summary statistics and the findings. It states that the analysis covers six months (4,336 rows, 2026-06-06 to 2026-12-03) and was not re-run on the two-year history.
- **LIME on the Monitoring page** (`monitor.py`, `monitor_page.py`, `charts.effect_chart`).
  - It shows the single saved explanation in `docs/explain/lime_latest.csv`: input data hour 2026-12-04 06:00 UTC, target 2026-12-05 06:00 UTC, the same models (version 1). Re-running LIME on that data reproduced every rule and weight exactly.
  - The dashboard does not generate LIME live and imports neither `lime` nor `shap`. SHAP is still shown.
- The live forecast stays hidden while observations are more than 3 hours old; the freshness rule was not changed.
- Test fixtures: the invented ledger rows in `dashboard/test_doubles.py` now carry run ids containing `TEST-ONLY`. A new `dashboard_test` check fails if any non-test dashboard module imports `test_doubles`.

Files created:
- `docs/report.md`
- `dashboard/history.py`, `dashboard/past_page.py`, `dashboard/past_page_test.py`
- `dashboard/eda.py`, `dashboard/eda_page.py`, `dashboard/eda_page_test.py`
- `dashboard/lime_view_test.py`, `src/explain/lime_record_test.py`

Files modified:
- `dashboard/app.py`, `charts.py`, `components.py`, `monitor.py`, `monitor_page.py`, `theme.py`, `test_doubles.py`, `dashboard_test.py`, `monitor_page_test.py`
- `README.md`, `CLAUDE.md`, `docs/final_submission_audit.md` (a dated correction and update note), `docs/progress.md`

Commands executed:
- `python -m src.ci.run_tests --jobs 3`
- `python -m src.ci.run_tests --only dashboard --jobs 2`, in a dashboard-only install (`dashboard/requirements.txt` with `constraints.txt`)
- `python -m ruff check src dashboard` (ruff 0.17.7)
- the same suites in a fresh copy of the repository (tracked and new files only; no `data/`, `models/`, `logs/` or `.env`)
- read-only Hopsworks reads of `forecast_ledger` for the checks above

Test results (actual output):
- Full suite: **28 passed, 0 failed, 28 modules**. `src.explain.lime_record_test` ran the reproduction ("LIME reproduced exactly for the data hour 2026-12-04 06:00:00+00:00"), not the skip path.
- Dashboard-only install: **7 passed, 0 failed, 7 modules**. `lime` and `shap` are not installed, `pip check` found no broken requirements, and `dashboard/requirements.txt` lists neither.
- Fresh copy, dashboard-only install: **7 passed, 0 failed, 7 modules**.
- Fresh copy, full suite: **28 passed, 0 failed, 28 modules**. Without `data/` and `models/`, `lime_record_test` checked the file's shape and skipped the reproduction ("[skip] reproduction: needs the lime package, data/features_cache.csv and models/registry_upload/"), as designed.
- Ruff: **All checks passed.**
- GitHub CI was not run: nothing was pushed.

Issues encountered and fixes applied (for the report):
- The first page wording presented the bootstrap run as a forecast "from" 3–4 Dec. It was computed 48 h later, so the wording now separates the input data hour, the computation time and the target hour, and calls the run a retrospective reconstruction.
- The Day 29 audit said ledger rows were written on 3–6 Dec. All rows were saved on 6 Dec; this is corrected in a dated note in `docs/final_submission_audit.md`.
- Development fixes: `DataFrame.insert` tripped the dashboard's writer-name check, so `pd.concat` is used; page tests strip HTML tags before text checks; a pandas FutureWarning in `lime_view_test` was fixed by casting to object; headless Chrome needed an absolute profile folder for the layout captures.

Remaining tasks:
- Owner approval to commit and push, then to redeploy. The hosted app does not have these pages until then.
  - Update (2026-12-26): done. Committed and pushed as `70eb69d` with the owner's approval, and verified in the hosted app; see the next entry.
- The two cosmetic dashboard issues from Day 29 are still open.
- The screenshots in `docs/screenshots/` predate these additions.
- Hopsworks writes are still blocked.

### After Day 30: Dashboard additions deployed and verified (2026-12-26)

Status: **Completed.** The three dashboard additions are live in the hosted app and were verified there by the owner. The work today was documentation only: no dashboard code, models, data, Hopsworks tables, registry, secrets, GitHub Actions or Streamlit settings were changed.

Objectives:
- Record the commit, the CI result and the owner's verification of the hosted app.
- Replace the statements that said the additions were not yet deployed.
- If practical, add screenshots of the new pages.

What happened:
- **Commit and push (2026-12-25, owner-approved):** `70eb69d` "Dashboard additions: past forecasts, data analysis and LIME, with the formal report", 22 files. Local `main` and GitHub `main` both pointed to `70eb69d`.
- **GitHub CI, run 9 on `70eb69d`:** completed successfully. Jobs: Compile and lint (7 s), Offline tests (full install) (2 m 45 s), Clean install of the hourly requirements (1 m 20 s), Clean install of the dashboard requirements (54 s), all completed successfully. Read from the public Actions page; the `gh` CLI is not installed and the unauthenticated API limit was used up. The scheduled Hourly pipeline runs were skipped, as designed (`AGENTWEATHER_MODE` is not set).
- **Hosted app, verified manually by the owner (2026-12-26):**
  - Past forecasts: reads Forecast Ledger v1 read only; shows the retrospective bootstrap reconstruction saved on 6 Dec 2026 at 10:35 Pakistan time, with all eight outputs; states 23 of 24 hours and the missing target hour; warns that it was computed about 48 hours after the newest input data and is not a real-time operational forecast.
  - Data analysis: all 16 figures, the main findings, the statistics and the topic sections; the six-month, 4,336-row limitation is explained.
  - Monitoring → Models: the saved LIME explanation below SHAP, with Ridge v1, the input data hour, the target hour, the method and the feature contributions, identified as one historical explanation, not a live one.
- **Screenshots: not refreshed.** I tried to capture the new pages from an export of `70eb69d` run in the hosted configuration (dashboard packages only, no `data/`, `models/` or `logs/`, Hopsworks key only, read only). The first login hung, and after a restart the live feature read failed every time with Arrow Flight "Deadline Exceeded" (24 errors in the log over about a quarter of an hour). The ledger read worked, and the Past forecasts content was correct, but the page header showed the labelled demo fallback for the features. Such captures would not represent the hosted app the owner checked, so none were added to `docs/screenshots/`.

Unchanged:
- Hopsworks writes are still blocked, and hourly collection is off.
- Retraining is disabled; no automatic or daily training runs.
- The live forecast needs observations less than 3 hours old and stays hidden.
- The EDA covers six months only. LIME is one saved historical explanation.
- The Past forecasts page needs a working Hopsworks read.

Files modified: `README.md`, `CLAUDE.md`, `docs/report.md`, `docs/deployment.md`, `docs/progress.md`, `docs/final_submission_audit.md`.

Commands executed: the documentation checks listed in the test results below.

Test results (actual output):
- Relative links in the six edited files (files and heading anchors): 168 checked, 0 problems.
- No remaining undated "not yet deployed" statement; the older ones are dated records with an update note.
- `git diff --check`: clean. Only the six documentation files changed.
- Offline suite, run as a regression check: **28 passed, 0 failed, 28 modules**.

Remaining tasks:
- Screenshots of the new pages (for example from the hosted app, by the owner).
- Owner approval to commit this documentation update.
- External: the Hopsworks write fix.

---

## 4. Verification snapshots

### Pre-Day-15 audit and verification (2026-12-11)

These are read-only checks. Nothing was written to Hopsworks.

**Git**
- Commit `b54764e` (2026-12-11) started tracking `src/features/schema.py`, `src/utils/hopsworks_client.py`, `src/features/run_pipeline.py`, `docs/progress.md` and `CLAUDE.md`. Before that, committed code imported these modules but they were missing from the repository, so a fresh clone could not import it.

**Offline tests**
- All 10 offline test scripts passed:
  - `pipeline_test`, `targets_test`, `training_test`, `lstm_test`, `registry_test`;
  - `forecast_test`, `explain_test`, `alert_test`, `report_test`, `drift_test`.

**Hopsworks state on 2026-12-11, around 16:00 UTC**
- `raw_observations` v2 has 17,576 rows and `weather_features` v2 has 17,528 rows. In both, the newest row is **2026-12-06 05:00 UTC**, the only live (AQICN) hour after the backfill ended.
- **177 hourly rows are missing**:
  - 2026-12-04 07:00 → 2026-12-06 04:00 (46 h);
  - 2026-12-06 06:00 → 2026-12-11 16:00 (131 h, still growing).
- Open-Meteo (forecast API with `past_days`, the air-quality API and the archive API) returned complete data for every one of these hours, so all of them can be recovered.
- **`forecast_ledger` v1** has one bootstrap run (23 forecast origins, 2026-12-03 08:00 → 2026-12-04 06:00) and one live run (origin 2026-12-06 05:00).
  - The bootstrap forecasts used the champion models (Ridge or Random Forest).
  - The live run used `naive_fallback` for all 8 metrics, because its 24h lag inputs fall in the gap.
  - No forecast targets a future hour.
- **Model Registry:** 8 models, each at version 1.
- **Agent feature groups:**
  - `alerts`: 2 rows.
  - `weather_reports`: 1 row.
  - `agent_call_log`: 1 row.
  - `agent_decision_log`: 4 rows.
  - `agent_failure_log`: not created yet (expected: no LLM call has failed).
  - `drift_log`: missing (see the Day 14 correction).
- Reading a whole 17.5k-row table took several minutes, even for one column. Small agent tables took 4–10 s each.

**Other findings**
- `run_pipeline.py` saves only the newest engineered row, so imputed hours are never stored.
- `read_raw_history` downloads the whole raw table every hour.
- The local `data/features_cache.csv` ends at the same hour as Hopsworks.
- Backfill AQI reaches 542, above the forecast cap of 500.

**Planned fixes:** Day 15 (data recovery and pipeline), Day 16 (forecast and agent correctness), Day 17 (drift reliability).

---

## 5. Entry template (Day 15 onwards)

Copy this for every new day. Fill it with what actually happened.

```
### Day N: <title> (<YYYY-MM-DD>)

Status: Completed / Partially completed / Pending

Objectives:
- ...

Implementation details:
- ...

Files created:
- ...
Files modified:
- ...

Commands executed:
- ...

Test results (actual output):
- ...

Issues encountered and fixes applied (for the report):
- ...

Remaining tasks:
- ...
```
