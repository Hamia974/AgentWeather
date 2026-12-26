# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

AgentWeather is an agentic weather and air-quality forecasting system for Lahore. The coordinates are fixed in `src/utils/config.py`. It is a 30-day Data Science Shine Internship project.

The system forecasts 8 outputs 24 hours ahead: `aqi`, `temp`, `precip`, `rain_prob` (stored as 0–1, shown as %), `humidity`, `uv_index`, `wind_speed` and `wind_dir`. Keep these metric definitions.

Built so far (Days 2–30):
- the hourly feature pipeline and a 2-year backfill;
- EDA;
- five model families compared;
- 8 champions in the Hopsworks Model Registry;
- the hourly forecast job and the Forecast Ledger;
- SHAP and LIME explanations;
- three standalone agents (Alert, Weather Report, Drift);
- data recovery (`fill_gaps.py`), a future-only forecast curve, and reliable drift monitoring (Days 15–17);
- LangGraph orchestration of the three agents (Day 18), the ledger node (Day 19), training hardening (Day 20);
- a controlled retraining controller, disabled by default (Day 21);
- the hourly GitHub Actions workflow and its runner `src/workflow/hourly.py`, inactive until `AGENTWEATHER_MODE` is set (Day 22);
- the CI workflow, the offline test runner and pinned dependencies (Day 23);
- the reusable inference layer `src/forecast/inference.py` (Day 24);
- the Streamlit dashboard in `dashboard/`: the Overview page (Day 25), the Forecast page (Day 26) and the Monitoring page (Day 27);
- the deployment setup for Streamlit Community Cloud (Day 28): `dashboard/requirements.txt`, the secrets bridge `dashboard/hosting.py`, `.streamlit/secrets.toml.example`, `docs/deployment.md`. Deployed by the owner at https://agentweather-yvse6i9hmynqopewomxv6j.streamlit.app/ (shared by invitation; verified by the owner on 2026-12-20);
- system testing (Day 29) and the final documentation (Day 30): `README.md` (architecture and workflow diagrams, results, references), `docs/screenshots/`, `docs/final_submission_audit.md`;
- after Day 30 (2026-12-25, commit `70eb69d`; deployed and verified by the owner in the hosted app on 2026-12-26): the formal report `docs/report.md`, and three dashboard additions: the Past forecasts page (`dashboard/past_page.py`, `history.py`), the Data analysis page (`dashboard/eda_page.py`, `eda.py`) and the saved LIME explanation on the Monitoring page (`monitor.py`, `monitor_page.py`).

**Hopsworks writes are blocked (since 2026-12-13).** The `raw_observations` v2 materialization job fails inside Hudi's `column_stats` metadata ("Index 9 out of bounds for length 7"). Hopsworks support has been contacted. Until they confirm a fix, do not run `collect`, `live`, `run_pipeline` or `fill_gaps --apply`, and do not set `AGENTWEATHER_MODE`. Reads work. Details: `docs/progress.md`, Day 22 follow-up.

Not built: notebooks (`notebooks/` is empty; not required by the roadmap).

## Roadmap and status

The full objectives and deliverables for every day are in **`docs/progress.md`, section 2**. That file is the master record, and its daily log feeds the project report. Read it, and check `git status`, before starting any day.

| Day | Title | Status |
|---|---|---|
| 1 | Project initialization | Not separately documented |
| 2–4 | Data collection and feature engineering | Completed |
| 5 | Historical backfill | Completed |
| 6 | EDA | Completed |
| 7–9 | ML: naive, Ridge, RF, SARIMAX, LSTM | Completed |
| 10 | Model Registry | Completed |
| 11 | Forecasting system | Completed, known correctness issues (fixed on Day 16) |
| 12 | Explainable AI | Completed |
| 13 | Alert Agent | Completed |
| 14 | Weather Report and Drift Agents | Completed (reliability issues fixed on Day 17) |
| 15 | Data recovery and pipeline reliability (`fill_gaps.py`, filtered reads, persist all missing hours) | Completed |
| 16 | Forecast and agent correctness (`future_curve`, freshness, coverage) | Completed |
| 17 | Drift monitoring reliability (time windows, live-only counts, `drift_log` fix) | Completed (live `drift_log` upload verified) |
| 18 | LangGraph implementation (`src/agents/graph.py`, `state.py`) | Completed |
| 19 | Complete agent integration | Completed (fresh-data dry run verified) |
| 20 | Training pipeline hardening (improve the existing `src/training/` scripts; no duplicates) | Completed (live registration not exercised) |
| 21 | Automated retraining (`src/training/retrain.py`) | Completed (disabled; live training and registration not exercised) |
| 22 | Hourly GitHub Actions workflow (`.github/workflows/hourly_pipeline.yml`, `src/workflow/hourly.py`) | Completed (manual `dry-run` passed on GitHub; `collect` blocked by the Hopsworks issue) |
| 23 | CI/CD, pinned dependencies, clean-install check (`.github/workflows/ci.yml`, `src/ci/`) | Completed |
| 24 | Reusable inference layer (`src/forecast/inference.py`) | Completed (Hopsworks model source verified on Day 26) |
| 25 | Streamlit dashboard foundation (`dashboard/`) | Completed (live read verified on Day 26) |
| 26 | Forecast dashboard (`dashboard/forecast_page.py`, `explore.py`) | Completed |
| 27 | Agent and model monitoring dashboard (`dashboard/monitor_page.py`, `monitor.py`, `records.py`) | Completed |
| 28 | Dashboard deployment | Completed (deployed; verified by the owner on 2026-12-20) |
| 29 | Complete system testing | Completed, with documented limitations (Hopsworks writes blocked) |
| 30 | Final documentation and demonstration | Completed (repository deliverables) |

## Working rules

The user is a CS student learning data engineering, ML and AI. Explain what each significant module does, why it is needed, its key functions, and how to verify it.

1. **Inspect before implementing.** Read this file, `docs/progress.md`, the relevant code and `git status`. Never assume a task is undone without checking the code.
2. **One day at a time.** Finish, test and document the current day, then wait for approval before starting the next.
3. **Preserve existing work.** Do not rebuild working modules, delete files, overwrite `data/`, `models/` or `logs/`, or change feature group schemas or versions without approval and a stated reason.
4. **Approval needed for:**
   - live Hopsworks writes, including inserts, registering models and running the live pipeline or agents without `--dry-run`;
   - expensive training;
   - destructive commands;
   - deploying;
   - changing GitHub settings;
   - committing or pushing.

   Never force-push or rewrite history.
5. **Data safety.** Gap recovery defaults to dry run. Never overwrite an existing observation. Never replace live AQICN AQI with modelled CAMS AQI. A Hopsworks insert upserts on the primary key, so insert only keys that do not exist yet.
6. **Secrets.** Never print, log or commit key values. CI uses GitHub repository secrets. `.env.example` lists variable names only.
7. **End of each day.** Add an entry to `docs/progress.md` using the template in its section 5: date, objectives, files, commands, actual test results, issues and fixes, remaining tasks. Update this file only when guidance or architecture changes. Never mark incomplete work as completed.
8. **Corrections.** Fix a wrong progress entry with a dated "Correction" note, not by rewriting it.

## Environment and commands

- Use **Python 3.12** (`.venv/`). `hopsworks` has no wheels for Python 3.13.
- Install with `pip install -r requirements.txt -c constraints.txt`. All versions are pinned (Day 23); change one only as described in `docs/ci_cd.md`. The registry models were pickled with scikit-learn 1.9.1.
- Secrets go in `.env`; the template is `.env.example`.
  - Required: `OPENWEATHER_API_KEY`, `AQICN_API_KEY`, `HOPSWORKS_API_KEY`, `GROQ_API_KEY`.
  - Optional: `HOPSWORKS_PROJECT`, `GROQ_MODEL` (default `openai/gpt-oss-20b`), `ALERT_WEBHOOK_URL` (read by `drift_agent`).
  - The Hopsworks API key must belong to an existing project.
- Imports are absolute from the repo root (`from src.features...`), so run modules with `-m` from the repo root.

Feature pipeline:
- Full hourly pipeline (**writes to Hopsworks**): `python -m src.features.run_pipeline`. Day 22 opt-in flags: `--wait`, `--keep-existing` (never overwrite an hour already in `raw_observations`), `--require-live` (save only if AQICN or OpenWeather answered).
- Fetch only, no writes: `python -m src.features.fetch_data`
- Backfill: `python -m src.features.backfill --days N --dry-run`. Without `--dry-run` it uploads and overwrites existing hours. Do not re-run it over live data.
- Gap recovery (Day 15). It is a dry run by default. It writes `docs/gap_recovery_report.md` and the plan files in `data/fill_gaps/`.
  - Check the last 48 hours: `python -m src.features.fill_gaps`
  - Check from a date: `python -m src.features.fill_gaps --start 2026-12-04T07:00`
  - Add `--apply` to write to Hopsworks (**needs approval**), or `--verify` to re-read and list any hours still missing.
  - Hourly order: run `fill_gaps --apply` before `run_pipeline`.
  - `--report PATH` writes the report elsewhere (the hourly runner uses its log folder).

Training. Most scripts accept `--offline`, which uses `data/features_cache.csv`:
- `python -m src.training.train_classical`, `train_sarimax` and `train_lstm`
- `python -m src.training.select_best --offline --dry-run`. Add `--local` to use the local registry.
- Retraining controller (Day 21), plan only by default: `python -m src.training.retrain`. Add `--trigger manual` for an owner-started run, `--execute` to train candidates into `models/candidates/<run_id>/` and compare them (nothing registered), and `--execute --register` to register winners (**needs approval**). `--offline`, `--local` and `--min-gain` are also accepted. The drift trigger also needs `RETRAIN_ENABLED=true`, which is **not set**.

Forecast:
- `python -m src.forecast.run_forecast --dry-run`
- `--bootstrap` was run once already. Do not repeat it.
- Inference layer (Day 24, read only; details: `docs/inference.md`): `python -m src.forecast.inference --offline`. Options: `--models hopsworks|local|snapshot`, `--as-of TIME` (replay), `--check` (verify the models only), `--json PATH`.

Agents, each with `--dry-run`, plus `--no-llm` for templates only:
- `python -m src.agents.alert_agent`
- `python -m src.agents.report_agent --trigger auto`
- `python -m src.agents.drift_agent`. The extra option `--threshold-scale 0.1` forces drift for a demo.
- All three as one graph (Day 18): `python -m src.agents.graph --dry-run --no-llm`. It also takes `--offline`, `--local`, `--no-drift`, `--trigger auto|manual|daily|new_alert` (default `auto`), `--no-ledger`, `--incremental` (Day 22: recent rows only, merged into the feature cache) and `--mermaid`, which prints the diagram.

Hourly workflow (Day 22; details: `docs/hourly_workflow.md`):
- `python -m src.workflow.hourly --mode off|dry-run|collect|live` (add `--plan` to print the stages, `--no-llm`). Without `--mode` it uses `AGENTWEATHER_MODE`, and when that is unset nothing runs.
- Stages: preflight → `fill_gaps` → collect (`run_pipeline --wait --keep-existing --require-live`) → `graph --incremental` → `retrain` (plan only, and only if drift requested it). `run_forecast` is not called: the graph is the single ledger writer.
- It retries only temporary errors and never retries the live graph. Logs go to `logs/hourly/<run_id>/`, and the exit code is 1 when any stage failed.
- On GitHub, scheduled runs are skipped until the repository variable `AGENTWEATHER_MODE` is set. `collect` and `live` start Hopsworks writes (**needs approval**). The workflow installs `requirements-hourly.txt` with `constraints.txt`.

Dashboard (Days 25–28, read only; details: `docs/dashboard.md`): `streamlit run dashboard/app.py`. `AGENTWEATHER_DASHBOARD_MODE=replay|live|demo` sets the first mode (default: saved data, else demo). Deployment (Day 28; details: `docs/deployment.md`): Streamlit Community Cloud, main file `dashboard/app.py`, Python 3.12, packages from `dashboard/requirements.txt` (install locally with `-c constraints.txt`), secrets `HOPSWORKS_API_KEY` (+ optional `HOPSWORKS_PROJECT`, `AGENTWEATHER_DASHBOARD_MODE`) in the platform's secrets box.

Explainability: `python -m src.explain.explain --offline`

**Offline tests.** These are print-and-assert scripts, not pytest. They make no API or Hopsworks calls and write only to temporary folders. Run all of them with `python -m src.ci.run_tests` (Day 23: network blocked, API keys emptied; `--only TEXT`, `--jobs N`, `--report-dir DIR`), or one with `python -m <module>`. A new `*_test.py` file in `src/` or `dashboard/` is found automatically:
- `src.features.pipeline_test`, `src.features.targets_test`, `src.features.fill_gaps_test`, `src.features.fetch_test`, `src.features.feature_store_test`
- `src.training.training_test`, `src.training.lstm_test`, `src.training.registry_test`, `src.training.retrain_test`, `src.training.inference_test`
- `src.forecast.forecast_test`, `src.forecast.inference_layer_test`, `src.explain.explain_test`
- `src.agents.alert_test`, `src.agents.report_test`, `src.agents.drift_test`, `src.agents.graph_test`
- `src.workflow.hourly_test`, `src.workflow.process_test`
- `src.ci.ci_test`
- `dashboard.dashboard_test`, `dashboard.forecast_page_test`, `dashboard.monitor_page_test`, `dashboard.hosting_test`, `dashboard.past_page_test`, `dashboard.eda_page_test`, `dashboard.lime_view_test`, `src.explain.lime_record_test`

CI (`.github/workflows/ci.yml`, details: `docs/ci_cd.md`) runs on every push and pull request: compile, `ruff check src dashboard` (rules E9 and F, `ruff.toml`), a clean install and all offline tests, plus clean installs of `requirements-hourly.txt` and `dashboard/requirements.txt` with their tests. It gets no secrets and never contacts Hopsworks; keep it separate from the hourly workflow.

## Feature pipeline architecture

`run_pipeline.run()` runs one hourly step:

1. **Fetch** (`fetch_data.py`): three sources go into one flat dict with prefixed keys: OpenWeather (`ow_*`, weather and air pollution), AQICN (`aqicn_*`) and Open-Meteo (`uv_index`). The timestamp is truncated to the UTC hour. A failed source simply leaves its keys out (`_get_json` returns `None`); it never raises. AQICN's "-" (no reading) becomes a missing value.
2. **Fuse** (`fuse.py`): `CORE_PRIORITY` fills the 7 core metrics (`temp, humidity, wind_speed, wind_dir, precip, uv_index, aqi`) from the first source that has a value. AQI falls back to a US-EPA conversion of `ow_pm2_5`. All raw source columns are kept as extra features on purpose, because the sources disagree on PM2.5 and AQI.
3. **Reindex to schema** (`schema.py` + `feature_store.to_raw_frame`): Hopsworks needs identical columns on every insert, so frames are always reindexed to `RAW_COLUMNS` and cast to float. **If a source starts returning a new field you want to keep, add it to `schema.py`**; otherwise it is silently dropped. Changing the schema needs a new feature group version.
4. **History + impute** (`impute.py`): the last 72h of raw rows are read back from Hopsworks with a time filter (`HISTORY_HOURS`) and concatenated with the new row. The frame is made strictly hourly (`asfreq("h")`) and `<core>_imputed` flags are set. Then:
   - precip gaps become 0;
   - wind_dir is forward/back filled (it is circular, so no interpolation);
   - other numeric columns get time interpolation (at most 6h);
   - anything left gets the column median.

   The output is indexed by timestamp.
5. **Engineer** (`engineer.py`): calendar features, sin/cos encodings (hour, wind direction), `is_raining`, and 3h/24h rolling means plus 1h/3h differences for the core metrics. Rolling features are the reason step 4 loads history.
6. **Save** (`feature_store.py`): the new *raw* (un-imputed) row goes to `raw_observations`. `rows_to_save` sends `weather_features` the newest hour plus every hour of the last 48 that is missing there (`PERSIST_HOURS`).
   - An hour with no raw data becomes a **placeholder**: all 7 `<core>_imputed` flags are True.
   - `fill_gaps.py` replaces a placeholder only after it recovers Open-Meteo data for that hour.

**Gap recovery** (`fill_gaps.py`): `plan_gap_fill` is a pure function, tested offline. It plans raw rows only for hours `raw_observations` lacks, using Open-Meteo/CAMS data from `history.fetch_range`. Feature rows are built with the same impute and engineer code over 48h of context, only for missing hours and placeholders. `check_no_overlap` runs while planning and again just before the insert. `--apply` also checks that the live rows are unchanged after the insert.

**Backfill** (`history.py`, `backfill.py`): Open-Meteo archive and forecast weather plus CAMS air quality, passed through the same impute and engineer code. History has no `aqicn_*` columns and no `ow_temp`. In `raw_observations`, a row with `aqicn_aqi` or `ow_temp` filled is therefore a live observation. Use the raw table for this test, because imputation fills those columns in `weather_features`.

## Training, registry and forecast

- `training/data.py`:
  - adds `<metric>_lag_24h` by time shift, not by row count;
  - `feature_columns()` excludes month, day of week, and the `ow_*` and `aqicn_*` columns;
  - `time_split` is 80/20 with a 24h gap. Since Day 20 it calls `check_time_split`, which raises `TrainingDataError` on leakage or an empty part;
  - `load_training_data` (Day 20) drops placeholder hours (all 7 `<core>_imputed` true) and rows whose 24 h target is one, then runs `validate_training_frame` (columns, NaN/inf, UTC, sorted, unique, ≥ 1000 rows). Pass `return_report=True` to get the report;
  - `training_manifest(train, val, cols)` records rows, ranges, data SHA-256, library versions and seed 42 (`SEED`). Details: `docs/training_pipeline.md`.
- Models predict the **24h change**: forecast = current value + predicted change. `rain_prob` uses a classifier. `wind_dir` is predicted as sin and cos, then turned back into degrees.
- `select_best.py`: the best of Ridge and RF per metric is registered as `agentweather_<metric>`, but only if it beats the current champion when both are re-scored on the same validation data. The champion is always the newest version. `registry.py` has a Hopsworks backend and a local one.
  - Day 20 (rule unchanged):
    - candidates trained on a different number of features are skipped;
    - a champion missing features is named in the reason;
    - `verify_registration` reads back each new version (version and predictions);
    - every bundle stores `info["manifest"]`;
    - `--report PATH` writes the table (with "Beats naive" and "Verified") plus a `.json` copy.
  - Use `--dry-run --report <scratch path>` to avoid overwriting `docs/registry_decisions.md`.
- `retrain.py` (Day 21; details: `docs/retraining.md`) has five stages: gather → check → train → compare → record.
  - `check_eligibility` (a pure function): switch + fresh drift request (drift trigger only), 24 h run cooldown (an unknown history blocks), valid training data, readable champions, ≥ 168 genuine live hours after the champions' data (required for drift, advisory for manual).
  - It trains into `models/candidates/<run_id>/` (never `models/`) and compares with `select_best.run` (rule unchanged).
  - Records go to `logs/retrain_log.jsonl`; only `--register` uploads to the `retrain_log` table.
  - Use `--min-gain 0.001` when registering: RF retrains can differ from the champion by float noise.
- `forecast/forecast.py`, `run_forecast.py`: champion predictions, with a `naive_fallback` ("same as now") when a champion is missing, broken or not better than naive, or when an input is NaN. Rows go to `forecast_ledger`.
  - `run_forecast` writes without duplicate or age checks. The graph's `record_forecast` node is the safe writer, using `ledger.validate_ledger_rows`, `plan_ledger_write` and `existing_ledger_keys`. Do not run both for the same hour.
- `forecast/inference.py` (Day 24): the interface for the dashboard and any other consumer. `load_engine(source)` verifies the champions once; `engine.predict(features, now)` returns a `ForecastResult` and does not raise.
  - It reuses `load_champions`, `make_forecast` and `future_curve`. Do not put forecasting logic in the dashboard, and do not add training, registration or writes to this module (its test checks the imports).
  - Show the curve only when `result.usable`. Each metric has `status` (`ok`, `fallback`, `unavailable`) and `reason`.
  - The `snapshot` source (`models/registry_upload/`) holds the same files as the v1 champions but does not know the version.
- **The "next 24 hours" curve (Day 16):** always build it with `forecast.future_curve(features, champions, now)`, never with `make_forecast(n_origins=24)`.
  - Origins are chosen by time, (now − 24h, now], and only targets after now are kept.
  - It returns `(curve, status)`. Status `stale_data` means the newest row is more than 3 h old; `low_coverage` means fewer than 18 future hours.
  - `forecast.current_conditions` returns the newest non-imputed observation within 3 h, or `None`.
  - Details: `docs/forecast_correctness.md`.

## Dashboard

`dashboard/` (Days 25–27, plus the 2026-12-25 additions): `app.py` (frame, sidebar, caching, page choice) → `data.build_view(mode)` → `View` → `overview.render`, `forecast_page.render(view, colors)` or `monitor_page.render(view, colors, records)`.
- Forecasts come only from `InferenceEngine.predict`. Do not add forecasting, model loading or writes to the dashboard (its test checks this).
- Keep `data.py`, `explore.py`, `records.py`, `monitor.py`, `formatting.py`, `charts.py` and `components.py` free of Streamlit, so they can be tested. Page calculations belong in `explore.py` or `monitor.py`.
- Monitoring (Day 27): records come from `records.for_view(view)` (local `logs/`, plus the Hopsworks agent tables in live mode through `read_fg_if_exists` only, or invented demo records), filtered to `view.now`. Show only what was recorded; a missing value is "Not recorded". Never show `insufficient_data` as no drift (`monitor.drift_outcome`, `drift_verdict`), and keep a retraining request, a run, training and registration apart (`retrain_ladder`). The dashboard test forbids agent writers (`write_fg`, `save_*`, `run_graph`, `call_llm`, ...).
- `View.outcome` (replay only) holds what was observed after the chosen time. Never mix it into `View.observed` or give it to a model.
- Do not compare AQICN station readings with CAMS estimates: use `explore.same_source` and `aqi_sources`.
- Model errors come only from the model file (`evaluation` in the inference result). Show "Not recorded" when there are none.
- Never present demo, replayed, old or imputed values as current observations. `View.source` is what is really shown; `View.mode` is what the visitor chose.
- Live reads go through `data.with_deadline` (120 s): a Hopsworks login can hang for many minutes without a network.
- A new page is a module with `render(view, colors)` plus one line in `PAGES` (`app.py`).
- Pages since 2026-12-25: Overview, Forecast, Past forecasts, Data analysis, Monitoring. `history.py` and `eda.py` stay free of Streamlit like the other helpers.
- Past forecasts (`past_page.py`, `history.py`): reads `forecast_ledger` through `read_fg_if_exists` only (under `with_deadline`; no key or a failed read shows `describe_failure`, never records). `check_ledger` rejects bad times, horizons other than 24 h, unknown metrics, non-finite or out-of-range values and repeats. Always show three times: input data hour (origin), computed and saved (`created_at`), target hour. A run saved more than 3 h after its newest origin is a **"Retrospective historical forecast reconstruction"**, never an operational forecast. The bootstrap run (`bootstrap-202612060533`) covers 23 of 24 hours; the missing hour stays missing (never fill it). This page never replaces or relaxes the 3-hour freshness rule for the live forecast.
- Data analysis (`eda_page.py`, `eda.py`): shows the 16 committed figures in `docs/eda/` and `docs/eda_summary.md`, and states that the analysis covers six months (4,336 rows) and was not re-run on the two-year history.
- LIME (`monitor.lime_reasons`): reads the saved `docs/explain/lime_latest.csv` (one forecast, input hour 2026-12-04 06:00 UTC) and checks it; the dashboard never imports `lime` or `shap` and never computes explanations.
- `dashboard/test_doubles.py` holds invented values for tests only (run ids contain `TEST-ONLY`); `dashboard_test` checks that no non-test dashboard module imports it.
- Hosting (Day 28): `app.py` calls `hosting.apply_secrets(st.secrets)` before importing anything that reads settings. It copies only `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT` and `AGENTWEATHER_DASHBOARD_MODE`, and never overwrites a value already set (a local `.env` wins). Keep `hosting.py` free of Streamlit.
- A deployment has no `data/`, `logs/` or `models/` (git-ignored, never committed). Replay is offered only when the saved file exists (`data.available_modes`); live uses the Model Registry; Monitoring says there is no logs folder. A failed Hopsworks read shows only `data.describe_failure(error)` (key refused / no answer in time / not reachable), never the error text.
- Keep `dashboard/requirements.txt` to what the dashboard imports, pinned to `constraints.txt` (`ci_test` checks it; the CI job "Clean install of the dashboard requirements" installs it).

## Agents

The three agents still work as standalone scripts. Since Day 18 they also run as one LangGraph graph (details: `docs/agent_graph.md`):
- `state.py`: `AgentState` (TypedDict). `steps` and `errors` accumulate through `operator.add`.
- `graph.py`: the nodes `load_data → forecast → record_forecast → alert → plan_report → report → drift → finish`. They wrap the existing functions; do not duplicate agent logic in the graph.
  - `record_forecast` (Day 19) writes the newest origin's forecast (`make_forecast(n_origins=1)`, the same rows as `run_forecast`) through `ledger.plan_ledger_write`:
    - it rejects future or stale (> 3 h) origins, horizons other than 24 h, unknown metrics, non-finite values and repeats within the batch;
    - it skips every `(origin_key, metric)` already in the ledger;
    - it writes nothing when the existing keys cannot be read (offline or on an error).
    - Naive fallbacks are recorded, labelled. Model drift ignores them and invalid rows. `--no-ledger` disables the node.
  - `finish` logs `run_finished` with the steps, errors, curve status and (Day 27) `dry_run`.
  - Routing: a curve with status `stale_data` or `low_coverage` (or a failed forecast) skips alert and report and goes to drift. A failed alert skips the report.
  - `guarded()` turns a node exception into `state["errors"]` plus a `node_failed` decision.
  - One `AgentLogger` is flushed once in `finish`.
  - All I/O goes through the `Services` dataclass; tests pass fakes. `run_graph(...)` defaults to `dry_run=True`.
- `drift_agent.run_drift_checks(features, champions, now, logger, offline, dry_run)` holds the drift logic. `drift_agent.main` and the graph both call it.

- `llm.py`: Groq chat API through `requests`. It retries timeouts, 429 and 5xx errors and never raises: callers get `ok=False` and must use their fallback.
- `logs.py`: one `AgentLogger` per run. Its `flush()` uploads each log table once per run and appends a local copy to `logs/*.jsonl`.
- `alert_agent.py` + `alert_rules.py`: `curve_usable(status, logger, agent)` logs the curve decision; when it returns False, the agent publishes nothing. Fixed rules decide the hazards. The LLM only writes the wording. Text is rejected if it contains numbers that are not in the facts, and a template is used instead.
- `report_agent.py`: writes a news-style report, with the same validation and template fallback.
- `drift_agent.py` (reliability rules from Day 17; details in `docs/drift_monitoring.md`):
  - PSI data drift against same-season training data;
  - model drift as the ratio of recent RMSE to validation RMSE, using ledger forecasts that have actual values;
  - windows are clock time, (now − 168 h, now], never `tail(168)`;
  - only **genuine live hours** count: `raw_observations` has `aqicn_aqi` or `ow_temp`, and the metric is not imputed. A feature needs ≥ 72 such hours;
  - model drift skips `naive_fallback`, `bootstrap-*` runs and retro-computed rows (`created_at − origin_time` > 3 h). A metric needs ≥ 24 resolved forecasts from ≥ 12 origin hours;
  - AQI data drift is alert-only (AQICN vs CAMS). There is no retrain request when earlier requests cannot be read (the cooldown is unknown);
  - when no check had enough data the reason is "drift not assessed: not enough data", never "no drift" (Day 27; `assessed` / `not_assessed` counts in the outcome);
  - `save_drift_log` keeps `logs/drift_log.jsonl`, uploads with `wait=True`, and logs `drift_log_upload_failed` with the error. The column is `feature_name`;
  - writes `retrain=true/false` to `GITHUB_OUTPUT` and `drift_report.md`. It never trains or registers models.

## Hopsworks conventions

- `raw_observations` and `weather_features`:
  - `VERSION = 2`;
  - primary key `["city", "ts_key"]`, where `ts_key` is hours since the epoch;
  - event time `timestamp`;
  - offline only.
- `forecast_ledger` v1 has primary key `["city", "origin_key", "metric"]`.
- Agent feature groups (v1, created on first insert through `agents/storage.py`): `alerts`, `weather_reports`, `drift_log`, `agent_call_log`, `agent_failure_log`, `agent_decision_log`, and `retrain_log` (Day 21; only a `retrain --register` run writes it; it does not exist yet).
- Use `time_travel_format="HUDI"`. Direct DELTA writes from a local machine fail ("RPC listener disconnected"). HUDI writes go through a Hopsworks cloud job, so inserts are slow.
- **Inserts upsert on the primary key**: an insert overwrites any existing row with the same key.
- Reading a whole table is slow (minutes for about 17.5k rows). Use `feature_store.read_window(name, start, end, columns)` or `existing_hours(...)`.
  - They filter on the Hopsworks side, read through `get_feature_group` (never creates a group), and retry 3 times.
  - The first query of a session can take about 30 s and may fail with "Deadline Exceeded" (cold start). Later queries take 2–3 s.
  - `targets.load_features(hours=N)` reads only the last N hours, and `start=T` reads from T. The default still reads everything, for training.
  - `training/data.load_features_incremental` (Day 22, `graph --incremental`): `data/features_cache.csv` + `.meta.json`; re-reads only from (newest cached hour − 72 h), with a full read when there is no cache or after 7 days.
- `write_raw` and `write_features` take `wait=True` to block until the Hopsworks insert job finishes.
- `hopsworks_client.get_project()` caches one login per process. Get the feature store through it rather than calling `hopsworks.login` again.
- Raw history stays un-imputed and is re-imputed on every run, so changes to imputation apply going forward without rewriting stored raw data.
