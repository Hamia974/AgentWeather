# AgentWeather

**An agentic weather and air-quality forecasting system for Lahore, Pakistan.**

AgentWeather collects hourly weather and air-quality observations from three public sources and stores engineered features in the Hopsworks Feature Store. It forecasts eight outputs 24 hours ahead with registered machine-learning models. Three AI agents, orchestrated with LangGraph, turn the forecasts into alerts, written weather reports and drift checks. A read-only Streamlit dashboard shows the data, the forecasts and the behaviour of the agents and models.

It was built as a 30-day Data Science Shine Internship project.

> 📄 **Project report:** [docs/report.md](docs/report.md) is the formal project report. It covers the data sources, preprocessing, models and evaluation, agents, drift monitoring, automation, dashboard, testing, issues and fixes, and limitations.

**Live dashboard:** <https://agentweather-yvse6i9hmynqopewomxv6j.streamlit.app/> (Streamlit Community Cloud; access is by the owner's invitation)

> **Current status (December 2026).** The full system is implemented and tested. Since 13 December 2026, however, **new data can no longer be saved**: an internal error in the Hopsworks platform's Hudi storage layer rejects inserts (see [Known limitations](#known-limitations)). The deployed dashboard therefore shows the last stored observations, from 13 December 2026, and deliberately **hides the forecast**, because forecasting from week-old inputs would be misleading. Automated hourly collection is switched off until Hopsworks resolves the issue. The forecasting code itself works: replay mode and the offline tests produce complete 24-hour forecasts from the registered models.

---

## Contents

1. [What it forecasts](#what-it-forecasts)
2. [Features](#features)
3. [System architecture](#system-architecture)
4. [End-to-end workflow](#end-to-end-workflow)
5. [Data pipeline](#data-pipeline)
6. [Models and evaluation](#models-and-evaluation)
7. [Multi-agent system](#multi-agent-system)
8. [Dashboard](#dashboard)
9. [Technology stack](#technology-stack)
10. [Repository layout](#repository-layout)
11. [Setup](#setup)
12. [Running the project](#running-the-project)
13. [Testing](#testing)
14. [Deployment](#deployment)
15. [Known limitations](#known-limitations)
16. [Future improvements](#future-improvements)
17. [Documentation index](#documentation-index)
18. [References and acknowledgements](#references-and-acknowledgements)

---

## What it forecasts

Eight outputs for Lahore, each 24 hours ahead:

| Output | Unit | Notes |
|---|---|---|
| `aqi` | US AQI (0–500) | air quality index |
| `temp` | °C | air temperature |
| `humidity` | % | relative humidity |
| `precip` | mm/h | precipitation |
| `rain_prob` | probability (shown as %) | chance of rain above 0.1 mm/h; a classifier |
| `uv_index` | index | UV index |
| `wind_speed` | m/s | |
| `wind_dir` | degrees | predicted as sine and cosine, then converted back to degrees |

---

## Features

- **Hourly feature pipeline.** Fetches from OpenWeather, AQICN and Open-Meteo, fuses the sources by priority, fills gaps, engineers features and saves them to Hopsworks.
- **Two-year historical backfill** from the Open-Meteo archive and CAMS air-quality reanalysis: about 17,500 hourly rows from December 2024 onwards.
- **Gap recovery.** Detects missing hours and plans their recovery. It never overwrites an existing observation and runs as a dry run by default.
- **Five model families compared:** naive baseline, Ridge regression, Random Forest, SARIMAX and an LSTM.
- **Model Registry.** The best model per output is registered in Hopsworks, and only if it beats the current champion on the same validation data.
- **Reusable inference layer.** Verifies the champion models once and returns structured results that never raise. If a model cannot be used, it falls back to a clearly labelled "same as the day before" forecast.
- **Explainable AI.** SHAP for global feature importance and LIME for explaining individual forecasts.
- **Three agents orchestrated with LangGraph:**
  - **Alert Agent:** rule-based hazards, worded by an LLM;
  - **Weather Report Agent:** news-style reports;
  - **Drift Agent:** data drift and model drift.
- **Controlled retraining.** Eligibility checks, candidate training in an isolated folder, comparison with the champions and an audit log. Disabled by default.
- **Automation.** An hourly GitHub Actions workflow (inactive until enabled) and a separate CI workflow for every push.
- **Streamlit dashboard.** Overview, Forecast and Monitoring pages, with live, replay and demo modes, deployed on Streamlit Community Cloud. Added on 25 December 2026 and deployed and verified by the owner in the hosted app on 26 December 2026: a Past forecasts page (a retrospective historical forecast reconstruction from the Forecast Ledger), a Data analysis page (the 16 EDA figures) and the saved LIME explanation next to SHAP.

---

## System architecture

```mermaid
flowchart LR
    subgraph Sources["External data sources"]
        OW["OpenWeather<br/>weather + air pollution"]
        AQ["AQICN<br/>station AQI"]
        OM["Open-Meteo<br/>UV, archive, CAMS air quality"]
    end

    subgraph Pipeline["Feature pipeline (src/features)"]
        F["fetch_data<br/>fetch"] --> FU["fuse<br/>source priority"] --> IM["impute<br/>72 h history"] --> EN["engineer<br/>calendar, rolling, diffs"]
        GF["fill_gaps<br/>gap recovery"]
    end

    subgraph HW["Hopsworks"]
        FS[("Feature Store<br/>raw_observations v2<br/>weather_features v2")]
        MR[("Model Registry<br/>8 champions")]
        LT[("Agent tables<br/>forecast_ledger, alerts,<br/>weather_reports, drift_log,<br/>agent logs")]
    end

    subgraph ML["Training (src/training, offline)"]
        TR["train_classical<br/>Ridge, Random Forest"] --> SB["select_best<br/>champion vs candidate"]
        RT["retrain<br/>controlled, disabled"]
    end

    subgraph Agents["LangGraph agents (src/agents)"]
        INF["Inference layer<br/>src/forecast/inference.py"]
        G["graph.py<br/>forecast → ledger → alert →<br/>report → drift"]
        LLM["Groq LLM<br/>wording only"]
    end

    DB["Streamlit dashboard<br/>read only"]

    OW & AQ & OM --> F
    OM --> GF
    EN -->|insert| FS
    GF -->|insert missing hours only| FS
    FS --> TR
    SB -->|register| MR
    FS --> G
    MR --> INF --> G
    G <--> LLM
    G -->|write| LT
    G -. drift request .-> RT
    FS --> DB
    MR --> DB
    LT --> DB
```

The dashboard and the inference layer only read. Writes happen in three places:
- the feature pipeline and gap recovery (feature groups);
- model registration (registry);
- the agent graph (ledger, alerts, reports and logs).

Every write is gated behind an explicit mode or command-line option.

---

## End-to-end workflow

One hourly cycle, as run by `src/workflow/hourly.py` in the GitHub Actions workflow `hourly_pipeline.yml`:

```mermaid
flowchart TD
    T["Schedule: minute 7 of every hour<br/>(runs only if AGENTWEATHER_MODE is set)"] --> P["preflight<br/>check required settings"]
    P --> FG["fill_gaps<br/>recover missing hours"]
    FG --> C["collect<br/>run_pipeline --wait --keep-existing --require-live"]
    C --> A["agents<br/>graph --incremental"]
    A --> R{"Drift Agent<br/>requested retraining?"}
    R -->|yes| RP["retrain_plan<br/>eligibility check only"]
    R -->|no| E["summary + logs"]
    RP --> E

    subgraph Graph["agents stage: the LangGraph graph"]
        L["load_data"] --> FC["forecast"] --> RF["record_forecast<br/>forecast ledger"]
        RF -->|curve usable| AL["alert"]
        RF -->|stale data / low coverage| D["drift"]
        AL --> PR["plan_report"]
        PR -->|report needed| RE["report"] --> D
        PR -->|not needed| D
        D --> FI["finish<br/>logs once per run"]
    end
    A -.-> L
```

- **Modes.** `off` (nothing runs), `dry-run` (no writes), `collect` (data only) and `live` (data plus agent outputs).
- **Retries.** Only temporary errors are retried, and the live agent graph is never retried.
- **Freshness rule.** A forecast is made only when the newest observation is less than 3 hours old. Otherwise alert and report are skipped and only the drift check runs.
- **Graph diagram.** The diagram above matches `src/agents/graph.py`. Run `python -m src.agents.graph --mermaid` to print the graph's own diagram.

---

## Data pipeline

1. **Fetch** (`fetch_data.py`):
   - OpenWeather weather and air pollution (`ow_*`);
   - AQICN station data (`aqicn_*`);
   - Open-Meteo UV index.

   A failed source leaves its fields empty and never stops the run.
2. **Fuse** (`fuse.py`):
   - each of the seven observed core metrics is taken from the first source that has a value;
   - AQI falls back to a US EPA conversion of OpenWeather PM2.5;
   - all raw source columns are kept as extra features.
3. **Schema** (`schema.py`). Every insert has exactly the same columns, as Hopsworks requires.
4. **Impute** (`impute.py`). The last 72 hours are read back and the series is made strictly hourly. Each gap is flagged, then filled:
   - precipitation gaps become 0;
   - wind direction is carried forward;
   - other metrics are interpolated over at most 6 hours.

   Raw history stays un-imputed in storage.
5. **Engineer** (`engineer.py`):
   - calendar features;
   - sine and cosine of the hour and of the wind direction;
   - 3 h and 24 h rolling means;
   - 1 h and 3 h differences;
   - a rain flag.

   Training adds a 24-hour lag of each metric (`training/data.py`).
6. **Save** (`feature_store.py`):
   - the raw row goes to `raw_observations`;
   - engineered rows go to `weather_features`, including any of the last 48 hours that are missing there;
   - primary key `(city, ts_key)`, event time `timestamp`.

**Backfill and recovery.** History comes from the Open-Meteo archive and CAMS (`history.py`, `backfill.py`) and passes through the same impute and engineer code. `fill_gaps.py` plans rows only for hours that do not exist yet. It checks for overlap twice and verifies after inserting that the live rows are unchanged.

Details: [CLAUDE.md](CLAUDE.md) (architecture notes), [docs/backfill_report.md](docs/backfill_report.md), [docs/data_recovery_verification.md](docs/data_recovery_verification.md), [docs/eda_summary.md](docs/eda_summary.md).

---

## Models and evaluation

**Approach.**
- Models predict the **24-hour change**, and the forecast is the current value plus the predicted change. The baseline is the naive forecast "same as the day before".
- Data split: training rows 2024-12-05 to 2026-07-09, validation rows 2026-07-10 to 2026-12-03, with a 24-hour gap between them to prevent leakage.
- The registered models use **41 input features**.

Two evaluations were made on **different validation sets**, so their numbers are not directly interchangeable.

### 1. Registry evaluation: Ridge and Random Forest

These are the 3,496 hourly validation rows used to select and register the champions ([docs/training_results.md](docs/training_results.md), [docs/registry_decisions.md](docs/registry_decisions.md)).

| Output | Champion | RMSE | Naive RMSE | Improvement over naive |
|---|---|---|---|---|
| aqi | Ridge | 25.03 US AQI | 26.54 | 5.7% |
| temp | Ridge | 1.44 °C | 1.52 | 4.9% |
| humidity | Ridge | 6.97 % | 7.29 | 4.5% |
| precip | Random Forest | 0.72 mm/h | 0.98 | 26.7% |
| rain_prob | Ridge (classifier, AUC 0.805) | 0.246 | 0.328 | 25.1% |
| uv_index | Random Forest | 0.517 | 0.552 | 6.2% |
| wind_speed | Ridge | 0.75 m/s | 0.93 | 19.6% |
| wind_dir | Ridge | 70.4° | 76.1° | 7.4% |

All 8 champions beat the naive baseline. They were registered as version 1 in the Hopsworks Model Registry on 4 December 2026. An independent re-scoring of the saved models during the final audit reproduced these RMSE values to within about 1% ([docs/final_submission_audit.md](docs/final_submission_audit.md)).

### 2. Five-family model comparison

This comparison scored all five families on the **same 1,166 forecast origins** in the validation period ([docs/model_comparison.md](docs/model_comparison.md)):
- Ridge had the lowest RMSE for 6 of the 8 outputs;
- Random Forest for precipitation;
- SARIMAX for the UV index (RMSE 0.476 against Random Forest's 0.494);
- the LSTM (57,481 parameters) was best for none.

**Why the UV champion is Random Forest even though SARIMAX scored best.** Champion selection (`select_best.py`) deliberately chooses only between Ridge and Random Forest. As recorded on Day 10, SARIMAX and the LSTM were kept as comparison models and not registered for two reasons:
- they cannot run cheaply in the hourly job: SARIMAX fits one time-series model per output, and the LSTM needs PyTorch and a 48-hour input sequence;
- they won only 1 and 0 of the 8 outputs.

Ridge and Random Forest also share one feature set, one inference path and the SHAP/LIME explanations. The registered UV model is therefore the best *eligible* model, with RMSE 0.494 on the comparison set against SARIMAX's 0.476. It is not the best model in the comparison.

**Interpretation.** The gains over the naive baseline are modest (5–7%) for AQI, temperature, humidity, UV and wind direction, which change slowly and are already well predicted by "same as yesterday". They are larger (20–27%) for precipitation, rain probability and wind speed.

**Explainability.** SHAP and LIME results for every champion are in [docs/explain/](docs/explain/). For AQI, for example, the current AQI and its 3-hour and 24-hour averages carry the largest share of the effect.

---

## Multi-agent system

The agents are coordinated as one LangGraph state graph (`src/agents/graph.py`, details in [docs/agent_graph.md](docs/agent_graph.md)). Every node wraps an existing agent function, and all input and output goes through a `Services` object, so the tests can replace it.

| Agent / node | Responsibility | Safeguards |
|---|---|---|
| `forecast` | 24-hour forecast curve from the inference layer | uses only data under 3 h old; future hours only |
| `record_forecast` | writes the newest forecast to the Forecast Ledger | rejects stale, future, invalid and duplicate rows; writes nothing if existing keys cannot be read |
| **Alert Agent** | detects hazards (AQI, heat, cold, UV, wind, heavy rain, fog, humid heat) on the worst hour of the next 24 h | fixed rules decide the hazards; the LLM only writes the wording; text containing numbers not in the facts is rejected and replaced by a template |
| `plan_report` / **Weather Report Agent** | decides whether a report is needed, then writes a news-style report | same number check and template fallback |
| **Drift Agent** | data drift (Population Stability Index against same-season training data) and model drift (recent error relative to validation error, using resolved ledger forecasts) | counts only genuinely observed live hours; needs at least 72 live hours or 24 resolved forecasts; reports "not assessed" instead of "no drift" when data is insufficient |
| `finish` | writes decision, call and failure logs once per run | |
| Retraining controller (`src/training/retrain.py`) | trains candidates into an isolated folder and compares them with the champions | needs a switch (`RETRAIN_ENABLED`), a 24 h cooldown, valid data and enough new live hours; registration needs an explicit option |

The LLM is Groq's `openai/gpt-oss-20b`. Calls retry on timeouts and server errors and never stop the graph: every LLM output has a deterministic template fallback.

---

## Dashboard

A read-only Streamlit app (`dashboard/`, details in [docs/dashboard.md](docs/dashboard.md)). It has five pages. The original three (Days 25–28):
- **Overview:** current or last known conditions, data freshness and coverage, and hourly charts for all eight outputs.
- **Forecast:** one output in detail: the timeline, a comparison with the day before, AQI and UV categories with health advice, and the facts of the model behind the forecast.
- **Monitoring:** agent runs and their steps, alerts and reports, drift checks, models (stored errors and SHAP), retraining and the hourly pipeline.

Added on 25 December 2026 (commit `70eb69d`; GitHub CI run 9 passed all four jobs) and **deployed**. The owner verified all three additions in the hosted app on 26 December 2026 (details: [docs/report.md](docs/report.md), Section 17.3):
- **Past forecasts:** the forecast rows stored in the Forecast Ledger, read from Hopsworks (read only; without a working Hopsworks read the page shows no records). Each run shows three different times: the input data hours, when it was computed and saved, and the target hours.
  - The main run, `bootstrap-202612060533`, is a **retrospective historical forecast reconstruction**, not an operational forecast. Its input data hours are 3 Dec 2026 08:00 to 4 Dec 2026 06:00 UTC, but it was computed on 6 Dec 2026 05:35 UTC, about 48 hours after its newest input hour, with the saved Ridge and Random Forest v1 models. It covers 23 of the 24 target hours; the target hour 4 Dec 2026 07:00 UTC is missing and stays missing.
  - These results demonstrate reproducible historical model inference (recomputing them with the saved models gives the same values), not live forecast availability or real-time operational forecasting.
  - The second run (6 Dec 2026 05:00 UTC input) has one hour, and all its values are labelled fallbacks ("same as the day before").
- **Data analysis:** the 16 EDA figures with captions. The analysis covers six months (4,336 rows, 6 June to 3 December 2026) and was not re-run on the two-year history; the page says so.
- **Monitoring, models:** next to SHAP, the single saved LIME explanation for one forecast (input data hour 4 Dec 2026 06:00 UTC, target 5 Dec 2026 06:00 UTC). It is read from `docs/explain/lime_latest.csv`; the dashboard does not generate LIME explanations live, and the hosted app needs neither `lime` nor `shap`.

It has three data modes:

| Mode | Data | Where |
|---|---|---|
| **Live (Hopsworks)** | last 96 hours of features, Model Registry champions, Hopsworks agent tables | hosted and local |
| **Saved data (replay)** | local feature cache, viewed at a chosen past hour | local only |
| **Demo data** | invented numbers, always labelled as such | hosted and local |

The dashboard never presents demo, replayed, old or imputed values as current observations. It names the reason when live data is unavailable, and it hides forecasts from stale data (inputs more than 3 hours old). The Past forecasts page does not change this: it shows stored historical rows, clearly labelled, never a current forecast.

### Screenshots

All screenshots are genuine captures of the dashboard at commit `a04ba52`, taken on 20 December 2026. They predate the Past forecasts and Data analysis pages and the LIME section; no screenshots of those have been added yet:
- **Live mode:** the deployed configuration (the dashboard packages only; no local data, logs or models), reading Hopsworks.
- **Replay mode:** a local run.

| | |
|---|---|
| ![Overview, live mode](docs/screenshots/01_overview_live_desktop.png) **Overview, live.** The last stored observation (13 Dec 2026), "data is old", forecast hidden. | ![Forecast page, live mode](docs/screenshots/02_forecast_live_desktop.png) **Forecast, live.** Observed AQI and the champion model's stored facts. |
| ![Overview, replay mode](docs/screenshots/07_overview_replay_desktop.png) **Overview, replay** at 13 Dec 2026 13:00: a complete 24-hour forecast from the 8 trained models. | ![Forecast page, replay mode](docs/screenshots/08_forecast_replay_desktop.png) **Forecast, replay (dark theme).** AQI forecast with health categories. |
| ![Monitoring, live mode](docs/screenshots/03_monitoring_live_desktop.png) **Monitoring, live.** Agent runs recorded in Hopsworks. | ![Monitoring drift tab](docs/screenshots/04_monitoring_drift_live.png) **Monitoring, drift.** Checks reported as "not assessed: not enough data". |
| ![Monitoring models tab](docs/screenshots/05_monitoring_models_live.png) **Monitoring, models.** Stored errors, improvement over the baseline, SHAP. | ![Overview on a phone](docs/screenshots/06_overview_live_phone.png) **Phone layout** (390 px, dark theme). |

---

## Technology stack

| Area | Technology |
|---|---|
| Language | Python 3.12 (all versions pinned in `constraints.txt`) |
| Data sources | OpenWeather API, AQICN (World Air Quality Index) API, Open-Meteo APIs (forecast, archive, air quality / CAMS) |
| Feature store and model registry | Hopsworks 5.2.3 (offline HUDI feature groups, Model Registry) |
| Data processing | pandas, NumPy, SciPy |
| Machine learning | scikit-learn 1.9.1 (Ridge, Random Forest), statsmodels (SARIMAX), PyTorch (LSTM) |
| Explainability | SHAP, LIME |
| Agents and LLM | LangGraph, Groq API (`openai/gpt-oss-20b`) |
| Automation | GitHub Actions (CI; hourly pipeline) |
| Dashboard and hosting | Streamlit 1.68, Altair, Streamlit Community Cloud |

---

## Repository layout

```
AgentWeather/
├── src/
│   ├── features/     fetch, fuse, impute, engineer, schema, feature store, backfill, gap recovery
│   ├── eda/          exploratory data analysis (figures in docs/eda/)
│   ├── training/     data preparation, model training, scoring, registry, champion selection, retraining
│   ├── forecast/     forecasting, Forecast Ledger, reusable inference layer
│   ├── explain/      SHAP and LIME
│   ├── agents/       Alert, Report and Drift agents, LangGraph graph, LLM client, logging, storage
│   ├── workflow/     hourly runner used by GitHub Actions
│   ├── ci/           offline test runner and network guard
│   └── utils/        configuration and Hopsworks login
├── dashboard/        Streamlit app (app.py), page modules, data access, deployment requirements
├── docs/             design notes, results, progress log, screenshots, final audit
├── .github/workflows/ ci.yml (every push), hourly_pipeline.yml (inactive until enabled)
├── .streamlit/       theme settings; secrets template (names only)
├── requirements.txt, requirements-hourly.txt, requirements-ci.txt, constraints.txt
└── CLAUDE.md         architecture notes and working rules
```

`data/`, `models/` and `logs/` are generated locally and are not part of the repository.

---

## Setup

Requirements: Python **3.12** (the `hopsworks` package has no wheels for 3.13) and Git.

```bash
git clone https://github.com/Hamia974/AgentWeather.git
cd AgentWeather
python -m venv .venv
.venv\Scripts\activate             # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt -c constraints.txt
```

**API keys.** Copy `.env.example` to `.env` and fill in your own keys. Never commit `.env`.

| Variable | Needed for |
|---|---|
| `HOPSWORKS_API_KEY` | feature store and registry (reads and writes) |
| `OPENWEATHER_API_KEY`, `AQICN_API_KEY` | live data collection |
| `GROQ_API_KEY` | LLM wording of alerts and reports (templates are used without it) |
| `HOPSWORKS_PROJECT`, `GROQ_MODEL`, `ALERT_WEBHOOK_URL` | optional |

The offline tests and the dashboard's demo mode need no keys. Run every command from the repository root with `python -m ...`.

---

## Running the project

Commands that only read or work offline:

```bash
python -m src.ci.run_tests                         # all offline tests (no network, no keys)
streamlit run dashboard/app.py                     # dashboard (replay, live or demo)
python -m src.forecast.inference --offline --models snapshot --as-of 2026-12-13T08:00
                                                   # replayed 24 h forecast from saved data and models
python -m src.agents.graph --dry-run --no-llm --offline --local
                                                   # full agent graph; nothing goes to Hopsworks
                                                   # (a local copy of the decisions is added to logs/)
python -m src.agents.graph --mermaid               # print the agent graph diagram
python -m src.explain.explain --offline            # SHAP and LIME figures
python -m src.features.fetch_data                  # fetch current data, no writes
python -m src.features.fill_gaps                   # find missing hours (dry run)
python -m src.training.retrain                     # retraining plan only
```

**Commands that write to Hopsworks.** Use them only on your own project, and only when writes work:
- `python -m src.features.run_pipeline`;
- `python -m src.features.fill_gaps --apply`;
- `python -m src.training.select_best` without `--dry-run`;
- the agents without `--dry-run`.

`--offline` options use `data/features_cache.csv` and `--models snapshot` / `--local` use `models/`; both folders are created by the training and data commands and are not in the repository. See [CLAUDE.md](CLAUDE.md) for all options.

### Demonstration checklist

1. Open the hosted dashboard in **Live** mode. Point out the "data is old" notice and the hidden forecast, which is the freshness safeguard at work.
2. Open the **Monitoring** page and show the real agent runs, the drift checks reported as "not assessed" and the eight registered models.
3. Locally, choose **Saved data (replay)**, for example 13 December 2026 at 13:00 Pakistan time, to show a complete 24-hour forecast from the trained models.
4. Run `python -m src.forecast.inference --offline --models snapshot --as-of 2026-12-13T08:00` to show the inference layer forecasting all eight outputs with the trained models.
5. Run `python -m src.agents.graph --dry-run --no-llm --offline --local` to show the agent graph routing around stale data (forecast → ledger → drift), with nothing written to Hopsworks.
6. Run `python -m src.ci.run_tests` to show the offline test suite.

---

## Testing

The tests are print-and-assert scripts (`*_test.py`) run by `python -m src.ci.run_tests`. The runner blocks network access, empties API keys and runs each module in its own process. Hopsworks and the LLM are replaced by test doubles.

| Area | Test modules |
|---|---|
| Features | `pipeline_test`, `targets_test`, `fill_gaps_test`, `fetch_test`, `feature_store_test` |
| Training and registry | `training_test`, `lstm_test`, `registry_test`, `retrain_test`, `inference_test` |
| Forecast and explainability | `forecast_test`, `inference_layer_test`, `explain_test` |
| Agents | `alert_test`, `report_test`, `drift_test`, `graph_test` |
| Workflow and CI | `hourly_test`, `process_test`, `ci_test` |
| Dashboard | `dashboard_test`, `forecast_page_test`, `monitor_page_test`, `hosting_test` |

**Results.**
- **24 of 24 modules passed** on 20 December 2026, in the project folder and, on 18 December, in a fresh clone without local data, models or keys.
- A clean install of `dashboard/requirements.txt` was also verified.
- On every push, the CI workflow (`.github/workflows/ci.yml`) compiles and lints the code, runs all tests after a clean install, and checks clean installs of the hourly and dashboard requirements.

Testing summary: [docs/final_submission_audit.md](docs/final_submission_audit.md); CI details: [docs/ci_cd.md](docs/ci_cd.md).

---

## Deployment

The dashboard runs on **Streamlit Community Cloud** from the `main` branch:
- main file `dashboard/app.py`;
- Python 3.12;
- packages from `dashboard/requirements.txt`;
- a Hopsworks API key in the platform's secrets store.

Only three settings are read from the secrets store (`dashboard/hosting.py`). No key is in the repository.

Hosted URL: <https://agentweather-yvse6i9hmynqopewomxv6j.streamlit.app/>. The owner checked it on 20 December 2026: all pages load, live mode reads Hopsworks, and the forecast is hidden because the data is old. On 26 December 2026 the owner checked the three additions there: the Past forecasts page reads the Forecast Ledger (read only) and shows the retrospective bootstrap reconstruction with its 23 of 24 hours and the missing target hour; the Data analysis page shows all 16 figures with the six-month limitation; and the Monitoring page shows the saved LIME explanation below SHAP. The live forecast is still hidden, because it needs observations less than 3 hours old.

Step-by-step guide, data availability per mode and troubleshooting: [docs/deployment.md](docs/deployment.md).

---

## Known limitations

**Hopsworks write failure (external, unresolved).**
- Since 13 December 2026, inserts into the `raw_observations` feature group fail inside the Hopsworks platform's Hudi job: `HoodieUpsertException` caused by `ArrayIndexOutOfBoundsException: Index 9 out of bounds for length 7` in Hudi's internal `column_stats` metadata.
- The schema had not changed, and an insert a few minutes earlier had succeeded. The evidence therefore points to the platform's metadata, not to the project's data. Hopsworks support has been contacted.
- No repair was attempted, because changing feature group versions or storage settings could damage production data.

**What works:**
- all Hopsworks reads (features, models, agent tables);
- API fetching;
- training and evaluation;
- explanations;
- the inference layer;
- agent dry runs;
- the deployed dashboard;
- the test suite.

**What is blocked:**
- saving new observations, and therefore automated hourly collection;
- live forecasts, new alerts and reports;
- drift assessment, which needs 72 hours of new live data;
- drift-triggered retraining.

**Why the live forecast is hidden.**
- The newest stored observation is from 13 December 2026. The system forecasts only from data under 3 hours old, so the dashboard and the agents decline to forecast.
- This is the intended safeguard, not a missing feature: the same code produces complete forecasts in replay mode, and the registered models beat the naive baseline on validation data.
- Before the failure, live runs produced forecasts, alerts, reports and drift checks (3–13 December 2026). The Forecast Ledger, however, holds only two runs, both saved on 6 December: the retrospective bootstrap reconstruction and one live-time run with one hour of fallback values (see [Dashboard](#dashboard)).

**Other limitations:**
- AQI comes from two sources that measure differently: AQICN station readings for live hours, and CAMS model estimates for the backfill and recovered hours. The dashboard labels the source and never compares the two directly, and AQI data drift only raises an alert.
- Gains over the naive baseline are modest for slowly changing outputs.
- The exploratory analysis covers June to December 2026, not the full two-year history used for training.
- No complete live 24-hour forecast is available: the live forecast stays hidden while observations are stale. The only stored 24-hour forecast set is the retrospective bootstrap reconstruction (23 of 24 hours), and the only live-time run has one hour of fallback values.
- LIME is one saved explanation for one historical forecast, and SHAP is a saved global summary; neither is computed for the hour on screen.
- The Past forecasts page depends on a working Hopsworks read. When Hopsworks does not answer, it names the reason and shows no records; there is no offline copy.
- The live retraining and registration path is implemented and tested offline but has never run against production. It is disabled by design.
- The hosted app is shared by invitation, and Streamlit Community Cloud apps sleep when unused, so the first visit can be slow.

---

## Future improvements

- Resume hourly collection once Hopsworks fixes the write problem. Then verify one full live cycle (collection, agents, ledger) and let drift monitoring accumulate data.
- Evaluate forecasts against live station readings over several weeks, using the Forecast Ledger.
- Revisit the champion candidates: SARIMAX for UV, and gradient-boosted trees in general.
- Use more AQI stations, and calibrate CAMS estimates against AQICN readings.
- Run the EDA over the full two-year history.
- Add notifications (for example a webhook or e-mail) for new severe alerts.

---

## Documentation index

| Document | Content |
|---|---|
| [docs/report.md](docs/report.md) | **formal project report** |
| [docs/progress.md](docs/progress.md) | master roadmap (30 days) and daily log with test results |
| [docs/final_submission_audit.md](docs/final_submission_audit.md) | final audit: feature status, evidence, limitations, verdict |
| [CLAUDE.md](CLAUDE.md) | architecture notes, commands and working rules |
| [docs/model_comparison.md](docs/model_comparison.md), [docs/training_results.md](docs/training_results.md), [docs/registry_decisions.md](docs/registry_decisions.md), [docs/training_pipeline.md](docs/training_pipeline.md) | model development and evaluation |
| [docs/eda_summary.md](docs/eda_summary.md), [docs/eda/](docs/eda/) | exploratory data analysis |
| [docs/explain/](docs/explain/) | SHAP and LIME results |
| [docs/agent_graph.md](docs/agent_graph.md), [docs/drift_monitoring.md](docs/drift_monitoring.md), [docs/retraining.md](docs/retraining.md) | agents, drift monitoring, retraining |
| [docs/forecast_correctness.md](docs/forecast_correctness.md), [docs/inference.md](docs/inference.md) | forecasting rules and inference layer |
| [docs/hourly_workflow.md](docs/hourly_workflow.md), [docs/ci_cd.md](docs/ci_cd.md) | automation and CI |
| [docs/dashboard.md](docs/dashboard.md), [docs/deployment.md](docs/deployment.md), [docs/screenshots/](docs/screenshots/) | dashboard and deployment |
| [docs/backfill_report.md](docs/backfill_report.md), [docs/data_recovery_verification.md](docs/data_recovery_verification.md), [docs/gap_recovery_report.md](docs/gap_recovery_report.md) | data backfill and recovery |

---

## References and acknowledgements

### Data sources

- **Open-Meteo.** Weather forecast, historical weather (archive) and air-quality APIs. *Weather data by [Open-Meteo.com](https://open-meteo.com/)*, licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Data were retrieved through the API and processed (imputed, aggregated and transformed into features); no endorsement by Open-Meteo is implied.
  - Zippenfenig, P. (2023). *Open-Meteo.com Weather API*. Zenodo. https://doi.org/10.5281/zenodo.7970649
- **Copernicus Atmosphere Monitoring Service (CAMS).** The air-quality estimates (PM2.5, PM10, US AQI) used for the backfill and recovered hours come from CAMS through the Open-Meteo Air Quality API. *Contains modified Copernicus Atmosphere Monitoring Service information 2024–2026.* Neither the European Commission nor ECMWF is responsible for any use of this information.
- **World Air Quality Index (WAQI / AQICN).** Live station AQI for Lahore from the [World Air Quality Index Project](https://aqicn.org/), used under its API terms. Station data originate from the respective monitoring agencies.
- **OpenWeather.** Current weather and air-pollution data from the [OpenWeather API](https://openweathermap.org/api), used under OpenWeather's terms of service.
- **US AQI scale.** U.S. Environmental Protection Agency (2018). *Technical Assistance Document for the Reporting of Daily Air Quality – the Air Quality Index (AQI)*, EPA-454/B-18-007.

### Methods and software

- Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems 30* (SHAP).
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *Proceedings of the 22nd ACM SIGKDD Conference* (LIME).
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Seabold, S., & Perktold, J. (2010). statsmodels: Econometric and Statistical Modeling with Python. *Proceedings of the 9th Python in Science Conference* (SARIMAX).
- Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems 32* (LSTM).
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
- Platforms and libraries: [Hopsworks](https://www.hopsworks.ai/) (feature store and model registry), [LangGraph](https://langchain-ai.github.io/langgraph/) (agent orchestration), [Groq](https://groq.com/) (LLM inference), [Streamlit](https://streamlit.io/) and Streamlit Community Cloud (dashboard and hosting), [Altair](https://altair-viz.github.io/), [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [GitHub Actions](https://github.com/features/actions).

### Acknowledgements

This project was developed for the Data Science Shine Internship. Thanks to the providers of the open data and free API tiers listed above, and to Hopsworks support for investigating the platform issue.
