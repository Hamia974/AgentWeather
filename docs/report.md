# AgentWeather: An Agentic Weather and Air-Quality Forecasting System for Lahore

**Project report: Data Science Shine Internship, 30-day project**

Repository: `Hamia974/AgentWeather` (branch `main`)
Hosted dashboard: <https://agentweather-yvse6i9hmynqopewomxv6j.streamlit.app/> (Streamlit Community Cloud)
Report date: 24 December 2026; updated 25 December 2026 for the dashboard additions and 26 December 2026 for their deployment (Section 17.3)

> **Status at the time of writing.** All 30 planned days of work are implemented and documented. Since 13 December 2026, every write to the Hopsworks feature store has failed because of an error inside Hopsworks (Section 18). Because of this, **no new observations have been stored since 13 December 2026**. The hourly workflow is switched off, and the newest stored data is more than ten days old. Everything in this report that depends on live operation is described as designed and tested, not as currently running.

---

## Table of contents

1. [Introduction](#1-introduction)
2. [Problem statement](#2-problem-statement)
3. [Objectives and scope](#3-objectives-and-scope)
4. [System overview](#4-system-overview)
5. [Data sources](#5-data-sources)
6. [Historical data collection and backfill](#6-historical-data-collection-and-backfill)
7. [Preprocessing: fusion, imputation and feature engineering](#7-preprocessing-fusion-imputation-and-feature-engineering)
8. [Target construction](#8-target-construction)
9. [Exploratory data analysis](#9-exploratory-data-analysis)
10. [Forecasting models and evaluation](#10-forecasting-models-and-evaluation)
11. [Feature Store and Model Registry](#11-feature-store-and-model-registry)
12. [Forecast Ledger and duplicate protection](#12-forecast-ledger-and-duplicate-protection)
13. [Explainability: SHAP and LIME](#13-explainability-shap-and-lime)
14. [Multi-agent system and LangGraph orchestration](#14-multi-agent-system-and-langgraph-orchestration)
15. [Drift detection and retraining safeguards](#15-drift-detection-and-retraining-safeguards)
16. [Automation: GitHub Actions, CI and the hourly workflow](#16-automation-github-actions-ci-and-the-hourly-workflow)
17. [Streamlit dashboard and deployment](#17-streamlit-dashboard-and-deployment)
18. [The Hopsworks write failure and its consequences](#18-the-hopsworks-write-failure-and-its-consequences)
19. [Testing and validation](#19-testing-and-validation)
20. [Agent performance: what was and was not measured](#20-agent-performance-what-was-and-was-not-measured)
21. [Issues, root causes and fixes](#21-issues-root-causes-and-fixes)
22. [Limitations](#22-limitations)
23. [Future work](#23-future-work)
24. [Conclusion](#24-conclusion)
25. [References](#25-references)
- [Appendix A. Evidence status of the main capabilities](#appendix-a-evidence-status-of-the-main-capabilities)
- [Appendix B. Repository documents used as evidence](#appendix-b-repository-documents-used-as-evidence)

### How to read the claims in this report

Every claim in this report has one of four evidence levels. Where it matters, the text says which one applies:

| Level | Meaning |
|---|---|
| **Implemented** | The code exists in the repository. |
| **Tested** | Offline tests or read-only runs exercised the code, and the results are recorded. |
| **Historical result** | The result was measured on a stated date or dataset. It does not describe the system's state today. |
| **Currently unavailable** | The code exists, but it cannot run now, mainly because of the Hopsworks write failure. |

---

## 1. Introduction

Lahore has one of the worst air-quality records of any large city. Its weather is also extreme: summer temperatures above 45 °C, a monsoon season, and winter fog. Residents, people with respiratory conditions, and people who work outdoors need short-term, understandable warnings about both.

AgentWeather is an end-to-end system that:

1. collects hourly weather and air-quality observations for Lahore from three public APIs;
2. fuses, cleans and engineers features from them, and stores them in a feature store (Hopsworks);
3. trains and compares five forecasting approaches, and registers the best model for each output in a model registry;
4. forecasts eight quantities 24 hours ahead, and records every forecast in an append-only *Forecast Ledger*;
5. explains the models with SHAP and LIME;
6. runs a LangGraph graph of AI agents. The graph produces audience-specific alerts and a news-style weather report, written by a large language model (LLM) with strict factual checks, and it monitors data and model drift;
7. is automated by GitHub Actions and presented through a Streamlit dashboard.

The project was built over 30 working days. The daily log in [`docs/progress.md`](progress.md) records each day's objectives, commands, results and corrections, and it is the main source for this report.

## 2. Problem statement

Build a system that can, every hour and without manual work:

- produce a **24-hour-ahead forecast** of air quality and weather for Lahore that is measurably better than a naive baseline;
- turn that forecast into **safe, accurate public communication**. The system decides *whether* to warn with fixed rules, and an LLM chooses *how to word* the warning. The LLM must not be able to invent facts;
- **notice when the models stop being reliable** (data drift and model drift) without raising false alarms when there is not enough evidence;
- keep a **trustworthy record** of what was forecast and when, so that forecasts can be scored later against what actually happened.

Several difficulties shape the design:

- The three data sources disagree; in particular, a ground station's AQI and a modelled AQI differ (Section 5.2).
- Live APIs fail or time out.
- Historical data comes only from modelled sources.
- Rain is rare.
- Wind direction is circular.
- The platform services (Hopsworks, GitHub's scheduler, the LLM provider) are not fully reliable.

## 3. Objectives and scope

### 3.1 Forecast outputs

The system forecasts eight outputs 24 hours ahead:

| Output | Unit | Notes |
|---|---|---|
| `aqi` | US AQI index | Air Quality Index |
| `temp` | °C | Air temperature |
| `precip` | mm per hour | Precipitation amount |
| `rain_prob` | probability 0–1 (shown as %) | Probability that the hour has rain above 0.1 mm; predicted by a classifier |
| `humidity` | % | Relative humidity |
| `uv_index` | index | UV index |
| `wind_speed` | m/s | Wind speed |
| `wind_dir` | degrees | Wind direction; predicted through its sine and cosine |

### 3.2 Objectives

The 30-day roadmap (master copy in [`docs/progress.md`](progress.md), section 2) covers:

- the data pipeline and a two-year backfill (Days 2–5);
- EDA (Day 6);
- model development and comparison (Days 7–9);
- the model registry (Day 10);
- the forecast system (Day 11);
- explainability (Day 12);
- the three agents (Days 13–14);
- reliability fixes (Days 15–17);
- LangGraph orchestration (Days 18–19);
- training hardening and controlled retraining (Days 20–21);
- hourly automation and CI (Days 22–23);
- an inference layer (Day 24);
- the dashboard and its deployment (Days 25–28);
- system testing (Day 29) and final documentation (Day 30).

### 3.3 Scope and exclusions

- **One fixed location**, Lahore. The coordinates are set in `src/utils/config.py`.
- **One horizon** of 24 hours. The dashboard's "next 24 hours" curve combines forecasts made from the last 24 origin hours (Section 10.6).
- **No daily training schedule.** Retraining exists only as a controlled, owner-started or drift-triggered process. It is **disabled by default**, and it has never trained or registered a model in production (Section 15.4).
- **Notebooks are not part of the deliverable.** The `notebooks/` folder is empty; all analysis is in scripts.

## 4. System overview

```mermaid
flowchart LR
    subgraph Sources
        OW[OpenWeather<br/>weather + air pollution]
        AQ[AQICN<br/>station AQI]
        OM[Open-Meteo<br/>UV, archive, CAMS air quality]
    end
    subgraph Pipeline["Feature pipeline (src/features)"]
        F[fetch] --> FU[fuse] --> SC[schema] --> IM[impute] --> EN[engineer]
    end
    subgraph Hopsworks
        RAW[(raw_observations v2)]
        FEAT[(weather_features v2)]
        REG[(Model Registry<br/>8 champions)]
        LED[(forecast_ledger v1)]
        AG[(agent tables)]
    end
    subgraph Graph["LangGraph graph (src/agents/graph.py)"]
        LD[load_data] --> FC[forecast] --> RF[record_forecast] --> AL[alert] --> PR[plan_report] --> RP[report] --> DR[drift] --> FI[finish]
    end
    OW & AQ & OM --> F
    EN --> RAW & FEAT
    FEAT --> LD
    REG --> FC
    RF --> LED
    AL & RP & DR & FI --> AG
    FEAT & REG & LED --> DASH[Streamlit dashboard]
```

The repository is organised by responsibility:

| Folder | Responsibility |
|---|---|
| `src/features/` | fetching, fusion, schema, imputation, engineering, storage, backfill and gap recovery |
| `src/training/` | training data, the five model families, selection, registry and retraining |
| `src/forecast/` | forecasting, the future curve, the ledger and the inference layer |
| `src/explain/` | SHAP and LIME |
| `src/agents/` | the Alert, Report and Drift agents, the LLM client, logging and the LangGraph graph |
| `src/workflow/` | the hourly runner |
| `src/ci/` | the offline test runner |
| `dashboard/` | Streamlit |

The README contains a second diagram, of the hourly workflow ([`README.md`](../README.md), "End-to-end workflow").

## 5. Data sources

### 5.1 Sources and their roles

| Source | What is used | Role | Live or historical |
|---|---|---|---|
| **OpenWeather** (current weather and air pollution APIs) | temperature, humidity, wind speed and direction, 1-hour precipitation, PM2.5 and other pollutants | First choice for the weather metrics; PM2.5 for the AQI fallback | Live only |
| **AQICN / World Air Quality Index** | station AQI, plus station temperature, humidity and wind | First choice for AQI; second choice for some weather metrics | Live only |
| **Open-Meteo** (forecast, archive and air-quality APIs; the air-quality data is CAMS) | UV index (live); hourly weather and CAMS air quality (history) | UV index, the two-year backfill, and gap recovery | Live (UV) and historical |

Open-Meteo was added on Day 2 for two reasons: OpenWeather's UV endpoint is paid, and Open-Meteo also provides the historical archive needed for the backfill.

### 5.2 Station observations and modelled estimates

AQI comes from two different kinds of source:

- **AQICN** reports AQI measured by **ground stations**.
- **Open-Meteo's air-quality API** returns **CAMS model estimates** (Copernicus Atmosphere Monitoring Service), not measurements.

The two can differ a lot. For example, at 2026-12-06 05:00 UTC the AQICN station value was 319, while CAMS gave 187 and 182 for the hours on either side ([`progress.md`](progress.md), Day 15).

Because of this, the system follows three rules:

- A recovered CAMS value never replaces a stored live observation (`fill_gaps.py` only adds hours that are missing).
- The dashboard does not compare station readings with CAMS estimates (`dashboard/explore.py`, `same_source`).
- AQI data drift is treated as alert-only and cannot by itself request retraining (Section 15.1).

In this report, "live observation" means a value from AQICN or OpenWeather. CAMS values are always called estimates.

### 5.3 Fetching behaviour

`src/features/fetch_data.py` calls the three APIs and merges the answers into one flat record with prefixed keys (`ow_*`, `aqicn_*`, `uv_index`):

- The timestamp is truncated to the UTC hour.
- A failed source leaves its keys out instead of raising an error, so one outage does not stop the pipeline.
- AQICN's "-" (no reading) becomes a missing value.

On 20 December 2026, a fetch-only check (no writes) received answers from all three sources ([`progress.md`](progress.md), Day 29). The sources still work; only storage is blocked.

## 6. Historical data collection and backfill

The live pipeline cannot provide enough history to train on, so a backfill was built (`src/features/history.py`, `backfill.py`):

- It requests Open-Meteo archive and forecast weather, plus CAMS air quality.
- It passes them through **the same imputation and feature-engineering code** as the live pipeline, so training features and live features are computed identically.

**First attempt, 180 days (Day 5).** The first models lost to the naive baseline (Day 7b). The training period (June–October) and the validation period (November) were different seasons, and tree models cannot extrapolate beyond the range they were trained on.

**Fix, 730 days (Day 7b).** The backfill was extended to two years, so that training includes a full winter, and the models were changed to predict the 24-hour *change* (Section 8).

The backfill quality report ([`docs/backfill_report.md`](backfill_report.md)) records:

| Item | Value |
|---|---|
| Hourly feature rows saved | 17,527 |
| Date range (UTC) | 2024-12-04 00:00 to 2026-12-04 06:00 |
| Hours with no data before imputation | 0 |
| Missing values before imputation (each core metric) | 0.00 % |
| AQI range | 56 to 542 (the report flags 542 as outside the usual 0–500 scale) |

Historical rows have no `aqicn_*` columns and no `ow_temp`. So in `raw_observations`, a row where `aqicn_aqi` or `ow_temp` is filled is, by construction, a **genuine live observation**. Drift monitoring relies on this (Section 15.1).

**Gap recovery (Day 15).** `src/features/fill_gaps.py` finds hours missing from the raw table and plans to fill them with Open-Meteo/CAMS data.

- It is a **dry run by default**.
- It never overwrites an existing hour: an overlap check runs at planning time and again just before the insert.
- After the insert it verifies that the existing live rows are unchanged.

On 11 December 2026 it recovered **178 raw rows and 178 feature rows** (2026-12-04 07:00 to 2026-12-11 17:00 UTC). The only live hour in that window, 2026-12-06 05:00, was left unchanged.

On 13 December it recovered another 38 hours (2026-12-11 18:00 to 2026-12-13 07:00). The raw insert succeeded at once; the feature insert hit a Kafka timeout and succeeded on a retry. A single `run_pipeline` then stored the live hour 2026-12-13 08:00 (AQICN AQI 94; the OpenWeather weather request had timed out). Since the backfill ended, only **two genuine live hours** have been stored: 2026-12-06 05:00 and 2026-12-13 08:00. The hours 09:00–14:00 on 13 December were recovered from Open-Meteo by the GitHub `collect` run (Section 16.1).

## 7. Preprocessing: fusion, imputation and feature engineering

### 7.1 Fusion

`src/features/fuse.py` fills the seven core metrics from the first source that has a value, using a fixed priority list (`CORE_PRIORITY`):

| Metric | Priority order |
|---|---|
| temp | `ow_temp`, then `aqicn_t` |
| humidity | `ow_humidity`, then `aqicn_h` |
| wind_speed | `ow_wind_speed`, then `aqicn_w` |
| wind_dir | `ow_wind_deg` |
| precip | `ow_precip_1h` |
| uv_index | `uv_index` (Open-Meteo) |
| aqi | `aqicn_aqi`; if missing, US EPA AQI computed from OpenWeather PM2.5 using the EPA breakpoints |

All raw source columns are kept as well, because the sources disagree on PM2.5 and AQI. Frames are reindexed to a fixed 36-column schema (`src/features/schema.py`), because Hopsworks requires identical columns on every insert.

### 7.2 Imputation

On every run, `src/features/impute.py` reads the last 72 hours of raw rows back from Hopsworks and builds a strictly hourly grid. It then fills gaps as follows:

| Situation | Treatment | Reason |
|---|---|---|
| Missing precipitation | 0 | Most hours are dry; interpolation would invent rain |
| Missing wind direction | forward or backward fill | The quantity is circular, so averaging 350° and 10° must not give 180° |
| Other numeric gaps | time interpolation, at most 6 hours | Smooth, short gaps |
| Anything still missing | column median | Last resort |

Every core metric gets an `<metric>_imputed` flag. An hour with no raw data at all becomes a **placeholder**: all seven flags are true. Training drops placeholder rows (Section 10.1).

The raw history is stored **un-imputed** and re-imputed on every run. This means an improvement to the imputation code applies to future runs without rewriting stored data.

### 7.3 Feature engineering

`src/features/engineer.py` adds:

- calendar features;
- sine and cosine encodings of the hour and of wind direction;
- an `is_raining` flag;
- for each core metric, 3-hour and 24-hour rolling means and 1-hour and 3-hour differences.

`src/training/data.py` then adds `<metric>_lag_24h` **by time shift, not row count**, so a gap cannot misalign the lag. Month and day of week are excluded, because they did not generalise when only six months of data existed (Day 7), and so are the `ow_*` and `aqicn_*` columns, because history cannot supply them. This leaves **41 model input features**:

- `hour_sin`, `hour_cos`, `wind_dir_sin`, `wind_dir_cos`, `is_raining`;
- for each of `temp`, `humidity`, `wind_speed`, `precip`, `uv_index` and `aqi`: the value, `_roll_3h`, `_roll_24h`, `_diff_1h`, `_diff_3h` and `_lag_24h`.

## 8. Target construction

The target for each output is its value **24 hours after the forecast origin**. It is built by shifting the timestamp, not by shifting row positions (`src/features/targets.py`), so missing hours cannot pair an input with the wrong target. The newest 24 hours have no target yet; they are kept only for forecasting, and a test checks this (Day 5).

The models predict the **24-hour change**, not the level:

> forecast(t + 24 h) = observed value at t + predicted change

Predicting the change keeps the model anchored to the current state. In the first experiments (Day 7b), tree models trained on summer levels could not produce winter levels; predicting the change fixed this.

Two outputs need special treatment:

- **rain_prob** is a classification target: rain above 0.1 mm (`RAIN_THRESHOLD_MM`) at t + 24 h. It is predicted with a classifier and also scored by AUC.
- **wind_dir** is predicted as its sine and cosine and converted back to degrees. It is scored with circular error, so 350° versus 10° is a 20° error.

## 9. Exploratory data analysis

The EDA script (Day 6) produced, for each metric:

- a time series, distribution, hour-of-day and monthly profile;
- autocorrelation;
- outlier counts, an ADF stationarity test, and the naive baseline score.

Rain is zero-inflated, so it got charts of rainy hours only. Wind direction got a wind rose. The summary is in [`docs/eda_summary.md`](eda_summary.md) and the charts in [`docs/eda/`](eda/).

> **Dataset caveat.** The EDA was run on Day 6 over the 180-day dataset then available: **4,336 hourly rows, 2026-06-06 to 2026-12-03**, mostly summer and monsoon. It was not re-run after the two-year backfill, so the seasonal statements below describe that six-month window only.

### 9.1 Main findings

| Metric | Mean | Std | Max | Naive 24 h RMSE | Pattern |
|---|---|---|---|---|---|
| Temperature (°C) | 28.02 | 5.80 | 43.60 | 1.87 | peak at 14:00, minimum at 06:00 (Pakistan time) |
| Humidity (%) | 67.87 | 17.51 | 100 | 8.66 | opposite of temperature: maximum at 06:00 |
| Precipitation (mm/h) | 0.12 | 0.74 | 14.50 | 0.99 | only 7.4 % of hours above 0.1 mm (an imbalanced target) |
| Wind speed (m/s) | 1.46 | 0.85 | 7.49 | 1.02 | peak at 17:00 |
| UV index | 1.41 | 2.19 | 10.00 | 0.55 | peak at 12:00, zero at night |
| AQI (US) | 163.91 | 40.38 | 357 | 31.73 | peak at 18:00, highest month December; 69.2 % of hours above 150, 96.6 % above 100 |

These findings led to several design decisions:

- the strong daily cycles motivate the hour sine/cosine features;
- the high persistence (naive R² of 0.90 for temperature and 0.94 for UV) shows that the naive baseline is hard to beat, which is why every model is compared against it;
- the rarity of rain is why rain probability is scored with AUC as well as RMSE;
- AQI being "Unhealthy" most of the time explains why AQI alerts fire on most days (Section 14.4).

### 9.2 Figures

| Figure | File |
|---|---|
| AQI overview (series, distribution, daily and monthly profile) | [`eda/eda_aqi_overview.png`](eda/eda_aqi_overview.png) |
| AQI category distribution | [`eda/eda_aqi_categories.png`](eda/eda_aqi_categories.png) |
| AQI autocorrelation | [`eda/eda_aqi_autocorr.png`](eda/eda_aqi_autocorr.png) |
| Temperature overview | [`eda/eda_temp_overview.png`](eda/eda_temp_overview.png) |
| Humidity overview | [`eda/eda_humidity_overview.png`](eda/eda_humidity_overview.png) |
| Precipitation overview | [`eda/eda_precip_overview.png`](eda/eda_precip_overview.png) |
| UV index overview | [`eda/eda_uv_index_overview.png`](eda/eda_uv_index_overview.png) |
| Wind speed overview | [`eda/eda_wind_speed_overview.png`](eda/eda_wind_speed_overview.png) |
| Wind direction overview (wind rose) | [`eda/eda_wind_dir_overview.png`](eda/eda_wind_dir_overview.png) |
| Correlation matrix | [`eda/eda_correlation.png`](eda/eda_correlation.png) |

An autocorrelation chart exists for every metric (`eda/eda_<metric>_autocorr.png`).

Since 25 December 2026, the dashboard's **Data analysis** page shows all 16 figures with a short explanation each, and states the same dataset caveat above them (Section 17.3).

![AQI overview](eda/eda_aqi_overview.png)

## 10. Forecasting models and evaluation

### 10.1 Training data and split

`src/training/data.py` prepares the training data:

- It drops placeholder hours and rows whose 24-hour target is a placeholder.
- It validates the frame: required columns, no NaN or infinity, UTC, sorted, unique timestamps, at least 1,000 rows.
- It splits by time, **80 % training and 20 % validation, with a 24-hour gap** between them so that no target leaks across the boundary. `check_time_split` raises an error on leakage or on an empty part.

Since Day 20, each training run records a manifest: row counts, date ranges, a SHA-256 hash of the data, library versions and random seed 42 ([`docs/training_pipeline.md`](training_pipeline.md)).

| Split | Rows | Period (UTC) |
|---|---|---|
| Training | 13,959 | 2024-12-05 to 2026-07-09 |
| Validation | 3,496 | 2026-07-10 to 2026-12-03 |

### 10.2 Model families

| Family | Configuration | Why it was included |
|---|---|---|
| **Naive baseline** | "the value 24 hours earlier", i.e. persistence | The minimum any model must beat |
| **Ridge regression** | standardised inputs, `alpha = 1.0`; for rain_prob, logistic regression (`max_iter = 1000`) | Fast, stable, and interpretable through exact SHAP values |
| **Random Forest** | 200 trees, maximum depth 12, at least 5 samples per leaf, seed 42; a Random Forest classifier for rain_prob | Non-linear interactions (for example rain onset) |
| **SARIMAX** (seasonal ARIMA) | SARIMA(1,0,1)(0,1,1,24) per metric; fitted once on the last 60 training days, then rolled forward with real observations and never re-fitted | Classical time-series benchmark with daily seasonality; gives no rain probability |
| **LSTM** (PyTorch) | multi-output, 2 layers, 64 units, 48-hour input window, 57,481 parameters; inputs scaled with training statistics only; early stopping on the last 15 % of the training period, never on validation | Deep-learning sequence benchmark |

The roadmap's "three model families" are the classical ML family (Ridge and Random Forest), statistical time series (SARIMAX) and deep learning (LSTM), all measured against the naive baseline.

### 10.3 Results on the registry validation set

These are the official results for the registered models: 3,496 validation rows ([`docs/training_results.md`](training_results.md)). "Gain" is the RMSE improvement over naive; positive is better.

| Output | Naive RMSE | Champion | Champion RMSE | Champion MAE | Champion R² | Gain |
|---|---|---|---|---|---|---|
| aqi | 26.541 | Ridge | 25.033 | 18.667 | 0.629 | +5.7 % |
| temp (°C) | 1.516 | Ridge | 1.442 | 1.052 | 0.933 | +4.9 % |
| precip (mm/h) | 0.978 | Random Forest | 0.716 | 0.189 | 0.075 | +26.7 % |
| rain_prob | 0.328 | Logistic regression (linear family) | 0.246 | 0.126 | 0.123 | +25.1 % (AUC 0.805) |
| humidity (%) | 7.291 | Ridge | 6.966 | 5.209 | 0.797 | +4.5 % |
| uv_index | 0.552 | Random Forest | 0.517 | 0.196 | 0.932 | +6.2 % |
| wind_speed (m/s) | 0.930 | Ridge | 0.747 | 0.586 | 0.067 | +19.6 % |
| wind_dir (°) | 76.091 | Ridge | 70.427 | 53.772 | 0.208 | +7.4 % |

> Wind-direction errors are circular, in degrees (Section 8). The rain_prob champion is the linear family's classifier, a logistic regression on standardised inputs; `training_results.md` lists it under "ridge".

**Interpretation.**

- Every champion beats the naive baseline, but the size of the gain varies a lot by output.
- For **persistent quantities** (temperature, humidity, AQI, UV), "same as yesterday" is already strong, and the models add 4–7 %.
- For **intermittent quantities** (precipitation, rain, wind speed), the models add 20–27 %.
- Low R² values for precipitation and wind speed show that these remain hard to forecast 24 hours ahead even though they beat the baseline.
- AQI remains the most uncertain output in absolute terms (an RMSE of about 25 AQI points).

### 10.4 Five-family comparison

To compare all five approaches fairly, SARIMAX and the LSTM need a 48-hour history window. They were therefore scored together on a common subset of **1,166 forecast origins** in the same validation period ([`docs/model_comparison.md`](model_comparison.md)). These numbers are **not interchangeable** with Section 10.3, because the sample is different.

| Output | Naive | Ridge | Random Forest | SARIMAX | LSTM | Best |
|---|---|---|---|---|---|---|
| aqi | 26.487 | **24.919** | 25.506 | 25.613 | 26.397 | Ridge (+5.9 %) |
| temp | 1.540 | **1.455** | 1.553 | 1.728 | 1.611 | Ridge (+5.5 %) |
| precip | 1.012 | 0.763 | **0.761** | 0.776 | 0.781 | RF (+24.7 %) |
| rain_prob | 0.334 | **0.251** | 0.252 | — | 0.256 | Ridge (+25.0 %) |
| humidity | 7.398 | **6.961** | 7.179 | 7.314 | 7.789 | Ridge (+5.9 %) |
| uv_index | 0.548 | 0.510 | 0.494 | **0.476** | 0.543 | SARIMAX (+13.2 %) |
| wind_speed | 0.979 | **0.773** | 0.796 | 0.782 | 0.843 | Ridge (+21.1 %) |
| wind_dir | 77.633 | **71.438** | 72.780 | 82.406 | 75.382 | Ridge (+8.0 %) |

All values are RMSE in each output's own unit. MAE and R² for every cell are in [`docs/model_comparison.md`](model_comparison.md).

Rain-probability AUC was 0.605 for naive, **0.798** for Ridge, 0.779 for Random Forest and 0.760 for the LSTM.

Lowest RMSE by family: Ridge 6 outputs, Random Forest 1, SARIMAX 1, LSTM 0, naive 0.

The LSTM training curve is in [`lstm_training_curve.png`](lstm_training_curve.png). It trained for 12 epochs, with a best early-stopping loss of 1.055.

### 10.5 Selection rationale

`src/training/select_best.py` registers, for each output, the better of Ridge and Random Forest as `agentweather_<metric>`. SARIMAX and the LSTM stay in the comparison but are not registered. The documented reason (Day 10) is that they cannot run cheaply inside the hourly job, and they won only one and zero outputs respectively. For UV, SARIMAX was best in the five-family comparison (0.476 against Random Forest's 0.494), so not registering it is a deliberate trade of a small accuracy gain for a simpler and cheaper hourly job.

A new model replaces a champion only if it **beats the current champion when both are re-scored on the same validation data**. The rule is unchanged since Day 10. Since Day 20 the selection also:

- skips candidates trained on a different number of features;
- names missing features in the reason;
- reads back every newly registered version to verify it;
- stores the training manifest inside the model bundle.

### 10.6 Forecast generation and the future curve

`src/forecast/forecast.py` loads the eight champions and applies them to the newest feature row.

**Fallback.** If a champion is missing, fails, is not better than naive, or an input is NaN, the system uses the naive forecast ("same as now"), labelled `naive_fallback`.

**The 24-hour curve.** The dashboard and agents show a curve built by `future_curve(features, champions, now)` (Day 16):

- Origins are chosen by clock time, the window (now − 24 h, now].
- Only targets **after now** are kept.
- If the newest data is more than 3 hours old, the status is `stale_data`.
- If fewer than 18 future hours are covered, the status is `low_coverage`.

A forecast with either status is not shown as current and is not used for alerts. This is the reason the hosted dashboard currently shows no forecast (Section 18).

### 10.7 Reproducibility check (historical result)

During the final audit (20 December 2026), the eight saved champions were re-scored, read-only, on the validation period of the locally cached data (3,528 rows). They reproduced the recorded RMSE to within about 1 %. For example, AQI scored 25.028 against a recorded 25.033, and temperature 1.446 against 1.442 ([`final_submission_audit.md`](final_submission_audit.md), section 3).

## 11. Feature Store and Model Registry

### 11.1 Feature groups

| Feature group | Version | Primary key | Contents |
|---|---|---|---|
| `raw_observations` | 2 | (city, ts_key) | the raw, un-imputed fused row for each hour (36 columns) |
| `weather_features` | 2 | (city, ts_key) | imputed and engineered features for each hour |
| `forecast_ledger` | 1 | (city, origin_key, metric) | one row per forecast (Section 12) |
| `alerts`, `weather_reports`, `drift_log`, `agent_call_log`, `agent_failure_log`, `agent_decision_log`, `retrain_log` | 1 | — | agent outputs and logs, created on first insert |

`ts_key` is the number of hours since the Unix epoch; `timestamp` is the event time.

**Platform behaviour that shaped the design.**

- **Table format.** Tables use the HUDI table format. Direct DELTA writes from a local machine failed with "RPC listener disconnected" (Day 4). HUDI writes go through a Hopsworks cloud job, which is reliable but slow.
- **Upserts.** An insert **upserts on the primary key**: it overwrites any existing row with the same key. Every writer in the project therefore inserts only keys that do not exist yet.
- **Read speed.** Reading a whole table takes minutes, so reads use server-side time filters (`feature_store.read_window`, `existing_hours`). The first query of a session can take about 30 seconds and may fail with "Deadline Exceeded", so reads are retried three times.
- **Incremental reads.** `--incremental` mode keeps a local feature cache and re-reads only recent rows: 73 rows in 5 seconds, against 63 seconds for a full read (Day 22).

### 11.2 Model Registry

All eight champions were registered in the Hopsworks Model Registry as **version 1 on 4 December 2026, 12:59 UTC** ([`registry_decisions.md`](registry_decisions.md)). Each is stored as `agentweather_<metric>`, together with its evaluation and, since Day 20, its training manifest. The models were pickled with scikit-learn 1.9.1, which is pinned in `constraints.txt`.

During system testing (Day 29), all 8 models loaded from both the Model Registry and the local snapshot copy. **No model has been registered since 4 December**: the retraining controller is disabled (Section 15.4).

## 12. Forecast Ledger and duplicate protection

The Forecast Ledger (`forecast_ledger` v1) is an append-only record of forecasts. Each row holds:

- origin time, target time and metric;
- the forecast value;
- model type and version;
- the run ID and creation time.

The ledger lets the system later score forecasts against the observations that arrive 24 hours afterwards. Model-drift monitoring depends on this (Section 15.2).

Because Hopsworks inserts overwrite rows with the same key, a second forecast for the same hour would silently replace the first. The graph's `record_forecast` node (Day 19) therefore writes through a planning step (`src/forecast/ledger.py`).

**Validation (`validate_ledger_rows`)** rejects:

- future origins;
- stale origins (more than 3 hours old);
- horizons other than 24 hours;
- unknown metrics;
- non-finite values;
- repeats within the same batch.

**Planning (`plan_ledger_write`)** works as follows:

- it reads the existing `(origin_key, metric)` keys and skips every row that is already there;
- **if the existing keys cannot be read, for example offline or after an error, it writes nothing**;
- naive fallbacks are recorded with their label, so the ledger is honest about which forecasts came from a model.

The older standalone `run_forecast` script writes without these checks. It must not be run for the same hour as the graph, and the hourly workflow does not call it.

**Historical ledger content (Hopsworks):**

- a one-off bootstrap run: 184 rows, 23 input data hours from 2026-12-03 08:00 to 2026-12-04 06:00 UTC, all from the Ridge and Random Forest v1 models. The values were **computed and saved on 2026-12-06 05:35 UTC**, about 48 hours after the newest input hour, so they are a **retrospective reconstruction**, not forecasts that existed at the time of their data. Their target hours (2026-12-04 08:00 to 2026-12-05 06:00 UTC) cover **23 of the 24** hours after the newest input hour; the target 2026-12-04 07:00 UTC is missing because its input hour is not in the run;
- one live run: 8 rows, the input hour 2026-12-06 05:00 UTC, saved at 05:44 UTC. It covers **one target hour**, and every metric used the naive fallback.

**Reproducibility check (25 December 2026, read only).** Recomputing all 184 bootstrap values from the locally saved features with the v1 snapshot models gave the same numbers (largest difference 5.7 × 10⁻¹⁴). This shows reproducible historical model inference. It is not evidence of live forecast availability or real-time operational forecasting. The dashboard shows both runs on its Past forecasts page (Section 17.3).

The Day 19 dry run on fresh data planned 8 champion rows; no live graph run has written to the ledger since. Because of the Hopsworks failure, the ledger holds no resolved live forecasts in sufficient number for model-drift scoring (Section 15).

## 13. Explainability: SHAP and LIME

**Implemented and run (Day 12):** `src/explain/explain.py`.

**SHAP** gives global feature importance. It was computed on 400 validation hours:

- exact `LinearExplainer` for the Ridge champions;
- `TreeExplainer` for the Random Forest champions.

The outputs are a bar chart and a beeswarm chart per output, plus a table of mean absolute SHAP values.

**LIME** gives local reasons for the **newest forecast** at the time the script ran. The output is one chart per output plus a CSV.

Because the models predict the 24-hour change, the explanations describe the *change*. Wind direction is explained through its sine (east–west) and cosine (north–south) parts. Correlated features share credit (for example `aqi`, `aqi_roll_3h` and `aqi_roll_24h`), so they are best read as a group.

Example (AQI, Ridge v1, from [`explain/explain_summary.md`](explain/explain_summary.md)):

- **SHAP shares:** `aqi` 18 %, `aqi_roll_3h` 12 %, `aqi_roll_24h` 8 %, `uv_index` 7 %, `aqi_lag_24h` 6 %. The current pollution level and its recent trend dominate.
- **LIME reasons:** `aqi > 183` (−95.9), `aqi_roll_3h > 178` (+62.2), `aqi_roll_24h > 175.6` (−29.1). Very high current AQI pushes the predicted change downward (mean reversion), while a rising 3-hour trend pushes it up.

A test checks that both methods recover the true driver in synthetic models.

| Artefact | Location |
|---|---|
| SHAP bar and beeswarm charts (each output, including the wind_dir sin/cos parts) | [`explain/shap_<metric>_bar.png`](explain/), [`explain/shap_<metric>_beeswarm.png`](explain/) |
| LIME charts for the newest forecast | [`explain/lime_<metric>_latest.png`](explain/) |
| Tables | [`explain/shap_importance.csv`](explain/shap_importance.csv), [`explain/lime_latest.csv`](explain/lime_latest.csv) |

![SHAP importance for AQI](explain/shap_aqi_bar.png)

**The single saved LIME explanation.** `lime_latest.csv` explains one forecast: the one made from the newest complete data hour when `explain.py` ran on Day 12, **2026-12-04 06:00 UTC** (11:00 Pakistan time), for the target 2026-12-05 06:00 UTC. That input hour came from the backfill, so it is CAMS and Open-Meteo data, not a live station reading. It is the last input hour of the bootstrap ledger run (Section 12). On 25 December 2026, re-running LIME on the data up to that hour reproduced every saved rule and weight exactly; `src/explain/lime_record_test.py` repeats this check wherever the saved data and models exist.

**What the dashboard shows (since 25 December 2026).** The Monitoring page (Models tab) shows:

- each output's top **SHAP** features from `shap_importance.csv`, unchanged;
- below it, the **saved LIME explanation**: the method, model and version, the input data hour and target hour, signed bars (pushed the forecast up or down) and plain-language sentences with units. Wind direction's two parts are shown separately.

The dashboard **reads** the saved file; it does **not generate** LIME explanations. Live generation would need the `lime` package and the full training data (about 14,000 rows), and neither is part of the hosted deployment. The explanation therefore describes that one historical forecast, not the current one. SHAP and LIME are not recomputed each hour.

## 14. Multi-agent system and LangGraph orchestration

### 14.1 Graph structure

Since Day 18, the agents run as one LangGraph `StateGraph` (`src/agents/graph.py`, state type in `src/agents/state.py`). The graph has **eight nodes**:

```
load_data → forecast → record_forecast → alert → plan_report → report → drift → finish
```

| Node | What it does |
|---|---|
| `load_data` | reads the recent feature rows (incrementally, from a cache, in hourly mode) and the champions |
| `forecast` | builds the 24-hour future curve with `future_curve` and checks freshness and coverage |
| `record_forecast` | writes the newest origin's 8 forecasts to the ledger through the validation and planning step (Section 12) |
| `alert` | the Alert Agent (Section 14.4) |
| `plan_report` | decides whether a report is due (daily after 06:00 Pakistan time, after a new alert, or on manual request) |
| `report` | the Weather Report Agent (Section 14.5) |
| `drift` | the Drift Agent (Section 15) |
| `finish` | logs `run_finished` (steps, errors, curve status, dry-run flag) and flushes all logs once |

**Four logical responsibilities, eight nodes.** The internship brief describes four agents. The implementation maps them onto the nodes like this:

| Logical agent | Graph nodes | Standalone script |
|---|---|---|
| Forecast Agent | `forecast` (predicts) and `record_forecast` (records in the ledger): **two separate nodes**, not one | `src/forecast/run_forecast.py` (no ledger safety checks) |
| Alert Agent | `alert` | `src/agents/alert_agent.py` |
| Weather Report Agent | `plan_report` and `report` | `src/agents/report_agent.py` |
| Drift Agent | `drift` | `src/agents/drift_agent.py` |

`load_data` and `finish` are infrastructure nodes, not agents. Only the Alert and Report agents use an LLM; the forecast and drift logic are deterministic.

**Shared state.** The nodes share an `AgentState` typed dictionary: features, the curve and its status, alerts, the report, drift results, steps and errors. Steps and errors accumulate across nodes. The agents also share the persistent Hopsworks tables, above all the Forecast Ledger, which the Drift Agent reads to score earlier forecasts.

**Routing and failure handling.**

- If the forecast fails or the curve is `stale_data` or `low_coverage`, the graph **skips alert and report** and goes straight to drift. Nothing is published from outdated data.
- A failed alert skips the report.
- `guarded()` wraps every node: an exception becomes an entry in `state["errors"]` plus a `node_failed` decision, and the run continues.
- All I/O goes through a `Services` dataclass, so tests can substitute fakes.
- `run_graph` defaults to `dry_run=True`.

### 14.2 Logging

`src/agents/logs.py` keeps one `AgentLogger` per run. It records:

- every LLM call: prompt, response, latency, status and attempt;
- every failure;
- every decision.

At the end of the run, each table is uploaded to Hopsworks once (`agent_call_log`, `agent_failure_log`, `agent_decision_log`), and a local copy is appended to `logs/*.jsonl`.

### 14.3 LLM client

`src/agents/llm.py` calls the Groq chat API. The model is configurable and defaults to `openai/gpt-oss-20b`; Groq deprecated the originally planned Llama models in August 2026 (Day 13).

The client:

- retries timeouts, HTTP 429 and 5xx errors;
- does not retry an invalid key;
- **never raises**: callers receive `ok=False` and must use their fallback.

### 14.4 Alert Agent: rules, audiences, LLM wording and fallbacks

**Rules decide; the LLM only writes.** `src/agents/alert_rules.py` applies fixed thresholds to the **worst hour of the next 24 hours**:

| Hazard | Advisory | Warning | Severe |
|---|---|---|---|
| AQI | ≥ 101 | ≥ 151 | ≥ 201 |
| Heat (°C, maximum) | ≥ 38 | ≥ 42 | ≥ 46 |
| Cold (°C, minimum) | ≤ 5 | ≤ 2 | ≤ 0 |
| UV index | ≥ 6 | ≥ 8 | ≥ 11 |
| Wind (m/s) | ≥ 10 | ≥ 14 | ≥ 17 |
| Heavy rain (mm/h) | ≥ 2.5 | ≥ 7.6 | ≥ 15 |
| Rain likely (probability) | ≥ 0.5 | ≥ 0.7 | — |
| Fog (humidity and temperature together) | ≥ 90 % and ≤ 15 °C | ≥ 95 % and ≤ 10 °C | — |
| Humid heat | ≥ 35 °C and ≥ 60 % | ≥ 38 °C and ≥ 70 % | — |

**Audiences.** Each alert is written for three audiences: **general** public, **sensitive** groups (for example people with asthma, children and the elderly) and outdoor **workers**.

**LLM wording.** The LLM receives the facts (hazard, level, values, times) and must return JSON with one message per audience.

**Fallbacks.** The text is **rejected**, and a deterministic template is used instead, when:

- the call fails;
- the JSON is invalid;
- the text contains any **number that does not appear in the facts**.

This last check stops the LLM from inventing figures.

A "new alert" flag marks hazards that are new, or more severe than in the previous run; it triggers an extra report. If the curve is not usable (`curve_usable`), the agent publishes nothing.

### 14.5 Weather Report Agent

`src/agents/report_agent.py` writes a short news-style report from the forecast summary and the active alerts. It runs:

- daily, on the first run after 06:00 Pakistan time;
- after a new alert;
- or manually.

LLM text is rejected for broken JSON, wrong length, invented numbers, or failing to mention an active alert, and a template is used instead.

**Example (historical).** In the Day 19 fresh-data dry run (13 December), the template report read: "Air quality warning for Lahore: AQI 175 expected around Sun 19:00". The alerts were an AQI warning and fog.

## 15. Drift detection and retraining safeguards

The Drift Agent (`src/agents/drift_agent.py`; design in [`docs/drift_monitoring.md`](drift_monitoring.md)) runs two kinds of check.

### 15.1 Data drift

The data-drift check computes the **Population Stability Index (PSI)** on 8 features. It compares the live window with training data **from the same season**, so that a normal summer-to-winter change is not reported as drift.

| PSI | Meaning |
|---|---|
| below 0.10 | stable |
| 0.10 to 0.25 | warning |
| 0.25 or more | drift |

**What counts as data:**

- The window is **clock time**, the last 168 hours (now − 168 h, now], never "the last 168 rows".
- Only **genuine live hours** count: `raw_observations` has `aqicn_aqi` or `ow_temp`, and the metric is not imputed. Recovered CAMS data and placeholders are excluded.
- A feature needs **at least 72 live hours**; otherwise its status is `insufficient_data`.
- **AQI data drift is alert-only.** Live AQI comes from a station, while training AQI is modelled CAMS, so a difference is expected. It is reported but cannot request retraining.

### 15.2 Model drift

The model-drift check computes, per output, **recent RMSE ÷ the champion's validation RMSE**. It uses ledger forecasts whose target hour now has an observation.

| Ratio | Meaning |
|---|---|
| below 1.25 | fine |
| 1.25 to 1.5 | warning |
| 1.5 or more | drift |

The check excludes:

- `naive_fallback` rows;
- bootstrap runs;
- retro-computed rows (created more than 3 hours after their origin);
- invalid rows.

An output needs **at least 24 resolved forecasts from at least 12 different origin hours**.

### 15.3 Insufficient-data handling and retraining requests

- When no check had enough data, the outcome reads **"drift not assessed: not enough data"**, never "no drift". This wording was fixed on Day 27, and the dashboard follows the same rule.
- Retraining is **requested** when any model drifts, or when **3 or more data features** (other than AQI) drift together.
- At most one request is made per **24 hours**. If earlier requests cannot be read, the cooldown is unknown, so **no request is made**.
- The agent writes `retrain=true/false` to the GitHub Actions output and a `drift_report.md`, and records every check in `drift_log`.
- **The Drift Agent never trains or registers a model.**

### 15.4 Retraining controller (disabled)

`src/training/retrain.py` (Day 21; [`docs/retraining.md`](retraining.md)) has five stages: gather → check → train → compare → record.

**The eligibility check (`check_eligibility`)** requires:

- a switch: `RETRAIN_ENABLED=true`, which is **not set**, plus a fresh drift request (for the drift trigger);
- a 24-hour cooldown; an unknown history blocks the run;
- valid training data and readable champions;
- **at least 168 genuine live hours** after the champions' training data. This is required for the drift trigger and advisory for a manual trigger.

**Modes.**

- By default the controller only plans.
- `--execute` trains candidates into `models/candidates/<run_id>/`, never into `models/`, and compares them with the unchanged selection rule.
- Only `--execute --register` can register a model.

Records go to `logs/retrain_log.jsonl`.

**Status.** Retraining and production model registration **remain disabled**. The only recorded run is a plan on 13 December 2026, with the result `not_eligible`. **There is no daily training schedule.** The hourly workflow runs only the plan stage, and only when drift requested it.

### 15.5 What drift monitoring has actually shown (historical)

| Date | Result | Validity |
|---|---|---|
| 6 Dec 2026 | "data drift in 5/7 features", retraining requested | **Invalid.** It used the old "last 168 rows" window: 167 backfill rows and 1 live row. The `drift_log` upload also failed silently. Both were fixed on Day 17 |
| 12 Dec 2026 onward | every check `insufficient_data`; 16 rows uploaded to `drift_log` (8 data, 8 model), verifying the fixed upload | Correct behaviour: only 1 live hour existed, against the 72 needed |
| 20 Dec 2026 (Day 29 dry run) | "drift not assessed: not enough data" | Correct behaviour |

Under the corrected rules, drift has **never been assessed on sufficient data**. Not enough live hours, or resolved live forecasts, have accumulated since the fixes.

## 16. Automation: GitHub Actions, CI and the hourly workflow

### 16.1 Hourly workflow (implemented, inactive)

`.github/workflows/hourly_pipeline.yml` is scheduled at **minute 7 of every hour (UTC)**, with a 55-minute timeout. It runs `src/workflow/hourly.py`.

**The mode switch.** The runner's behaviour is set by the repository variable `AGENTWEATHER_MODE`:

| Mode | Behaviour |
|---|---|
| unset or `off` | nothing runs; scheduled runs are skipped |
| `dry-run` | every stage runs without writing |
| `collect` | stores data (Hopsworks writes) |
| `live` | data plus agents (Hopsworks writes) |

**Stages:**

1. **preflight** – checks secrets and settings;
2. **fill_gaps** – recovers missing hours first;
3. **collect** – `run_pipeline --wait --keep-existing --require-live`: never overwrite an hour, and store only if a live source answered;
4. **agents** – the graph with `--incremental`;
5. **retrain_plan** – plan only, and only if drift requested it.

`run_forecast` is not called; the graph is the only ledger writer.

**Retries.** Only temporary errors are retried, and the live graph is never retried (to avoid duplicate alerts). Logs go to `logs/hourly/<run_id>/`, and the exit code is 1 if any stage failed. Details: [`docs/hourly_workflow.md`](hourly_workflow.md).

**Evidence (historical):**

- A manual `dry-run` on GitHub passed every stage (run 49125339645, 13 December 2026).
- A manual `collect` run on 13 December wrote 09:00–14:00 UTC to both tables through `fill_gaps`, then failed while saving the 15:00 raw row with the Hopsworks error (Section 18).
- `AGENTWEATHER_MODE` has stayed **unset** since then.

**Hourly data collection is therefore not currently operating.**

### 16.2 Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request. It has **no secrets** and never contacts Hopsworks. It has four jobs:

1. compile and lint (`ruff`, rules E9 and F);
2. the offline tests, after a full install with pinned versions;
3. a clean install of `requirements-hourly.txt` plus its tests;
4. a clean install of `dashboard/requirements.txt` plus its tests.

All dependencies are pinned in `constraints.txt` (Day 23; [`docs/ci_cd.md`](ci_cd.md)).

**CI status:** the owner reviewed the GitHub Actions results manually. **Individual job statuses were not recorded in the repository**, so this report makes no claim about them.

## 17. Streamlit dashboard and deployment

### 17.1 Design

`dashboard/` (Days 25–27, [`docs/dashboard.md`](dashboard.md)) is **read-only**. Forecasts come only from the inference layer (`src/forecast/inference.py`, Day 24). That layer verifies the champions once and returns a `ForecastResult` with a status and reason for each metric. A test checks that the dashboard contains no forecasting, model-loading or writing code.

**Data modes:**

| Mode | Data shown |
|---|---|
| **live** | Hopsworks feature data plus the Model Registry |
| **replay** | saved local data at a chosen past time; only where the file exists |
| **demo** | invented, clearly labelled data |

**Pages:**

- **Overview** – current conditions (only a real, non-imputed observation within 3 hours), the 24-hour curve (only when usable), and alerts.
- **Forecast** – per-metric exploration, fair same-source comparisons, AQI and UV guidance, and the stored model facts.
- **Past forecasts** (added 25 December 2026) – forecast rows stored in the Forecast Ledger, shown as historical (Section 17.3).
- **Data analysis** (added 25 December 2026) – the Day 6 EDA figures and summary, with their limits (Section 17.3).
- **Monitoring** – agent runs, alerts and reports, drift, models (the SHAP top features and the saved LIME explanation), retraining (request, run, training and registration kept separate), and the hourly pipeline. A missing value is shown as "Not recorded". Insufficient drift data is never shown as "no drift".

The dashboard never presents demo, replayed, old or imputed values as current observations.

### 17.2 Deployment (Day 28)

The app is deployed on **Streamlit Community Cloud** at <https://agentweather-yvse6i9hmynqopewomxv6j.streamlit.app/>. Settings: main file `dashboard/app.py`, Python 3.12, packages from `dashboard/requirements.txt` ([`docs/deployment.md`](deployment.md)).

**Secrets.** Secrets are set in the platform's secrets box. `dashboard/hosting.py` copies only `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT` and `AGENTWEATHER_DASHBOARD_MODE` into the environment, and never overrides a value already set.

**Failure handling.** A failed Hopsworks read shows only a safe category ("key refused", "no answer in time", "not reachable"), never the error text. Live reads have a 120-second deadline.

**Owner verification.** The owner verified the deployment on 20 December 2026, and the three additions of Section 17.3 on 26 December 2026.

**Access.** At the time of the final audit, the app was **shared by invitation**: an anonymous visitor is redirected to a Streamlit login.

**What a visitor sees now.**

- The deployment has no `data/`, `logs/` or `models/` folders, so replay mode is not offered, and the Monitoring page reports that there is no logs folder.
- In live mode, the newest stored data is from 13 December 2026, so the forecast status is `stale_data`. **The 24-hour forecast is correctly hidden**, and no current conditions are shown.

Screenshots in [`docs/screenshots/`](screenshots/):

| Screenshot | File |
|---|---|
| Overview, live, desktop | [`01_overview_live_desktop.png`](screenshots/01_overview_live_desktop.png) |
| Forecast, live, desktop | [`02_forecast_live_desktop.png`](screenshots/02_forecast_live_desktop.png) |
| Monitoring, live, desktop | [`03_monitoring_live_desktop.png`](screenshots/03_monitoring_live_desktop.png) |
| Monitoring, drift tab | [`04_monitoring_drift_live.png`](screenshots/04_monitoring_drift_live.png) |
| Monitoring, models tab | [`05_monitoring_models_live.png`](screenshots/05_monitoring_models_live.png) |
| Overview, live, phone | [`06_overview_live_phone.png`](screenshots/06_overview_live_phone.png) |
| Overview, replay (historical time), desktop | [`07_overview_replay_desktop.png`](screenshots/07_overview_replay_desktop.png) |
| Forecast, replay (historical time), desktop | [`08_forecast_replay_desktop.png`](screenshots/08_forecast_replay_desktop.png) |

The replay screenshots show a **historical** forecast at a past time (13 December 2026). They are not current weather. The screenshots were taken before the dashboard additions of Section 17.3, so they do not show the two new pages or the LIME section. No screenshots of the additions have been added. An attempt on 26 December 2026 to capture them locally in the hosted configuration was abandoned: the ledger read worked, but the live feature read repeatedly timed out ("Deadline Exceeded"), so the page header showed the labelled demo fallback.

![Overview page, replay mode](screenshots/07_overview_replay_desktop.png)

### 17.3 Dashboard additions (25 December 2026)

After Day 30, three additions were made to the dashboard. They follow the same read-only design, and they do **not** change the live forecast: a forecast from data older than 3 hours is still hidden on the Overview and Forecast pages. They were built and tested locally (Section 19.3), committed on 25 December 2026 (commit `70eb69d`; GitHub CI run 9 passed all four jobs) and deployed. **The owner verified them in the hosted app on 26 December 2026:**

- Past forecasts reads Forecast Ledger v1 read only, shows the retrospective bootstrap reconstruction saved on 6 December 2026 at 10:35 Pakistan time with all eight outputs, states its 23 of 24 hours and the missing target hour, and warns that it was computed about 48 hours after its newest input data and is not a real-time operational forecast;
- Data analysis shows all 16 figures, the main findings, the statistics and the topic sections, and explains the six-month, 4,336-row limitation;
- Monitoring → Models shows the saved LIME explanation below SHAP, with the model (Ridge, version 1), the input data hour, the target hour, the method and the feature contributions, identified as one historical explanation, not a live one.

The deployment does not change the system's state: Hopsworks writes are still blocked, hourly collection is off, retraining is disabled, and the live forecast stays hidden until observations are less than 3 hours old.

**Past forecasts page.**

- **Source:** the `forecast_ledger` table, read from Hopsworks (read only). The page needs a **working Hopsworks read**. In live mode it reads the table at once; in the other modes it reads only when the visitor asks. There is no offline copy, so without a key or a connection the page says why it has nothing to show.
- **Checks:** every row is checked, and rows that fail are left out and counted. A row fails for a missing time, a target that is not exactly 24 hours after its input hour, a save time before its input hour, an unknown metric, a missing, infinite or impossible value, or two values for the same run, hour and metric. Nothing is filled in.
- **Three separate times:** for each run, the page names its **input data hours**, the moment it was **computed and saved**, and its **target hours**.
- **Bootstrap run:** labelled **"Retrospective historical forecast reconstruction"**. The page states that it has **23 of 24 hours**, names the missing target hour (Fri 4 Dec 12:00 Pakistan time) and its missing input hour, and says the missing hour stays missing. It states that the values were computed about 48 hours after their input data with the saved Ridge and Random Forest v1 models, and that they demonstrate reproducible historical model inference, not live forecast availability or real-time forecasting.
- **Second run:** shown with **one hour, all fallback values**.
- **Warning:** a notice above the values says they do not represent current weather.

**Data analysis page.**

- **Content:** all **16** figures in `docs/eda/`, grouped by topic, each with "What it shows" and "What to learn". The captions were checked against the figures. The page also shows the main findings and the statistics table read from `eda_summary.md`.
- **Limitation:** a notice above everything states that the analysis covers the **six-month dataset** of 4,336 hours (6 June to 3 December 2026). That data came mostly from CAMS and Open-Meteo estimates, and the analysis was **not re-run after the two-year backfill**.

**LIME next to SHAP.** The saved explanation, with its historical data context, is shown on the Monitoring page as described in Section 13. SHAP remains available as before.

**Hosting.** The new pages need no local `data/`, `models/` or `logs/` folders. They use files tracked in git (`docs/eda/`, `docs/explain/`) and the read-only ledger read. They need neither `lime` nor `shap`: the dashboard tests pass in an environment built from `dashboard/requirements.txt` alone.

## 18. The Hopsworks write failure and its consequences

### 18.1 The failure

Since **13 December 2026**, inserts into `raw_observations` v2 fail inside the Hopsworks materialisation job. The executor log, supplied by the owner, shows:

- a `HoodieUpsertException`,
- caused by `ArrayIndexOutOfBoundsException: Index 9 out of bounds for length 7`,
- in `HoodieMetadataPayload`, inside Hudi's internal `column_stats` metadata.

The raw schema had not changed, and an insert a few minutes earlier had succeeded. The evidence therefore points to the platform's internal metadata table rather than to the project's data, but **Hopsworks has not yet confirmed a cause**. Support has been contacted. Reads still work.

### 18.2 Consequences

| Area | Effect |
|---|---|
| Data collection | Not running. `AGENTWEATHER_MODE` is unset and no writes are attempted. The newest stored hour is 13 December 2026, 14:00 UTC (recovered Open-Meteo data; the newest live observation is 08:00 UTC that day) |
| Freshness | Every forecast built on stored data has status `stale_data`, so the alert and report nodes are skipped by design |
| Dashboard | Live mode shows the stale-data state; no forecast or current conditions. The Past forecasts page can show stored historical rows, labelled as historical, while the live forecast stays hidden |
| Agent writes | Live alerts, reports, ledger rows and log uploads cannot be stored, so no live end-to-end graph run has been possible |
| Drift | No new live hours accumulate, so drift stays "not assessed" |
| Retraining | The 168-live-hour requirement cannot be met; it is disabled anyway |
| Testing | End-to-end ingestion and live agent writes could not be tested on Day 29 |

The project deliberately did not try to work around the failure. Options such as creating a new feature group version or switching table format would change the schema and versioning, and they were not approved.

## 19. Testing and validation

### 19.1 Offline test suite

At Day 29 the project had 24 print-and-assert test modules (in `src/` and `dashboard/`); the additions of Section 17.3 brought this to 28. They are run by `python -m src.ci.run_tests`. The runner blocks the network and empties the API keys. The tests cover:

- fetching, fusion, imputation, engineering and targets;
- gap recovery and its overlap protection;
- feature-store helpers;
- training, LSTM and registry decisions;
- retraining eligibility;
- forecasting, the future curve and the ledger;
- the inference layer;
- explanations;
- the Alert, Report and Drift agents (with fake LLM and storage);
- graph routing;
- the hourly runner and its retry policy;
- the CI checks;
- the dashboard pages and the hosting bridge.

**Result (Day 29, 20 December 2026): 24 passed, 0 failed.** For the results after the dashboard additions (25 December 2026), see Section 19.3.

### 19.2 System test results (Day 29)

| Area | Method | Result |
|---|---|---|
| Ingestion | `fetch_data` (fetch only) | all three sources answered; **storage blocked** |
| Forecast | inference replay at 2026-12-13 08:00 (snapshot models) | status `ok`, 24 of 24 future hours, all 8 outputs from the trained models |
| Model loading | snapshot and Model Registry | 8 of 8 from each |
| Graph | `graph --dry-run --no-llm --offline --local` | load_data (17,745 rows) → forecast `stale_data` → record_forecast (0 written) → drift → finish; stale-data routing works |
| Alert and Report agents | offline tests | passed; not run live (stale data stops them, as designed) |
| Drift agent | offline test plus the dry run | passed; "drift not assessed: not enough data" (1 live hour of 72) |
| Retraining safeguards | `retrain_test` | passed; live training and registration not exercised |
| Failure scenarios | `hosting_test`, `process_test`, `fill_gaps_test` | passed (missing or refused key, slow read, failed model load, non-retried errors, overlap protection) |
| Dashboard | page tests plus browser captures | passed; screenshots in `docs/screenshots/` |

The graph dry run appended 5 records to the local `logs/agent_decision_log.jsonl`. This is designed behaviour; nothing was sent to Hopsworks.

### 19.3 Results after the dashboard additions (25 December 2026)

Run on 25 December 2026, after the final wording and documentation changes. Nothing was written to Hopsworks, and no model or registry entry was changed.

| Check | Environment | Result |
|---|---|---|
| Full offline suite (`python -m src.ci.run_tests --jobs 3`) | project environment | **28 passed, 0 failed, 28 modules** |
| LIME reproduction (`src.explain.lime_record_test`) | project environment, with the local features and snapshot models | every saved rule and weight reproduced exactly for the data hour 2026-12-04 06:00 UTC |
| Dashboard tests (`--only dashboard`) | dashboard-only install (`dashboard/requirements.txt`; `lime` and `shap` not installed; `pip check` clean) | **7 passed, 0 failed, 7 modules** |
| Dashboard tests | fresh copy of the repository (no `data/`, `models/`, `logs/` or `.env`), dashboard-only install | **7 passed, 0 failed, 7 modules** |
| Full offline suite | fresh copy, project environment | **28 passed, 0 failed, 28 modules** (the LIME reproduction is skipped there, by design, because the features and models are absent) |
| Ruff (`ruff check src dashboard`, ruff 0.17.7) | project environment | All checks passed |

The dashboard test also checks that no non-test dashboard module imports the invented test values in `dashboard/test_doubles.py`. GitHub CI had not run on these changes when the table above was made. After they were pushed (commit `70eb69d`, 25 December 2026), CI run 9 completed successfully, with all four jobs passing: Compile and lint, Offline tests (full install), Clean install of the hourly requirements, and Clean install of the dashboard requirements.

### 19.4 Not tested

- End-to-end ingestion into Hopsworks after 13 December.
- A live (non-dry-run) graph run with LLM text, alert and report storage, and ledger writes.
- Live model registration through the retraining controller.
- Model drift on resolved live forecasts.

The Hopsworks registry library calls were not covered by local tests; only the decision logic was (Day 10).

## 20. Agent performance: what was and was not measured

The brief asks for alert quality, drift-detection performance and LLM call failures. The local logs (`logs/*.jsonl`) contain the following evidence. Anything not listed here was **not measured**.

### 20.1 LLM calls (measured, very small sample)

| Measure | Value |
|---|---|
| Recorded LLM calls (`logs/agent_call_log.jsonl`) | 6, all on 6 December 2026 (4 alert, 2 report) |
| Model | `openai/gpt-oss-20b` (Groq) |
| Successful calls | 6 of 6, all on the first attempt |
| Latency | 1,696 to 7,642 ms (median about 2,353 ms) |
| Recorded failures | none; no local failure log exists, and `agent_failure_log` was never created in Hopsworks |
| LLM text rejected for invented numbers or bad JSON | none recorded |

Six calls on one day are far too few to estimate a reliable success rate, latency distribution or rejection rate. **The LLM failure rate was not quantitatively established.** All other runs used `--no-llm` or were stopped before the LLM step by stale data.

### 20.2 Alerts and reports (counts only)

The decision log (`logs/agent_decision_log.jsonl`, 42 records, 6–20 December 2026) records:

- **8 alert-writing decisions** (6 on 6 December, 1 on 11 December, 1 on 13 December). Some of these runs were dry runs; the per-run `dry_run` flag was only added on Day 27, so they cannot be separated from the log alone. Only 2 alert rows exist in the Hopsworks `alerts` table, both from 6 December.
- The alerts were always **AQI plus fog**. On 6 December, AQI was "severe" with a fog advisory; on 11 and 13 December, AQI was "warning".
- Text came from the LLM in 4 runs on 6 December, and from templates otherwise.
- **5 report decisions** (2 LLM, 3 template), all with the trigger `manual`; 1 report row exists in Hopsworks.
- **5 stale-data skips**, the designed behaviour.

**Alert quality was not quantitatively established.** No ground truth of hazardous conditions was collected, and no forecasts with alerts were later scored against outcomes. So no precision, recall or false-alarm rate can be reported. The only quality guarantees are design properties, and each is tested offline:

- rules decide;
- the LLM cannot introduce numbers that are not in the facts;
- templates take over on failure.

### 20.3 Drift detection (not established)

**Drift-detection accuracy was not quantitatively established.**

- The only "drift detected" result (6 December) came from the flawed method that was later fixed (Section 15.5).
- Under the corrected rules, there has never been enough live data to assess drift.
- No labelled drift events exist to measure detection against.

The test suite checks the mechanics instead: thresholds, windows, minimum counts, cooldown, the alert-only AQI rule, and the forced-drift demo option `--threshold-scale 0.1`.

### 20.4 Forecast skill in operation (not established)

Because so few live forecasts exist (one naive-fallback run on 6 December), **no live, out-of-sample forecast accuracy has been measured**. All accuracy figures in Section 10 are offline validation results on historical (largely modelled) data. The bootstrap rows on the Past forecasts page are a retrospective reconstruction (Section 12). They were not scored against outcomes, and they do not measure operational skill.

## 21. Issues, root causes and fixes

| # | Day | Issue | Root cause | Fix |
|---|---|---|---|---|
| 1 | 3–4 | `pip install hopsworks` failed | no wheels for Python 3.13 | Python 3.12 virtual environment |
| 2 | 4 | "Could not find any project" | the API key was created without a project | created the project; the key must belong to one |
| 3 | 4 | "delta library is not installed", then "RPC listener disconnected" on DELTA writes | local DELTA writes are unsupported or unstable | installed `deltalake`; switched to HUDI (cloud-job writes) |
| 4 | 7b | ML models lost to naive | season mismatch between training and validation; trees cannot extrapolate | 730-day backfill; predict the 24-hour change |
| 5 | 11 → 16 | the "next 24 hours" curve could contain past target hours | the curve was built from the last 24 *rows* with no future filter | `future_curve` (clock-time origins, future-only targets, freshness and coverage status) |
| 6 | 13 | the planned Llama models were deprecated by Groq | provider change | configurable model, default `openai/gpt-oss-20b` |
| 7 | 14 → 17 | drift used "last 168 rows" and mixed backfill with live data; the `drift_log` upload failed silently, so the cooldown never applied | row-count window; the exception was only printed | clock-time windows, live-only hours, minimum counts, `wait=True` upload with a logged error, cooldown fallback |
| 8 | 15 | `UnicodeEncodeError` on the Windows console | printing "→" in the cp1252 code page | plain ASCII "->" in printed output |
| 9 | 15 | "Deadline Exceeded" on the first query (about 32 s cold start); Kafka timeout | platform latency | three retries on reads; idempotent re-runs |
| 10 | 15 | `KeyError: 'timestamp'` on the feature insert after raw rows were stored | `.loc[DatetimeIndex]` drops the index name | `rename_axis`; the next run planned 0 raw rows and inserted the 178 feature rows (self-repairing) |
| 11 | 18 | a broken requirement line (`limelanggraph`) | `requirements.txt` had no trailing newline, so appending `langgraph` joined two lines | spotted in the diff and fixed before committing |
| 12 | 19 | a duplicate check discarded a valid second copy when the first was invalid; a mask type error in `validate_ledger_rows` | rule ordering; numpy array handling | duplicates judged among valid rows only; both found and covered by `forecast_test` and `graph_test` |
| 13 | 20 | Random Forest predictions differed by up to 3.3e-16 between identical fits | `n_jobs=-1` sums tree outputs in a varying order | test checks trees exactly, predictions to 1e-12; `--min-gain 0.001` recommended for retrains (Day 21) |
| 14 | 21 | the first retrain test run reached Hopsworks | the synthetic test services inherited the real `upload` | test services override all I/O (0 Hopsworks logins per module); the insert had been refused before any data was sent, and `retrain_log` was not created |
| 15 | 22 | an unset GitHub secret arrives as `""`, overriding code defaults; the graph CLI always exited 0 | environment handling; exit code | the runner removes empty secret variables; the graph exits 1 when any node failed |
| 16 | 27 | "no drift" shown when drift was not assessed | wording | "drift not assessed: not enough data" |
| 17 | 28 | the first clean install of the dashboard requirements stopped with a pip `ResolutionImpossible` message | not reproducible | the same command and a second fresh environment installed cleanly; a CI job checks this install |
| 18 | 22+ | **Hopsworks writes fail (Hudi `column_stats`)** | inside the platform (unconfirmed) | **unresolved**; support contacted; writes paused (Section 18) |

Two cosmetic dashboard issues were found in the final audit and were **not fixed**:

- a chart axis formats round numbers as `1e+1` ([`dashboard/charts.py`](../dashboard/charts.py), `format="~g"`);
- the Monitoring caption says "Records from Hopsworks and this computer" even on the hosted app, which has no local logs.

## 22. Limitations

1. **No live operation since 13 December 2026.** Data collection, the hourly agents and ledger writes are paused by the Hopsworks failure. The hosted dashboard therefore shows no current forecast.
2. **Training data is mostly modelled.** History is Open-Meteo/CAMS, while live AQI is from a station. Live AQI may be systematically higher than training AQI (Section 5.2), and the models' accuracy on station data is unknown.
3. **Modest gains for persistent variables.** For temperature, humidity, AQI and UV, the gains over persistence are 4–7 %.
4. **No ensemble or uncertainty.** The forecasts are point forecasts.
5. **The EDA covers only six months** and was not re-run on the two-year dataset.
6. **Agent performance is unmeasured** beyond six LLM calls (Section 20).
7. **No retraining in production.** The controller is disabled, and there is no daily training schedule.
8. **No complete live 24-hour forecast is available.** The only model-made past forecast is the retrospective bootstrap reconstruction, which covers 23 of 24 hours. The Past forecasts page needs a working Hopsworks read and has no offline copy. The hosted app is invite-only.
9. **LIME and SHAP are static** (computed in December 2026), not recomputed hourly. The dashboard shows one saved LIME explanation, for the input hour 4 Dec 2026 06:00 UTC, and cannot generate new ones. The EDA page shows the six-month analysis only.
10. **One city, one horizon.**
11. **Hosted Monitoring is limited.** It cannot show local logs, so it relies on the few rows in Hopsworks.

## 23. Future work

- **Restore writes.** Once Hopsworks resolves the Hudi issue, set `AGENTWEATHER_MODE=dry-run`, then `collect`, then `live`, and run `fill_gaps --apply` to recover the missing hours. If no fix arrives, plan an approved migration to a new feature-group version.
- **Measure the agents** once data flows:
  - LLM success rate, latency and rejection rate (the call log already records all fields);
  - alert precision and false-alarm rate against observed outcomes from the ledger;
  - drift results on at least 72 live hours.
- **Calibrate station against model AQI** with paired live/CAMS hours, and train on station-adjusted AQI.
- **Enable controlled retraining** only after 168 live hours, with a manual `--execute` first.
- **Dashboard:** deploy the Section 17.3 additions and verify them on the hosted app. Score past ledger forecasts against the observations that followed. Re-run the EDA on the two-year data. Fix the two cosmetic issues.
- **Models:** add probabilistic or quantile forecasts; consider SARIMAX for UV if the cost is acceptable; try gradient boosting.
- **Make the repository and the app public** for assessment.

## 24. Conclusion

AgentWeather implements a complete, layered forecasting system for Lahore:

- a multi-source hourly data pipeline with fusion, imputation and time-safe feature and target construction;
- a two-year backfill;
- a fair comparison of five approaches, in which **every registered champion beats the naive baseline** on validation data (by 4.5 % to 26.7 % RMSE);
- a model registry with a strict replace-only-if-better rule;
- a Forecast Ledger protected against duplicates and stale writes;
- SHAP and LIME explanations;
- an eight-node LangGraph graph that implements the Forecast (forecast and record_forecast), Alert, Report and Drift responsibilities, with LLM wording that is checked for invented numbers and falls back to templates;
- drift monitoring that refuses to judge without enough genuine live data;
- a disabled-by-default retraining controller;
- GitHub Actions automation and CI;
- a deployed, read-only dashboard that never presents stale or modelled data as current.

The project's main lesson is about **trustworthiness under imperfect conditions**. Several early results that looked valid were wrong, and were corrected openly in the daily log:

- models that seemed to work, but lost to a baseline;
- a curve that included past hours;
- "drift" detected from backfill rows.

The final system is designed to say "not enough data" or "stale" rather than show a misleading number.

Its main open limitation is external: since 13 December 2026, Hopsworks has rejected writes. Live collection, live agent outputs and every agent-performance measurement are therefore outstanding. These are documented as such, not claimed.

## 25. References

1. Open-Meteo. *Free Weather API* (forecast, historical weather and air-quality APIs). <https://open-meteo.com/>. Data licensed under CC BY 4.0. Zippenfenig, P. (2023). *Open-Meteo.com Weather API*. Zenodo. <https://doi.org/10.5281/zenodo.7970649>
2. Copernicus Atmosphere Monitoring Service (CAMS). Air-quality forecasts and reanalysis, accessed through Open-Meteo. <https://atmosphere.copernicus.eu/>
3. World Air Quality Index Project (AQICN). <https://aqicn.org/api/>
4. OpenWeather. Current Weather and Air Pollution APIs. <https://openweathermap.org/api>
5. U.S. Environmental Protection Agency (2018). *Technical Assistance Document for the Reporting of Daily Air Quality – the Air Quality Index (AQI)*. EPA-454/B-18-007.
6. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.
7. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of the 22nd ACM SIGKDD*, 1135–1144.
8. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
9. Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*.
10. Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems 32*.
11. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
12. Hopsworks Feature Store and Model Registry documentation. <https://docs.hopsworks.ai/>
13. LangGraph documentation. <https://langchain-ai.github.io/langgraph/>
14. Groq API documentation. <https://console.groq.com/docs>
15. Streamlit and Streamlit Community Cloud documentation. <https://docs.streamlit.io/>
16. GitHub Actions documentation. <https://docs.github.com/actions>

---

## Appendix A. Evidence status of the main capabilities

| Capability | Implemented | Tested offline | Historical live evidence | Currently available |
|---|---|---|---|---|
| Hourly fetch from 3 APIs | yes | yes | fetch-only check, 20 Dec 2026 | fetching yes, **storing no** |
| Storing data in Hopsworks | yes | yes (fakes) | until 13 Dec 2026 | **no** (Hudi failure) |
| Gap recovery | yes | yes | 178 + 178 rows, 11 Dec 2026 | **no** (writes) |
| Two-year backfill | yes | yes | 17,527 rows | done once |
| Champions in the registry | yes | yes | v1, 4 Dec 2026 | yes (read) |
| 24-hour forecast | yes | yes | replay at 13 Dec 2026 08:00: `ok` | stale, so hidden |
| Forecast Ledger with duplicate protection | yes | yes | bootstrap plus 6 Dec run | **no** (writes) |
| SHAP and LIME | yes | yes | Day 12 outputs; LIME reproduced exactly, 25 Dec 2026 | files; SHAP and the saved LIME shown on the dashboard (deployed; verified in the hosted app on 26 Dec 2026) |
| Past forecasts page (ledger, read only) | yes | yes | bootstrap reconstruction, 23 of 24 hours; 1-hour fallback run | needs a Hopsworks read; deployed, verified in the hosted app on 26 Dec 2026 |
| Data analysis page (16 EDA figures) | yes | yes | Day 6 six-month EDA | deployed; verified in the hosted app on 26 Dec 2026 |
| LangGraph graph | yes | yes | dry runs, 13 and 20 Dec 2026 | dry run only |
| Alert and Report agents with LLM | yes | yes | 6 LLM calls, 6 Dec 2026 | blocked by stale data |
| Drift Agent | yes | yes | 16 `drift_log` rows, 12 Dec 2026 (insufficient data) | dry run; not assessed |
| Retraining controller | yes | yes | one plan, `not_eligible` | **disabled** |
| Daily training schedule | **no** | — | — | **no** |
| Hourly GitHub workflow | yes | structure tested | dry-run passed, collect failed (13 Dec 2026) | **inactive** |
| CI workflow | yes | yes | owner checked the runs manually (statuses not recorded) | runs on push |
| Dashboard | yes | yes | screenshots, 20 Dec 2026 | deployed (invite-only) |

## Appendix B. Repository documents used as evidence

| Document | Content |
|---|---|
| [`progress.md`](progress.md) | daily log, issues, corrections, test results (master record) |
| [`final_submission_audit.md`](final_submission_audit.md) | end-to-end audit and re-scoring, 20 Dec 2026 |
| [`backfill_report.md`](backfill_report.md) | backfill rows and quality |
| [`eda_summary.md`](eda_summary.md), [`eda/`](eda/) | EDA statistics and figures |
| [`training_results.md`](training_results.md) | registry-set results (3,496 rows) |
| [`model_comparison.md`](model_comparison.md) | five-family comparison (1,166 origins) |
| [`registry_decisions.md`](registry_decisions.md) | champion registration |
| [`training_pipeline.md`](training_pipeline.md), [`retraining.md`](retraining.md) | training hardening and retraining controller |
| [`forecast_correctness.md`](forecast_correctness.md), [`inference.md`](inference.md) | future curve and inference layer |
| [`explain/`](explain/) | SHAP and LIME outputs |
| [`agent_graph.md`](agent_graph.md), [`drift_monitoring.md`](drift_monitoring.md) | graph and drift design |
| [`hourly_workflow.md`](hourly_workflow.md), [`ci_cd.md`](ci_cd.md) | automation |
| [`dashboard.md`](dashboard.md), [`deployment.md`](deployment.md), [`screenshots/`](screenshots/) | dashboard and deployment |
| [`gap_recovery_report.md`](gap_recovery_report.md), [`data_recovery_verification.md`](data_recovery_verification.md) | gap recovery |
| `logs/agent_call_log.jsonl`, `logs/agent_decision_log.jsonl`, `logs/drift_log.jsonl`, `logs/retrain_log.jsonl` | local agent logs (git-ignored; counts quoted in Section 20) |
