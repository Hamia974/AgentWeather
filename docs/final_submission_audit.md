# Final submission audit

Audit date: 2026-12-20, first version at `a04ba52`. **Revised the same day** after the owner's corrections: the dashboard was deployed and checked, and GitHub CI was checked manually. The documentation gaps found by the first version have been closed (README, diagrams, screenshots, references). The revisions are marked "Revised".
Method: the code, tests, saved model files, workflows and documents were read and checked directly. The progress log was used only as a record of past live runs, and every such claim below says so. Nothing was written to Hopsworks, the Model Registry or GitHub. No collection, training, retraining or registration was run.

> **Correction and update (2026-12-25).** Two dated notes; the original text below is kept unchanged.
> - **Ledger dates (correction).** Row 9 and section 5 say ledger forecasts were "written on 3–6 Dec". A read-only export of `forecast_ledger` (192 rows) shows that every row was saved on 6 Dec 2026. The 184 rows of `bootstrap-202612060533` have input data hours from 3 Dec 08:00 to 4 Dec 06:00 UTC but were computed on 6 Dec 05:35 UTC, about 48 hours later: they are a retrospective historical forecast reconstruction with the saved Ridge and Random Forest v1 models, not forecasts available at the time of their data. They cover 23 of 24 target hours (4 Dec 07:00 UTC is missing). The only run computed when its data was new (`202612060543`, input 6 Dec 05:00 UTC) has 8 rows, one hour, all naive fallbacks.
> - **Dashboard coverage (update).** Row 19 lists three pages. On 25 December 2026 three additions were built and tested locally, and they are **not yet deployed**: a Past forecasts page (the ledger runs above, labelled as a retrospective reconstruction, with input, computation and target times; it needs a working Hopsworks read), a Data analysis page (the 16 EDA figures, with the six-month limitation), and the single saved LIME explanation next to SHAP on the Monitoring page. The live forecast stays hidden while observations are more than 3 hours old. Test results: `docs/report.md`, Section 19.3, and `docs/progress.md`, entry of 2026-12-25.
> - **Deployment (update, 2026-12-26).** The additions in the previous bullet were committed (`70eb69d`; GitHub CI run 9 passed all four jobs), deployed, and verified by the owner in the hosted app on 26 December 2026, so "not yet deployed" there no longer applies. The hosted app now has five pages. Nothing else in this audit changes: Hopsworks writes are still blocked, the live forecast stays hidden while observations are more than 3 hours old, the Past forecasts page needs a working Hopsworks read, the EDA covers six months, and LIME is one saved historical explanation.

---

## 1. Overall completion assessment

**Verdict (Revised): Ready for submission with documented limitations.**

- **Engineering (Days 1–28).** Implemented and tested. Each component has run against the real services at least once.
- **Deployment.** The dashboard is deployed at <https://agentweather-yvse6i9hmynqopewomxv6j.streamlit.app/> and was checked by the owner (section 6).
- **System testing and documentation (Days 29–30).** Done:
  - `README.md` has an overview, architecture and workflow diagrams, results, setup, a demonstration checklist, limitations and references;
  - 8 genuine screenshots are in `docs/screenshots/`;
  - this audit serves as the end-to-end test report.
- **The documented limitation.** The external Hopsworks write failure has blocked fresh data since 13 December 2026. The live system therefore shows old data and hides the forecast. This is an operational limitation of the platform, not missing implementation (section 7). It is stated openly in the README, in `docs/progress.md` and here.

*First version (kept for the record):* the verdict was "Not ready yet", because the README was two lines long, the diagrams, screenshots and references were missing, and the hosted URL and CI check were not recorded. Those items have since been completed or recorded (section 9).

---

## 2. Feature-by-feature status

Legend:
- **Implemented:** the code exists in the repository.
- **Tested:** covered by the offline test suite.
- **Live-verified:** ran successfully against the real service. The evidence is a dated entry in `docs/progress.md`, or a check made during this audit or on Day 28.
- **Now:** whether it can run today.

| # | Feature | Code | Implemented | Tested | Live-verified | Now |
|---|---|---|---|---|---|---|
| 1 | Hourly ingestion from OpenWeather, AQICN and Open-Meteo | `src/features/fetch_data.py`, `fuse.py` | Yes | Yes (`fetch_test`, `pipeline_test`) | Yes: live AQICN hours in `raw_observations` (6 and 13 Dec) | API fetch works; **saving is blocked** (Hudi) |
| 2 | Imputation and feature engineering | `impute.py`, `engineer.py`, `schema.py` | Yes | Yes (`pipeline_test`, `targets_test`) | Yes (backfill, hourly runs) | Yes, offline |
| 3 | Two-year historical backfill (Open-Meteo / CAMS) | `history.py`, `backfill.py` | Yes | Indirectly | Yes: about 17.5k rows in Hopsworks (`docs/backfill_report.md`) | Not re-run (it would overwrite rows) |
| 4 | Gap recovery with overlap protection | `fill_gaps.py` | Yes | Yes (`fill_gaps_test`) | Yes: approved `--apply` runs on 11–13 Dec (`docs/data_recovery_verification.md`) | **Writes blocked**; `--verify` (read) works |
| 5 | Hopsworks Feature Store (`raw_observations`, `weather_features` v2) | `feature_store.py` | Yes | Yes (`feature_store_test`, with test doubles) | Yes: reads and writes until 13 Dec; reads re-checked on 18 Dec | **Reads work, writes fail** |
| 6 | EDA | `src/eda/run_eda.py`, `docs/eda/`, `docs/eda_summary.md` | Yes | No test | n/a (offline) | Yes. Covers 2026-06-06 to 2026-12-03 only, not the full 2 years |
| 7 | Five model families: naive, Ridge, Random Forest, SARIMAX, LSTM | `src/training/` | Yes | Yes (`training_test`, `lstm_test`); SARIMAX has no test | n/a (offline training) | Yes, offline |
| 8 | Model selection and Hopsworks Model Registry (8 champions, v1) | `select_best.py`, `registry.py`, `champions.py` | Yes | Yes (`registry_test`) | Yes: 8 models registered on 4 Dec; loaded from the registry on 18 Dec ("8 of 8 ready") | Reads work |
| 9 | Forecast job and Forecast Ledger | `forecast.py`, `run_forecast.py`, `ledger.py` | Yes | Yes (`forecast_test`) | Yes: ledger rows written on 3–6 Dec | **Ledger writes blocked**; forecast hidden because the data is more than 3 h old |
| 10 | Reusable inference layer | `src/forecast/inference.py` | Yes | Yes (`inference_layer_test`, `inference_test`) | Yes: Hopsworks model source on Days 26 and 28 | Yes |
| 11 | SHAP and LIME explanations | `src/explain/explain.py`, `docs/explain/` | Yes | Yes (`explain_test`) | n/a (offline, on the registry models) | Yes |
| 12 | Alert Agent (rules decide, LLM words it, number check, template fallback) | `alert_agent.py`, `alert_rules.py`, `llm.py` | Yes | Yes (`alert_test`) | Yes: 2 published alerts in Hopsworks (6 Dec); Groq calls in `logs/agent_call_log.jsonl` | Skips publishing: data too old (correct) |
| 13 | Weather Report Agent | `report_agent.py` | Yes | Yes (`report_test`) | Yes: 1 report in `weather_reports` (Pre-Day-15 audit) | Same as above |
| 14 | Drift Agent (PSI data drift, RMSE-ratio model drift) | `drift_agent.py` | Yes | Yes (`drift_test`) | Yes: live `drift_log` upload on 13 Dec | Runs, but reports "not assessed: not enough data" (needs 72 live hours) |
| 15 | LangGraph orchestration (8 nodes, conditional routing) | `graph.py`, `state.py` | Yes | Yes (`graph_test`) | Yes: dry runs on fresh data (Day 19); records in `agent_decision_log` | Dry runs work; live graph runs were never approved |
| 16 | Controlled retraining (disabled by default) | `retrain.py` | Yes | Yes (`retrain_test`, including real training on synthetic data) | Plan-only run on 13 Dec (not eligible). Live training and registration **never exercised**, on purpose | Disabled (`RETRAIN_ENABLED` not set) |
| 17 | Hourly GitHub Actions workflow | `.github/workflows/hourly_pipeline.yml`, `src/workflow/hourly.py` | Yes | Yes (`hourly_test`, `process_test`) | Manual `dry-run` passed on GitHub (run 49125339645, owner-reported). Manual `collect` failed on the Hudi error | Inactive (`AGENTWEATHER_MODE` unset) |
| 18 | CI workflow (lint, full install, clean installs, tests) | `.github/workflows/ci.yml`, `src/ci/` | Yes | Yes (`ci_test`) | Revised: the owner checked the GitHub Actions results manually on 2026-12-20; job-level results were not supplied to the auditor (section 5) | Runs on every push |
| 19 | Streamlit dashboard: Overview, Forecast, Monitoring | `dashboard/` | Yes | Yes (4 dashboard test modules, including real-page runs) | Yes, locally: live read of features, registry and 6 of 7 agent tables on 18 Dec | Shows "data is old", with the forecast hidden |
| 20 | Deployment on Streamlit Community Cloud | `dashboard/requirements.txt`, `hosting.py`, `docs/deployment.md` | Yes | Yes (`hosting_test`, clean install, fresh clone) | Revised: deployed and checked by the owner on 2026-12-20; the hosted configuration was reproduced by the auditor (section 6) | Deployed; shows old data with the forecast hidden |

---

## 3. Evidence from code and tests

**Offline test suite, run during this audit:**

    python -m src.ci.run_tests --jobs 3
    24 passed, 0 failed, 24 modules

The suite blocks the network and empties the API keys (`src/ci/offline_guard.py`). On Day 28 the same 24 modules also passed in a fresh clone without `.env`, `data/`, `logs/` or `models/`.

**Coverage.** Every source module is referenced by a test except three:
- `src/eda/run_eda.py` (produces EDA figures);
- `src/training/train_sarimax.py` (comparison only; SARIMAX is never registered);
- `src/utils/hopsworks_client.py` (the login wrapper; always replaced by test doubles).

None of the three is on the hourly or dashboard path.

**Model evaluation claims, checked against the saved models.**

The saved champions in `models/registry_upload/` match `docs/registry_decisions.md` and `docs/training_results.md`:
- same model type per metric;
- training range 2024-12-05 to 2026-07-09;
- validation range 2026-07-10 to 2026-12-03;
- same naive baseline RMSE.

During the audit the champions were re-scored on the validation period of the cached data. This was read only, with no training:

| Metric | Model | Recorded RMSE (Day 7, 3,496 rows) | Re-scored RMSE (audit, 3,528 rows) | Naive RMSE | Beats naive |
|---|---|---|---|---|---|
| aqi | Ridge | 25.033 | 25.028 | 26.541 | Yes |
| temp | Ridge | 1.442 | 1.446 | 1.516 | Yes |
| precip | Random Forest | 0.716 | 0.713 | 0.978 | Yes |
| rain_prob | Ridge (AUC 0.805 → 0.794) | 0.246 | 0.247 | 0.328 | Yes |
| humidity | Ridge | 6.966 | 7.026 | 7.291 | Yes |
| uv_index | Random Forest | 0.517 | 0.515 | 0.552 | Yes |
| wind_speed | Ridge | 0.747 | 0.748 | 0.930 | Yes |
| wind_dir | Ridge | 70.427 | 70.471 | 76.091 | Yes |

The claims are reproducible within about 1%. The small differences come from 32 extra validation hours recovered into the cache after Day 7.

Two points to state clearly in the final report:
1. `docs/model_comparison.md` (five families) is scored on **1,166 common forecast origins**. `docs/training_results.md` and the registry are scored on **3,496 validation rows**. The numbers therefore differ slightly between the two documents; neither is wrong.
2. SARIMAX had the lowest RMSE for `uv_index` in the five-model comparison (0.476), but registration chooses only between Ridge and Random Forest (`select_best.py`). The UV champion is therefore Random Forest. Explain this as a design choice: SARIMAX and LSTM are harder to serve and retrain. Do not present Random Forest as the overall best UV model.

The improvements over the naive baseline are honest but modest for AQI, temperature and humidity (5–6%), and larger for precipitation, rain probability and wind speed (20–27%).

**Architecture against code.**
- The graph nodes and conditional edges in `src/agents/graph.py` (lines 233–242) match the Mermaid diagram in `docs/agent_graph.md`.
- The hourly workflow runs only on manual start or when `vars.AGENTWEATHER_MODE` is set (`hourly_pipeline.yml`, line 35).
- Retraining requires `RETRAIN_ENABLED=true` (`retrain.py`).
- The dashboard has no writer imports (checked by `dashboard_test`).

**Security.**
- No `.env`, `secrets.toml`, `data/`, `models/` or `logs/` file is tracked, and none appears in the git history.
- A scan of the tracked files for key-like strings found only `gsk_test`, a placeholder in `alert_test.py`.
- `.env.example` and `.streamlit/secrets.toml.example` contain names only.
- CI receives no secrets. The dashboard shows only a category of failure, never the error text.

---

## 4. Architecture and technology stack

```
 OpenWeather ─┐                                        ┌─ Hopsworks Model Registry (8 champions)
 AQICN ───────┼─ fetch → fuse → impute → engineer ─────┤
 Open-Meteo ──┘   (hourly, src/features)               └─ Feature Store: raw_observations, weather_features
                        │                                         │
                        ▼                                         ▼
          GitHub Actions (hourly, gated)          inference layer (src/forecast/inference.py)
                        │                                         │
                        ▼                                         ▼
   LangGraph: load_data → forecast → record_forecast → alert → plan_report → report → drift → finish
                        │                      │                 │                  │
                 forecast_ledger         alerts (Groq LLM)  weather_reports    drift_log → retrain (disabled)
                        └──────────────── agent logs (decision / call / failure) ─────────┘
                                                  │
                               Streamlit dashboard (read only; Streamlit Community Cloud)
```

| Layer | Technology |
|---|---|
| Language and runtime | Python 3.12; dependencies pinned in `constraints.txt` |
| Data sources | OpenWeather (weather and air pollution), AQICN (station AQI), Open-Meteo (weather, UV, CAMS air quality, archive) |
| Feature store and registry | Hopsworks 5.2.3 (HUDI offline feature groups, Model Registry) |
| Models | scikit-learn 1.9.1 (Ridge, Random Forest), statsmodels (SARIMAX), PyTorch (LSTM) |
| Explainability | SHAP, LIME |
| Agents | LangGraph; Groq API (`openai/gpt-oss-20b`) for wording only, with template fallbacks |
| Automation | GitHub Actions (CI; hourly pipeline, inactive) |
| Dashboard | Streamlit 1.68, Altair; hosted on Streamlit Community Cloud |

---

## 5. Testing and validation results

| Check | Result | Evidence |
|---|---|---|
| Offline suite, project | 24/24 passed | run during this audit |
| Offline suite, fresh clone without local data or secrets | 24/24 passed | Day 28 |
| Clean install of `dashboard/requirements.txt` | passed twice, `pip check` clean (one earlier failure not reproducible) | Day 28 |
| Champion metrics reproducible | yes, within about 1% | section 3 |
| Hopsworks reads (features, registry, agent tables) | worked on 18 Dec; one table (`weather_reports`) timed out | Day 28 |
| Hopsworks writes | worked until 13 Dec, then failed (Hudi) | Day 22 follow-up |
| Hourly workflow on GitHub | manual `dry-run` passed; `collect` failed on the Hudi error | owner-reported, Day 22 follow-up |
| **CI on GitHub** | Revised: the owner checked the GitHub Actions results manually on 2026-12-20. The job-level results were not supplied, so this audit does not state which jobs passed. The auditor cannot read them: the repository is private (the GitHub API returns 404 without login) | owner's manual check |
| Offline suite after the documentation changes | **24 passed, 0 failed, 24 modules** | run on 2026-12-20 |
| Data fetch from the three APIs (no writes) | AQICN, OpenWeather and Open-Meteo all answered (2026-12-20 17:00 UTC) | `fetch_data` |
| Replay forecast with the saved models | status `ok`, 24 of 24 hours, 8 of 8 outputs from the models | `inference --offline --models snapshot --as-of 2026-12-13T08:00` |
| Agent graph dry run | stale data routed to drift only; nothing written to Hopsworks | `graph --dry-run --no-llm --offline --local` |
| Dashboard layout | 1400 and 390 px, light and dark: no overflow, no browser errors | Day 28 (local) |

Not tested end to end: a full hourly `live` cycle (collect → graph with live writes) has never run. It was never approved, and writes have been blocked since 13 Dec.

---

## 6. Deployment status

- **Prepared and tested:** the configuration, the secrets bridge, minimal requirements, the CI clean-install job and the guide (`docs/deployment.md`).
- **Hosted app (Revised):** deployed at <https://agentweather-yvse6i9hmynqopewomxv6j.streamlit.app/>.
  - **The owner's check (2026-12-20):**
    - the Overview and Forecast pages load, and the Monitoring page is deployed;
    - live mode is active and reports old data from 13 December 2026;
    - the forecast is hidden;
    - the model information of all champions loads;
    - no raw errors or secrets are shown.
  - **The auditor's check:** the URL redirects to Streamlit's sign-in page, because the app is shared by invitation, so the auditor could not open the hosted app itself. The same commit was run in the hosted configuration instead: a fresh clone, only `dashboard/requirements.txt`, no local data, logs or models, and a Hopsworks key. Result:
    - live features read;
    - 8 of 8 registry models loaded;
    - agent records read;
    - "data is old" and "forecast hidden" shown.

    These captures are in `docs/screenshots/`.
  - Day 28 is now **Completed** in `docs/progress.md`, and the data-collection limitation is recorded separately.
  - For examiners: invite them as viewers, or make the app public (App settings → Sharing).
- **Cosmetic issues seen in the deployed version** (no code changes were approved, so both are unchanged):
  - the axis of the "How much better than the simple rule" chart (Monitoring, Models) shows `1e+1, 2e+1, 3e+1` instead of 10, 20, 30;
  - the Monitoring source line says "Records from Hopsworks and this computer" even when there is no logs folder.
- **What a working hosted app should show today:**
  - live mode: badge "Live, data is old", notices "The data is old" and "The forecast is hidden";
  - charts of the last observed hours up to 13 Dec 19:00 (Pakistan time);
  - Models "8 of 8 ready";
  - the Monitoring page with the Hopsworks agent records.

  Demo data or "Hopsworks did not accept the API key" would mean the secret is wrong.

---

## 7. Known limitations

**The Hopsworks write failure.**
- Since 13 December 2026, inserts into `raw_observations` v2 fail inside Hopsworks' Hudi job: `HoodieUpsertException` → `ArrayIndexOutOfBoundsException: Index 9 out of bounds for length 7` in `HoodieMetadataPayload`, Hudi's internal `column_stats` metadata.
- An insert a few minutes earlier succeeded, and the schema did not change. The evidence therefore points to the platform's metadata table, not to the project's data. Hopsworks support has been contacted and has not confirmed a fix.
- No repair was attempted, because changing schemas, versions or Hudi settings could damage production data.

**What works:**
- every Hopsworks read (features, registry, agent tables);
- API fetching;
- offline training, evaluation and explanations;
- the inference layer;
- agent dry runs;
- the dashboard in all modes;
- CI-style offline tests.

**What is blocked:** saving new observations and features, and therefore ledger, alert, report and log writes in live runs. The hourly schedule stays off.

**Why the forecasts are hidden.**
- The newest stored observation is from 13 Dec 2026, 14:00 UTC.
- The forecast curve requires data less than 3 hours old (`forecast.future_curve` returns `stale_data`), so the dashboard and the agents refuse to forecast. This rule exists on purpose: a forecast from 5-day-old inputs would be presented as current while being wrong.
- It does not mean forecasting is missing:
  - the same code produces full 24-hour curves in replay mode and in the offline tests;
  - the champions score above the naive baseline on validation data (section 3);
  - ledger forecasts were written live on 3–6 Dec.

**Features that need fresh data or external services:**
- live current conditions;
- the live 24-hour forecast;
- new alerts and reports;
- drift assessment (≥ 72 genuine live hours for data drift, ≥ 24 resolved forecasts for model drift; currently "not assessed: not enough data");
- model-drift-triggered retraining;
- the dashboard's "recent error" figures.

**Other limitations:**
- AQICN (station) and CAMS (modelled) AQI disagree. The backfill uses CAMS and live hours use AQICN, so AQI data drift is alert-only.
- The EDA covers 6 months (June to December 2026), not the 2-year backfill used for training.
- Gains over the naive baseline are small for AQI, temperature and humidity.
- Live retraining and registration were never exercised (disabled by design).
- Streamlit Community Cloud apps sleep when unused, so the first visit is slow.

---

## 8. Submission readiness

Revised: the status after the documentation work of 2026-12-20.

| Required item | Present? | Where |
|---|---|---|
| Professional README (overview, features, technologies, setup) | Yes | `README.md` |
| System architecture diagram | Yes | `README.md`, "System architecture" (Mermaid; matches the modules and the read/write paths in the code) |
| End-to-end workflow diagram | Yes | `README.md`, "End-to-end workflow" (hourly stages of `src/workflow/hourly.py` and the routing of `src/agents/graph.py`) |
| Data pipeline explanation | Yes | `README.md`, "Data pipeline"; `CLAUDE.md`; `docs/backfill_report.md`, `docs/data_recovery_verification.md` |
| Model comparison and evaluation | Yes | `README.md`, "Models and evaluation" (the two evaluation sets kept apart; the UV/SARIMAX choice explained); `docs/model_comparison.md`, `training_results.md`, `registry_decisions.md` |
| Multi-agent architecture and responsibilities | Yes | `README.md`, "Multi-agent system"; `docs/agent_graph.md`, `drift_monitoring.md`, `retraining.md` |
| Explainability results | Yes | `docs/explain/` |
| Dashboard screenshots | Yes | `docs/screenshots/`: 8 genuine captures (live and replay, desktop and phone, light and dark) |
| Deployment instructions and hosted URL | Yes | `README.md`, "Deployment"; `docs/deployment.md` |
| Testing summary | Yes | `README.md`, "Testing"; sections 3 and 5 of this audit; Day 29 entry in `docs/progress.md` |
| Limitations and future improvements | Yes | `README.md`; section 7 of this audit |
| References and dataset acknowledgements | Yes | `README.md`, "References and acknowledgements" (Open-Meteo under CC BY 4.0, CAMS, WAQI/AQICN, OpenWeather, US EPA AQI, SHAP, LIME, scikit-learn, statsmodels, PyTorch, LSTM) |
| Demonstration steps | Yes | `README.md`, "Demonstration checklist" (commands verified on 2026-12-20) |
| Notebooks | No (`notebooks/` empty) | not required by the roadmap |
| Clean repository | Yes | no secrets, data, models or logs tracked |

---

## 9. Remaining mandatory actions

Revised. The mandatory documentation actions of the first version are done:
- the README;
- the architecture and workflow diagrams;
- the screenshots;
- the references;
- recording the hosted URL and the owner's CI check.

**Still for the owner before submission:**
1. **Give the examiners access to the dashboard.** It is shared by invitation, so either invite them as viewers or make it public (App settings → Sharing). Otherwise they will see a Streamlit sign-in page.
2. **In the written report,** state the Hopsworks limitation as in section 7. Use the two evaluation sets and the UV/SARIMAX explanation as in the README.
3. **Do not claim that all CI jobs passed** unless you saw that on the Actions page. If you did, adding the run number and its result to `docs/progress.md` would make the claim verifiable.

---

## 10. Optional improvements (can be postponed)

- Fix the two cosmetic dashboard issues in section 6 (the chart axis format and the source line). Each is a one-line change in `dashboard/charts.py` and `dashboard/monitor_page.py` or `records.py`, and needs approval.
- Tests for `train_sarimax.py` and `run_eda.py`.
- Recompute the EDA over the full 2-year backfill.
- A `LICENSE` file, if the repository will be made public.
- After Hopsworks fixes the write problem (not before, and only with approval): resume collection, run one approved live graph cycle, and let drift assessment accumulate 72 live hours.
