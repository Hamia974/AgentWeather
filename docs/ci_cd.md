# CI/CD, tests and dependencies (Day 23)

## Two separate workflows

| | `ci.yml` | `hourly_pipeline.yml` (Day 22) |
|---|---|---|
| Purpose | check the code | run the system |
| Starts on | push to `main`, pull request, manual | schedule (only when `AGENTWEATHER_MODE` is set), manual |
| Secrets | none | yes |
| Hopsworks | never contacted | reads; writes in `collect` and `live` |

## What CI checks

| Job | Steps |
|---|---|
| Compile and lint | `compileall` (every file parses), then `ruff` with the `E9` and `F` rules: undefined names, unused imports and variables. No style rules. |
| Offline tests (full install) | installs `requirements.txt` on a clean machine, `pip check`, `pip list`, all test modules; the report is kept 14 days as the artifact `test-report-<run id>` |
| Clean install of the hourly requirements | installs only `requirements-hourly.txt`, without a cache, and runs the tests of the hourly path |
| Clean install of the dashboard requirements (Day 28) | installs only `dashboard/requirements.txt`, without a cache, `pip check`, and runs the dashboard tests: the same packages as the hosted dashboard |

The result table appears on the run page. A failing module also prints its last 40 lines in the log.

## The test runner

`python -m src.ci.run_tests` finds every `*_test.py` in `src/` and `dashboard/`, so a new test file needs no registration. Options: `--only TEXT` (repeatable), `--jobs N`, `--report-dir DIR` (`junit.xml`, `summary.md`, one log per module).

Why the tests cannot touch production:
- `src/ci/offline_guard.py` blocks every non-local connection made through Python sockets, which includes the Hopsworks login. An attempt fails the module even when the code under test catches the error.
- API keys are set to empty in each test process, so a local `.env` is not used either.
- `RETRAIN_ENABLED=false` and `AGENTWEATHER_MODE=off`.

The guard does not cover libraries that open connections in C code (for example Kafka) or child processes started by a test. Those would still need a Hopsworks login, which is blocked, and a key, which is empty.

| Area | Test modules |
|---|---|
| Data sources and validation | `fetch_test`, `feature_store_test`, `training_test`, `targets_test`, `fill_gaps_test` |
| Feature engineering | `pipeline_test` |
| Forecast and inference | `forecast_test`, `inference_layer_test`, `inference_test`, `registry_test`, `lstm_test` |
| Agents and drift | `alert_test`, `report_test`, `graph_test`, `drift_test` |
| Retraining | `retrain_test` |
| Hourly workflow errors | `hourly_test` (fake processes), `process_test` (real processes) |
| Explainability | `explain_test` |
| Dashboard | `dashboard_test`, `forecast_page_test`, `monitor_page_test` |
| CI itself, pinned versions, all imports | `ci_test` |

## Dependencies

| File | Content |
|---|---|
| `requirements-hourly.txt` | direct packages of the hourly run, exact versions |
| `requirements.txt` | the file above + matplotlib, statsmodels, torch, shap, lime, streamlit, altair |
| `requirements-ci.txt` | ruff |
| `dashboard/requirements.txt` | Day 28: what the deployed dashboard installs (Streamlit, Altair, pandas, NumPy, SciPy, scikit-learn, joblib, python-dotenv, requests, hopsworks) |
| `constraints.txt` | exact versions of every direct and indirect package |

Install with `pip install -r requirements.txt -c constraints.txt` on Python 3.12.

To change a version:
1. Install the new version in the local `.venv`, run `pip check` and `python -m src.ci.run_tests`.
2. Update the line in the requirements file and in `constraints.txt` (`ci_test` fails when they differ).
3. Push to a branch and let CI confirm the clean install on Linux.

Take care with two packages:
- **scikit-learn:** the registered champions were saved with 1.9.1. Another version may load them with warnings or not at all.
- **hopsworks:** pinned to 5.2.3, the version used for all local reads and writes. Before the pin, GitHub installed whatever was newest. An upgrade needs a read-only check first, then approval for a write.

## Deployment

There is no separate deployment step for the pipeline: GitHub Actions runs the code that is on `main`. The dashboard is deployed separately, on Streamlit Community Cloud, which also follows `main` (`docs/deployment.md`).
1. Push to a branch, open a pull request, wait for a green CI.
2. Merge to `main`.
3. Run the hourly workflow manually in `dry-run` mode and read its summary.
4. Only with approval: set `AGENTWEATHER_MODE`.

CI does not block a direct push to `main`; that needs a branch protection rule in the GitHub settings.

## Rollback

| Problem | Action |
|---|---|
| A scheduled run misbehaves | set `AGENTWEATHER_MODE` to `off` (stops new scheduled runs) and cancel a running job on the Actions page. Cancelling does not stop a Hopsworks job that has already started. |
| Bad code on `main` | `git revert <commit>` and push. Never force-push. |
| A dependency breaks the install | revert the commit that changed the version files |
| A bad champion model | the newest registry version is the champion. Every older version stays in the registry. Removing or replacing a version changes production and needs approval. |
| Wrong rows in a feature group | stop the schedule first. An insert overwrites rows with the same key, so do not "fix" data by re-running a backfill. |
