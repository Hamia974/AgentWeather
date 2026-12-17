# Hourly GitHub Actions workflow (Day 22)

Files:
- `.github/workflows/hourly_pipeline.yml`: the schedule and environment; kept thin;
- `src/workflow/hourly.py`: the order, retries, timeouts and logs;
- `src/workflow/hourly_test.py`: offline tests;
- `requirements-hourly.txt`: the dependencies the hourly run needs (exact versions, installed with `constraints.txt`; see `docs/ci_cd.md`).

## What runs, in order

| # | Stage | `dry-run` | `collect` | `live` | Tries | Timeout |
|---|---|---|---|---|---|---|
| 0 | preflight | the required secrets exist (names only) | same | same | 1 | – |
| 1 | `fill_gaps` | plan only | `--apply` | `--apply` | 3 | 20 min |
| 2 | collect | `fetch_data` (no writes) | `run_pipeline --wait --keep-existing --require-live` | same as collect | 3 | 15 min |
| 3 | agents (LangGraph) | `graph --incremental --dry-run` | `--dry-run` | writes: ledger, alerts, report, logs, drift log | 2 / 2 / **1** | 25 min |
| 4 | retrain plan | only if drift requested it: `retrain` (plan mode) | same | same | 1 | 20 min |

Why this order and these rules:
- **Gap recovery runs before the pipeline.** Missed scheduled runs (GitHub may delay or drop them) are filled with modelled Open-Meteo/CAMS data for the last 48 h. `fill_gaps` stops at the last complete hour, so it never touches the hour that `run_pipeline` is about to collect.
- **`run_forecast` is not a separate stage.** The graph's `forecast` and `record_forecast` nodes do the same work, and the ledger must have one writer per hour (`record_forecast` validates rows and skips existing keys).
- **`run_pipeline` safety flags (new, opt-in):**
  - `--wait` makes a failed Hopsworks insert job fail the stage instead of failing silently in the background;
  - `--keep-existing` never overwrites an hour already in `raw_observations` (for example after a retry), and if that cannot be checked it writes nothing;
  - `--require-live` saves the row only if AQICN or OpenWeather answered. Otherwise it raises `SourceUnavailable` (retried), and `fill_gaps` recovers the hour in a later run.
- **Retries only for temporary errors:** timeouts, connection errors, 429/5xx, "Deadline Exceeded", Kafka/RPC errors, `SourceUnavailable`. A permanent error (for example `fill_gaps` "Refusing to overwrite") is not retried. Waits grow: 30 s, then 60 s.
- **The live graph is never retried,** so alerts and reports are not sent twice.
- **A failure is never silent.** Every stage's output goes to `logs/hourly/<run_id>/<stage>.log`. A summary goes to `summary.json` and `summary.md` and is also shown on the GitHub run page. Any failed stage makes the run exit with code 1, which marks the workflow run red.
- **The graph still runs after a failed collection.** It then sees old data (`stale_data`, newest row > 3 h old), skips alerts and the report, and records nothing in the ledger. It does not publish an old forecast as new.
- **Retraining stays disabled.**
  - The workflow sets `RETRAIN_ENABLED=false`.
  - The runner runs `retrain` only in plan mode and never passes `--execute` or `--register`; the tests check this.

## Filtered Hopsworks reads

- `graph --incremental` keeps `data/features_cache.csv` plus `features_cache.meta.json`. It reads only the rows from (newest cached hour − 72 h); a full read happens when there is no cache or the last full read is more than 7 days old (`training/data.load_features_incremental`).
- The workflow keeps the cache between runs with `actions/cache` (one entry per day).
- Measured on 2026-12-13:
  - a full read took 63 s for 17,745 rows;
  - an incremental read took 5 s for 73 rows;
  - the merged frame has the same timestamps as a full read, numbers equal to 6e-14 (CSV round trip) and identical imputation flags.
- `fill_gaps` and `run_pipeline` already read only time windows (Day 15).

## Activation

The workflow file alone does nothing on its schedule. Scheduled runs are **skipped** until the repository variable `AGENTWEATHER_MODE` is set to `dry-run`, `collect` or `live`. To activate it:

1. Add the secrets: GitHub → the repository → Settings → Secrets and variables → Actions → **Secrets** → New repository secret.

   | Secret | Required | Used by |
   |---|---|---|
   | `HOPSWORKS_API_KEY` | yes | every stage |
   | `OPENWEATHER_API_KEY` | yes | collect |
   | `AQICN_API_KEY` | yes | collect |
   | `GROQ_API_KEY` | no (without it the agents use template text) | agents |
   | `HOPSWORKS_PROJECT` | no | Hopsworks login |
   | `GROQ_MODEL` | no (default `openai/gpt-oss-20b`) | agents |
   | `ALERT_WEBHOOK_URL` | no | drift agent |

   Paste each value only into GitHub's secret form. Never put it in a file, a commit or an issue. GitHub masks secret values in its logs, and the runner also replaces any secret value with `***NAME***` in the saved logs.
2. Test with a manual run: Actions → Hourly pipeline → Run workflow → mode `dry-run`. Check the summary and the `hourly-logs-<run id>` artifact.
3. Enable the schedule: Settings → Secrets and variables → Actions → **Variables** → `AGENTWEATHER_MODE`:
   - `collect` writes data hourly;
   - `live` also writes the agent outputs.

   Set it back to `off` (or delete it) to stop.

Other settings:
- **Concurrency:** one run at a time (`group: hourly-pipeline`, no cancelling of a running write).
- **Job timeout:** 55 minutes.
- **Permissions:** `contents: read`.
- **Logs:** kept 14 days as artifacts.

## Run locally

```
python -m src.workflow.hourly --mode live --plan          # print the stages, run nothing
python -m src.workflow.hourly --mode dry-run --no-llm     # reads only
python -m src.workflow.hourly_test                        # offline tests
```

Local runs read `.env`. Without `--mode`, the mode comes from `AGENTWEATHER_MODE`, and when that is unset nothing runs.
