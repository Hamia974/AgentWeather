# Dashboard deployment (Day 28)

The Streamlit dashboard (`dashboard/app.py`) runs on **Streamlit Community Cloud** and is deployed from the `main` branch of the GitHub repository.

**Hosted URL:** <https://agentweather-yvse6i9hmynqopewomxv6j.streamlit.app/>. The app is shared by invitation (visitors sign in to Streamlit). It was deployed by the owner and checked by the owner on 2026-12-20; see `docs/progress.md`, Day 28 update. Hosting does not change what the dashboard does: it only reads, it never writes to Hopsworks, and it never runs agents, the pipeline, training or registration. Deploying the dashboard is separate from the hourly workflow, which stays inactive.

## Choice of platform

| | Streamlit Community Cloud | Hugging Face Spaces | Render (free web service) |
|---|---|---|---|
| Streamlit | made for it; `streamlit run` is the whole setup | supported, through a Docker Space | any web server; needs a start command and a port setting |
| Private GitHub repository | yes: deploys from it with a read-only deploy key after you authorise GitHub | no: the code has to be pushed to Hugging Face | yes, through the Render GitHub app |
| Secrets | "Secrets" box in the app settings (TOML), read as `st.secrets` | Space secrets, read as environment variables | environment variables |
| Dependencies | `requirements.txt` beside the entry point, else at the root; Python version chosen when deploying | Dockerfile or requirements | build command |
| Limits | free; resources are shared and not published as numbers; an unused app goes to sleep | free CPU Space; sleeps when unused | 512 MB, 0.1 CPU, sleeps after 15 minutes, slow cold start |
| Cost | free | free tier | free tier |

**Decision: Streamlit Community Cloud.** It runs the app as it is, deploys straight from the private repository on every push to `main`, and has a secrets store. The other two need a second copy of the code (Hugging Face) or extra server settings and less memory (Render). Nothing was migrated to another framework, and no server, container or database was added.

Sources (read 18 December 2026): Streamlit docs on [secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management), [dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), [Python version](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python) and [managing an app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app); [Hugging Face Spaces](https://huggingface.co/docs/hub/en/spaces-overview); [Render free tier](https://render.com/docs/free).

## What a deployment contains

| | In the deployment | Why |
|---|---|---|
| Code | the repository at `main` | |
| Packages | `dashboard/requirements.txt` only: Streamlit, Altair, pandas, NumPy, SciPy, scikit-learn 1.9.1, joblib, python-dotenv, requests, hopsworks 5.2.3 | Community Cloud uses the file beside the entry point first, so it never installs torch, statsmodels, SHAP or LangGraph |
| Settings | `.streamlit/config.toml` (theme), committed | no secrets in it |
| Secrets | `HOPSWORKS_API_KEY`, optionally `HOPSWORKS_PROJECT` and `AGENTWEATHER_DASHBOARD_MODE`, in the platform's secrets box | `dashboard/hosting.py` copies only these three names into the environment; any other name is ignored |
| `data/`, `logs/`, `models/` | **not included** (git-ignored) | generated files and private logs are not published |

**Models.** The local model snapshot (`models/registry_upload/`, 3 MB of scikit-learn files) is not committed: it is a generated copy of the registry. Live mode loads the 8 champions from the Hopsworks Model Registry and checks them, exactly as locally. Without Hopsworks every forecast is a labelled fallback ("same as the day before").

**Saved data.** There is no `data/features_cache.csv` on the server, so the mode "Saved data (replay)" is not offered there (`data.available_modes`). Locally, replay works as before.

**Logs.** There is no `logs/` folder on the server. The Monitoring page says so ("There is no logs folder here...") and shows only what the Hopsworks agent tables hold. It never fills the gap with invented records; the demo's invented records are labelled as such.

## What works in each mode

| Section | Hosted, live, Hopsworks answers | Hosted, no key, wrong key or Hopsworks too slow | Hosted, demo | Local, replay |
|---|---|---|---|---|
| Overview: conditions, data status, 24 h charts | last 96 h of `weather_features`; forecast from the registry champions when the data is under 3 h old | demo data with a notice saying why ("no Hopsworks API key is configured", "Hopsworks did not accept the API key", "Hopsworks did not answer in time" or "Hopsworks could not be reached") | invented, labelled | saved data at a chosen hour |
| Forecast page | as Overview | as Overview | invented, labelled | as before |
| Model facts (Forecast page, Monitoring "Models") | from the registry models | "Not recorded" or fallbacks | from the snapshot if present, else fallbacks | snapshot |
| Monitoring: agent runs, alerts, reports, drift, failures, LLM calls | the Hopsworks agent tables (`agent_decision_log`, `agent_call_log`, `agent_failure_log`, `drift_log`, `alerts`, `weather_reports`); a table that cannot be read is named | invented example records, labelled | invented, labelled | `logs/*.jsonl` |
| Monitoring: retraining runs | `retrain_log` (does not exist yet: nothing was registered), so "Not recorded" | as demo | invented | `logs/retrain_log.jsonl` |
| Monitoring: hourly pipeline runs | not available: the summaries are local files (`logs/hourly/`) | as demo | invented | local summaries |

**Pages added on 25 December 2026 (deployed; verified in the hosted app by the owner on 26 December 2026):**

| Section | Hosted, live, Hopsworks answers | Hosted, no key, wrong key or Hopsworks too slow | Hosted, demo | Local, replay |
|---|---|---|---|---|
| Past forecasts | `forecast_ledger` v1, read only, read at once; the bootstrap run is labelled a retrospective historical forecast reconstruction (23 of 24 hours, the missing hour left missing) | it still tries the ledger read (it is separate from the feature read); if that fails, the reason and no records (there is no offline copy) | read only when the visitor presses the button; needs a key | as demo |
| Data analysis | the 16 committed figures in `docs/eda/` and `docs/eda_summary.md`, with the six-month limitation | the same (files in git) | the same | the same |
| Monitoring "Models": LIME | the one saved explanation in `docs/explain/lime_latest.csv` (files in git); nothing is computed, and `lime` and `shap` are not installed | the same | the same | the same |

**Requires Hopsworks:** the Forecast Ledger records on the Past forecasts page, live features, the registry models (and so every model forecast and model fact on a server), and all real monitoring records on a server.

**Current state of the data.** Collection has stopped since 13 December 2026 (the Hopsworks write problem in `docs/progress.md`). Live mode therefore shows "The data is old" and hides the forecast, which is correct: it does not forecast from 5-day-old data.

## Deploy it (owner's steps)

Done once, by the repository owner, in a browser. Nothing here can be done from the code.

1. Go to <https://share.streamlit.io> and sign in with GitHub. Allow access to private repositories when GitHub asks (Community Cloud adds a read-only deploy key).
2. **Create app** and choose to deploy from a GitHub repository (an app from a private repository stays private until you share it):
   - Repository: `Hamia974/AgentWeather`, branch `main`
   - Main file path: `dashboard/app.py`
   - App URL: choose a name, for example `agentweather-lahore`
3. **Advanced settings:**
   - Python version: **3.12** (the version everything was tested with; changing it later means deleting and redeploying the app).
   - Secrets: paste the lines of `.streamlit/secrets.toml.example` and fill in the key:
     ```toml
     HOPSWORKS_API_KEY = "..."
     AGENTWEATHER_DASHBOARD_MODE = "live"
     ```
4. **Deploy.** The first build installs the packages (a few minutes). The app then opens; the first live read can take up to a minute.
5. **Sharing:** an app from a private repository is visible only to people you invite. Either invite viewers by email (App settings → Sharing), or make it public. Public is safe for the code (no secrets are shown) but lets anyone trigger cached read queries with your key.

After changing a secret, use **Reboot app** in the app menu: the settings are read when the app starts.

## The Hopsworks key

- Hopsworks API keys are limited by **scope**, not by read or write, so no key is strictly read-only. Create a **separate key for the dashboard** (Hopsworks → Account settings → API keys), with only the scopes the reads need, so that it can be revoked without touching the pipeline's key.
- The dashboard needs no other key: not OpenWeather, AQICN or Groq. Do not paste them into the secrets box (they would be ignored anyway).
- The key is never written to the repository, the logs or the page. A failure message on the page names only the kind of problem, never the error text.
- To revoke: delete the key in Hopsworks, then remove it from the app's secrets. The app falls back to the labelled demo.

## Verification

Before deployment (18 December 2026, Windows, Python 3.12; details in `docs/progress.md`, Day 28):

| Check | Result |
|---|---|
| All offline tests | 24/24 in the project and in a fresh clone |
| Clean install of `dashboard/requirements.txt` with `constraints.txt` | passes, `pip check` clean (also in CI: job "Clean install of the dashboard requirements") |
| Dashboard tests in that minimal install, from a fresh clone without `.env`, `data/`, `logs/`, `models/` | 4/4 |
| App started from the clone with no key | demo with "no Hopsworks API key is configured"; replay not offered |
| App with a fake key from `.streamlit/secrets.toml` | the key reached the app through the secrets bridge; Hopsworks refused it; "Hopsworks did not accept the API key"; demo shown |
| Slow read | stopped by the 120 s limit (offline test with a short limit) |
| Real read-only live read with the minimal install | features and 8 of 8 registry models read; 6 of 7 agent tables read, `weather_reports` named as unreadable |
| Layout | 1400 px and 390 px, light and dark: no horizontal overflow, no browser errors |

After deployment: open the hosted URL, check that the app starts, open every page (five since 26 December 2026) and the Monitoring tabs, and check the badge and notices. Record the result in `docs/progress.md`. Do not call live data working on the server before it has been seen there.

## Troubleshooting

| Symptom | Cause and action |
|---|---|
| Build fails on a package | the log shows the package. Check that Python 3.12 was selected. Versions are pinned in `dashboard/requirements.txt`; change one only as described in `docs/ci_cd.md`. |
| "no Hopsworks API key is configured" | the secret is missing or misspelt. Fix it in App settings → Secrets, then Reboot app. |
| "Hopsworks did not accept the API key" | wrong, expired or revoked key, or the wrong project name |
| "Hopsworks did not answer in time" | the first query of a session can take long (cold start). Press Refresh after a minute. |
| "The data is old" | collection has stopped (see `docs/progress.md`). Not a deployment fault. |
| A Monitoring table "could not be read" | a timeout on that table; the others are still shown. Refresh later. |
| The app sleeps | Community Cloud stops unused apps; the next visitor wakes it up. |

## Rollback

The deployment follows `main`. To undo a bad dashboard change: `git revert <commit>` and push (never force-push); Community Cloud redeploys. To take the app offline: App settings → Delete app, or remove the secret to fall back to the demo.
