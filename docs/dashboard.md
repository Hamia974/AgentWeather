# Dashboard (Day 25)

A Streamlit page that shows Lahore's weather and air quality, how far the data can be trusted, and the next 24 hours for all 8 metrics. It only reads: it never writes to Hopsworks, trains or registers models.

## Run it

```powershell
pip install -r requirements.txt -c constraints.txt     # once: streamlit and altair are new on Day 25
streamlit run dashboard/app.py                          # from the repository root
```

Streamlit prints the address, normally http://localhost:8501. Use `.venv\Scripts\python -m streamlit run dashboard/app.py` when the virtual environment is not active.

## Where the data comes from

The visitor chooses in the sidebar. A coloured badge and a notice at the top always say what is shown.

| Mode | Features | Models | Network |
|---|---|---|---|
| **Saved data (replay)** | `data/features_cache.csv`, seen from a chosen day and hour | `models/registry_upload/` | No |
| **Live (Hopsworks)** | The last 96 hours of `weather_features` | The Model Registry | Reads only |
| **Demo data** | Invented numbers from `dashboard/demo.py`, dated 15 January 2025 | `models/registry_upload/`, if present | No |

- **Default:** saved data when the file exists, otherwise the demo. `AGENTWEATHER_DASHBOARD_MODE` (`replay`, `live` or `demo`) changes it.
- **Replay** uses only rows up to the chosen hour, so it shows what the system would have shown then. A notice appears when the models were trained on that period, because the forecast then looks better than a real one.
- **Live falls back** to saved data, and then to the demo, when Hopsworks cannot be used. Each read stops after 120 seconds, because the Hopsworks client can wait for many minutes when the network is down. Results are cached: features 15 minutes, models 6 hours. "Refresh" reads again.
- **Without models** (a fresh clone) every forecast is a labelled fallback.

## What the page shows

1. **Notices**, most serious first: old data, live data not available, forecast hidden, simplified forecast, replay or demo.
2. **Conditions:** AQI with its category, advice and scale; temperature, humidity, wind speed and direction, precipitation, chance of rain, UV index. The title says "Current" only for live data less than 3 hours old.
3. **Data status:** last observation, freshness, coverage, models in use.
4. **Hourly charts** for 8 metrics: the last 24 observed hours in grey, the forecast in blue, a line where the forecast starts, and orange dots for fallback hours. Each chart names its model. The **Table** tab has the same numbers.
5. **Models and data checks:** the newest forecast, model, status and training date of each metric, and problems found in the data.

Rules for honest numbers:
- A missing or filled-in (imputed) value is shown as "–" and as a gap in the chart, never as 0 or as an observation.
- Chance of rain is a forecast and has the label "Forecast": it cannot be observed.
- The forecast is hidden when the newest data is more than 3 hours old or fewer than 18 of the next 24 hours can be forecast (`result.usable`, Day 24).
- All times are Pakistan time, whatever the visitor's time zone is.

## Code

| File | Job |
|---|---|
| `app.py` | Entry point: settings, sidebar, caching, choice of page |
| `overview.py` | The Overview page: the order of the sections |
| `components.py` | Cards, notices, titles; returns HTML, loads nothing |
| `charts.py` | One Altair chart per metric |
| `data.py` | Sources, fallbacks, observed history, forecast table, notices; `build_view()` returns a `View` |
| `formatting.py` | Values, units, times and reasons as text |
| `theme.py`, `.streamlit/config.toml` | Colours (light and dark) and spacing |
| `demo.py` | The invented demo table |

Forecasts come from `InferenceEngine.predict` (`src/forecast/inference.py`). The dashboard has no forecasting or model-loading code; its test checks that.

**To add a page (Days 26 and 27):** write a module with `render(view, colors)` and add one line to `PAGES` in `app.py`. The sidebar then shows the page choice.

## Tests

`python -m dashboard.dashboard_test` (offline, also part of `python -m src.ci.run_tests`). It checks formatting, missing and invalid values, old data, fallbacks, every source and a hanging connection, the chart definitions, and runs the real page in all three modes with Streamlit's test tool.
