# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

AgentWeather: an agentic multi-metric weather and air-quality forecasting system for Lahore (coords fixed in `src/utils/config.py`). Only the hourly **feature pipeline** exists so far. `src/agents/`, `src/training/`, `dashboard/`, `notebooks/` and `.github/workflows/` are empty placeholders for later stages. `docs/progress.md` is a day-by-day log whose "issues and fixes" entries feed a project report. Add new entries there when you resolve a notable environment or infra problem.

## Environment and commands

- Use **Python 3.12** (`.venv/`). `hopsworks` has no wheels for Python 3.13.
- Install: `pip install -r requirements.txt`
- Secrets go in `.env` (template: `.env.example`): `OPENWEATHER_API_KEY`, `AQICN_API_KEY`, `HOPSWORKS_API_KEY`, `GROQ_API_KEY` (reserved for the agent stage), and an optional `HOPSWORKS_PROJECT`. The Hopsworks API key must belong to an existing project.
- Imports are absolute from the repo root (`from src.features...`), so run modules with `-m` from the repo root:
  - Full hourly pipeline (writes to Hopsworks): `python -m src.features.run_pipeline`
  - Fetch-only smoke check (no writes): `python -m src.features.fetch_data`
  - Offline pipeline test with synthetic gappy data (no API or Hopsworks calls): `python -m src.features.pipeline_test`
- There's no pytest suite, linter or CI config yet. `pipeline_test.py` is a print-based script, not a test framework.

## Feature pipeline architecture

`run_pipeline.run()` runs one hourly step:

1. **Fetch** (`fetch_data.py`): three sources go into one flat dict with prefixed keys: OpenWeather (`ow_*`, weather + air pollution), AQICN (`aqicn_*`) and Open-Meteo (`uv_index`, free, and also intended for historical backfill). The timestamp is truncated to the UTC hour. A failed source simply leaves its keys out (`_get_json` returns `None`); it never raises.
2. **Fuse** (`fuse.py`): `CORE_PRIORITY` fills the 7 core metrics (`temp, humidity, wind_speed, wind_dir, precip, uv_index, aqi`) from the first non-null source. AQI falls back to US-EPA conversion of `ow_pm2_5`. All raw source columns are kept as extra features on purpose, because the sources disagree on PM2.5/AQI.
3. **Reindex to schema** (`schema.py` + `feature_store.to_raw_frame`): Hopsworks needs identical columns on every insert, so frames are always reindexed to `RAW_COLUMNS` and cast to float. **If a source starts returning a new field you want to keep, add it to `schema.py`**. Otherwise it gets silently dropped. Changing the schema needs a new feature group version.
4. **History + impute** (`impute.py`): the last 48h of raw rows are read back from Hopsworks and concatenated with the new row. Then the frame is made strictly hourly (`asfreq("h")`), `<core>_imputed` flags are set, precip gaps become 0, wind_dir is forward/back filled (it's circular, so no interpolation), other numerics get time interpolation (≤6h), and anything left gets the column median. The output is indexed by timestamp.
5. **Engineer** (`engineer.py`): calendar features, sin/cos encodings (hour, wind direction), `is_raining`, and 3h/24h rolling means plus 1h/3h diffs for the core metrics. Rolling features are the reason history is loaded in step 4.
6. **Save** (`feature_store.py`): the new *raw* (un-imputed) row goes to `raw_observations`. Only the *latest* engineered row goes to `weather_features`.

### Hopsworks conventions

- Feature groups `raw_observations` and `weather_features`, both `VERSION = 2`, primary key `["city", "ts_key"]` (`ts_key` = hours since epoch), event time `timestamp`, offline only.
- Use `time_travel_format="HUDI"`. Direct DELTA writes from a local machine fail ("RPC listener disconnected"); HUDI writes go through a Hopsworks cloud job, so inserts are slow.
- `hopsworks_client.get_project()` caches one login per process. Get the feature store through it rather than calling `hopsworks.login` again.
- Raw history stays un-imputed and gets re-imputed on every run, so imputation changes apply going forward without rewriting stored raw data.
