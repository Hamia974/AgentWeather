# Reusable inference layer (Day 24)

`src/forecast/inference.py` turns feature rows into a structured 24-hour forecast with one call. The dashboard (Day 25 onwards) uses it, so no forecasting logic has to live in the interface.

It only reads. It does not train or register models, write to Hopsworks or contain any dashboard code. The forecasting itself is still done by `src/forecast/forecast.py`, the same functions the agents and the graph use, so the numbers are identical.

## Use

```python
from src.forecast.inference import load_engine

engine = load_engine("hopsworks")      # load and verify the 8 champions; do this once
result = engine.predict(features)      # rows of weather_features, with or without lag columns

result.status                          # see the table below
result.metrics["temp"].value           # forecast for result.target_time
result.curve                           # the next 24 hours, all metrics
result.current                         # the newest real observation, or None
result.to_dict()                       # plain JSON types (no NaN)
```

Command line:

| Command | What it does |
|---|---|
| `python -m src.forecast.inference --offline` | Cached features and local models, no network |
| `... --offline --as-of 2026-12-13T08:30` | Replay: forecast as if it were that UTC time |
| `... --offline --check` | Only load and verify the models |
| `... --json PATH` | Also save the result as JSON |
| `python -m src.forecast.inference` | Features and models from Hopsworks (reads only; refreshes the local feature cache) |

The exit code is 0 only when the result is usable (with `--check`: when all 8 models are ok).

## How it works

1. **Load and verify the champions** (`load_engine`, `check_bundle`). Every model is checked once:
   - the bundle has all its parts and belongs to the right metric;
   - its feature names **and their order** match what the model was trained on;
   - one trial prediction gives a finite number.

   A model that fails is refused, with the reason in `engine.models`. The other metrics keep theirs.
2. **Validate the features** (`validate_features`). The caller's table is not changed.

   | Problem | What happens |
   |---|---|
   | Columns in another order | Nothing; columns are selected by name |
   | Rows unsorted or repeated | Sorted; the last copy of an hour is used |
   | Rows after the current time, unreadable timestamps | Ignored and reported |
   | Lag columns not supplied | Built with the training code |
   | Missing column, NaN, ±infinity, text | Treated as missing and reported; nothing is guessed |
   | Outside the normal range (for example AQI 900) | Reported, but used: it may be a real reading |
   | No table, no rows, no timestamps | Status `unavailable` with the cause |
3. **Forecast** (`InferenceEngine.predict`): one forecast per metric from the newest hour, plus the curve for the next 24 hours. `predict` does not raise; problems are in the result.

## Result

| `result.status` | Meaning | `usable` |
|---|---|---|
| `ok` | Every metric and the whole curve come from the champions | yes |
| `degraded` | Some values are fallbacks, or a metric has no value | yes |
| `stale_data` | The newest data is more than 3 hours old; the curve is empty | no |
| `low_coverage` | The curve covers fewer than 18 of the next 24 hours | no |
| `unavailable` | There is nothing to show | no |

A metric can be `ok` while the result is `stale_data`: the model worked, but on old data. Check `result.usable` first.

Each metric has its own status: `ok` (champion), `fallback` ("same as now") or `unavailable` (no current value either). `reason` explains the last two:

| Reason | Cause |
|---|---|
| `model_missing`, `model_load_error`, `model_invalid` | The champion does not exist, could not be read, or failed the checks |
| `not_better_than_naive` | Existing rule: such a champion is not used |
| `missing_columns`, `invalid_inputs` | An input of the model is missing or not a number |
| `prediction_failed`, `non_finite_prediction` | The model raised an error or did not return a number |

## Model sources

| Source | Reads | Version shown |
|---|---|---|
| `hopsworks` | The Model Registry (newest version per metric) | Yes |
| `local` | `models/registry_local/` | Yes |
| `snapshot` | `models/registry_upload/`: the files this machine uploaded to the registry | No, the files do not record it |

On 2026-12-17 the 8 snapshot files were byte-identical (MD5) to the version 1 champions downloaded earlier from the registry. The snapshot folder is git-ignored, so it exists only on the development machine; a deployed dashboard needs `hopsworks`.

A model file is a Python pickle, and loading one can run code. Load models only from the project's own registry.

## Example output

A replay with real cached features and the real champions (`--offline --as-of 2026-12-13T08:30`). It is not a live forecast.

```text
Status: ok
Models: snapshot. Features: local cache, REPLAY as of 2026-12-13T08:30 UTC.
Forecast made at 2026-12-13 08:00:00+00:00 for 2026-12-14 08:00:00+00:00 (data 0.5 h old, 24 of 24 future hours)
  aqi         now    94.00 ->    90.34 US AQI           [ok: ridge]
  temp        now    15.00 ->    16.41 °C               [ok: ridge]
  precip      now     0.00 ->     0.13 mm/h             [ok: random_forest]
  rain_prob   now     0.00 ->     0.01 probability 0-1  [ok: ridge]
  humidity    now    89.00 ->    76.00 %                [ok: ridge]
  uv_index    now     3.00 ->     2.93 index            [ok: random_forest]
  wind_speed  now     1.50 ->     0.79 m/s              [ok: ridge]
  wind_dir    now   277.00 ->   288.71 degrees          [ok: ridge]
```

The same result from `to_dict()`, shortened:

```json
{
  "status": "ok", "usable": true, "error": "",
  "origin_time": "2026-12-13T08:00:00+00:00", "target_time": "2026-12-14T08:00:00+00:00",
  "horizon_hours": 24, "age_hours": 0.5, "future_hours": 24,
  "source": {"models": "snapshot", "features": "local cache, REPLAY as of 2026-12-13T08:30 UTC"},
  "current": {"temp": 15.0, "humidity": 89.0, "aqi": 94.0, "wind_speed": 1.5, "uv_index": 3.0,
              "observed_at": "2026-12-13T08:00:00+00:00"},
  "metrics": {"temp": {"metric": "temp", "unit": "°C", "status": "ok", "value": 16.41, "current": 15.0,
                       "model_type": "ridge", "model_version": null, "reason": ""}},
  "curve": {"temp": [{"target_time": "2026-12-13T09:00:00+00:00", "value": 18.31, "fallback": false}]},
  "issues": [],
  "models": {"temp": {"status": "ok", "model_type": "ridge", "version": null, "n_features": 41,
                      "trained_at": "2026-12-04 12:59 UTC", "detail": "", "evaluation": {}}}
}
```

`evaluation` (Day 26) holds what the model file records about its own test: `train_range`, `val_range`, `rmse`, `mae`, `naive_rmse`, and `auc` for `rain_prob`. A value that is missing or not finite is left out, and nothing is calculated or guessed. It is shortened to `{}` above.

## Change in the shared forecast functions

`forecast.py` is used by the agents too. Two weaknesses were fixed there:
- a missing model column stopped the forecast of all 8 metrics; now each metric that needs it gets a labelled fallback;
- ±infinity in an input, or NaN from a model, was not detected; now it gives a labelled fallback.

With valid inputs nothing changes. The ledger columns are the same; `reasons=True` adds a `fallback_reason` column only when asked.

## Tests

`python -m src.forecast.inference_layer_test` (offline). It uses small models trained on synthetic data, and the 8 real champions when they are on the machine.
