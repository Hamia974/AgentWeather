"""Hourly forecast: use the champion models to predict every metric 24 hours ahead.

Each forecast row says: "at origin_time we predict that, at target_time (origin + 24h),
<metric> will be <forecast_value>". If a champion is missing, broken, or does not beat the
naive baseline, we fall back to 'same as now' and say so in model_type.
"""
import pandas as pd

from src.training.champions import METRICS, predict_frame
from src.training.metrics import to_degrees

HORIZON_HOURS = 24
UNITS = {
    "aqi": "US AQI", "temp": "°C", "precip": "mm/h", "rain_prob": "probability 0-1",
    "humidity": "%", "uv_index": "index", "wind_speed": "m/s", "wind_dir": "degrees",
}


def load_champions(registry):
    """{metric: (version, bundle) or None} for all metrics."""
    champions = {}
    for metric in METRICS:
        try:
            champions[metric] = registry.latest(metric)
        except Exception as error:
            print(f"[WARNING] Could not load the champion for {metric}: {error}")
            champions[metric] = None
        if champions[metric] is None:
            print(f"[WARNING] No champion for {metric}. It will use the naive fallback.")
    return champions


def naive_values(metric, frame):
    """Fallback forecast: 'same as now' (rain: is it raining now?)."""
    if metric == "rain_prob":
        return frame["is_raining"].astype(float)
    return frame[metric].astype(float)


def champion_values(metric, bundle, frame):
    pred = predict_frame(bundle, frame)
    if metric == "wind_dir":
        return pd.Series(to_degrees(pred["wind_dir_sin"], pred["wind_dir_cos"]), index=frame.index)
    return pred[metric]


def metric_forecast(metric, frame, champion):
    """Forecast one metric for every row of `frame`. Returns (values, model_type, version)."""
    value = naive_values(metric, frame)
    model_type = pd.Series("naive_fallback", index=frame.index, dtype=object)
    version = pd.Series(0, index=frame.index)

    if champion is None:
        return value, model_type, version
    champion_version, bundle = champion
    if not bundle.get("info", {}).get("beats_naive", True):
        print(f"[INFO] {metric}: champion does not beat naive, using naive fallback")
        return value, model_type, version

    ok = frame[bundle["feature_columns"]].notna().all(axis=1)  # rows with a missing input -> fallback
    if ok.any():
        try:
            value.loc[ok] = champion_values(metric, bundle, frame[ok])
            model_type.loc[ok] = bundle["model_type"]
            version.loc[ok] = champion_version
        except Exception as error:
            print(f"[WARNING] {metric}: champion failed ({error}). Using naive fallback.")
    return value, model_type, version


def make_forecast(features, champions, n_origins=1, run_id=None):
    """features: output of prepare_features (needs the lag columns).
    n_origins=1 forecasts from the newest hour only."""
    frame = features.tail(n_origins)
    created = pd.Timestamp.now(tz="UTC")
    parts = []
    for metric in METRICS:
        value, model_type, version = metric_forecast(metric, frame, champions.get(metric))
        parts.append(pd.DataFrame({
            "origin_time": frame.index,
            "target_time": frame.index + pd.Timedelta(hours=HORIZON_HOURS),
            "horizon_hours": HORIZON_HOURS,
            "metric": metric,
            "forecast_value": value.to_numpy(float),
            "model_type": model_type.to_numpy(),
            "model_version": version.to_numpy(int),
            "run_id": run_id,
            "created_at": created,
        }))
    return pd.concat(parts, ignore_index=True)