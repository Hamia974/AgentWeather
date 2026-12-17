"""Hourly forecast: use the champion models to predict every metric 24 hours ahead.

Each forecast row says: "at origin_time we predict that, at target_time (origin + 24h),
<metric> will be <forecast_value>". If a champion is missing, broken, or does not beat the
naive baseline, we fall back to 'same as now' and say so in model_type.
"""
import numpy as np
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


def finite_rows(frame):
    """True for every row whose values are all real numbers (no NaN, no infinity, no text)."""
    numbers = frame.apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return pd.Series(np.isfinite(numbers).all(axis=1), index=frame.index)


def forecast_with_reason(metric, frame, champion):
    """Forecast one metric for every row of `frame`.
    Returns (values, model_type, version, reason). reason is "" where the champion was used,
    otherwise why that row uses the naive fallback (Day 24)."""
    value = naive_values(metric, frame)
    model_type = pd.Series("naive_fallback", index=frame.index, dtype=object)
    version = pd.Series(0, index=frame.index)
    reason = pd.Series("no_champion", index=frame.index, dtype=object)

    if champion is None:
        return value, model_type, version, reason
    champion_version, bundle = champion
    if not bundle.get("info", {}).get("beats_naive", True):
        print(f"[INFO] {metric}: champion does not beat naive, using naive fallback")
        reason[:] = "not_better_than_naive"
        return value, model_type, version, reason

    missing = [c for c in bundle["feature_columns"] if c not in frame.columns]
    if missing:
        print(f"[WARNING] {metric}: input columns missing ({', '.join(missing[:3])}). Using naive fallback.")
        reason[:] = "missing_columns"
        return value, model_type, version, reason

    ok = finite_rows(frame[bundle["feature_columns"]])  # rows with a missing input -> fallback
    reason[:] = "invalid_inputs"
    if ok.any():
        try:
            pred = champion_values(metric, bundle, frame[ok])
            good = pred.index[np.isfinite(pred.to_numpy(float))]
            reason.loc[ok] = "non_finite_prediction"
            value.loc[good] = pred.loc[good]
            model_type.loc[good] = bundle["model_type"]
            version.loc[good] = champion_version
            reason.loc[good] = ""
        except Exception as error:
            print(f"[WARNING] {metric}: champion failed ({error}). Using naive fallback.")
            reason.loc[ok] = "prediction_failed"
    return value, model_type, version, reason


def metric_forecast(metric, frame, champion):
    """Forecast one metric for every row of `frame`. Returns (values, model_type, version)."""
    return forecast_with_reason(metric, frame, champion)[:3]


def make_forecast(features, champions, n_origins=1, run_id=None, reasons=False):
    """features: output of prepare_features (needs the lag columns).
    n_origins=1 forecasts from the newest hour only.
    reasons=True adds a fallback_reason column (not part of the ledger schema)."""
    frame = features.tail(n_origins)
    created = pd.Timestamp.now(tz="UTC")
    parts = []
    for metric in METRICS:
        value, model_type, version, reason = forecast_with_reason(metric, frame, champions.get(metric))
        part = pd.DataFrame({
            "origin_time": frame.index,
            "target_time": frame.index + pd.Timedelta(hours=HORIZON_HOURS),
            "horizon_hours": HORIZON_HOURS,
            "metric": metric,
            "forecast_value": value.to_numpy(float),
            "model_type": model_type.to_numpy(),
            "model_version": version.to_numpy(int),
            "run_id": run_id,
            "created_at": created,
        })
        if reasons:
            part["fallback_reason"] = reason.to_numpy()
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# ---------- Day 16: the "next 24 hours" curve used by the agents ----------
MAX_AGE_HOURS = 3         # newer data than this is "fresh"; older -> no alerts or reports
MIN_FUTURE_HOURS = 18     # the curve must cover at least this many of the next 24 hours
CURRENT_METRICS = ["temp", "humidity", "aqi", "wind_speed", "uv_index"]
CURVE_COLUMNS = ["origin_time", "target_time", "horizon_hours", "metric", "forecast_value",
                 "model_type", "model_version", "run_id", "created_at"]


def data_age_hours(features, now):
    return (pd.Timestamp(now) - features.index.max()) / pd.Timedelta(hours=1)


def future_curve(features, champions, now=None, run_id=None,
                 max_age_hours=MAX_AGE_HOURS, min_future_hours=MIN_FUTURE_HOURS, reasons=False):
    """Forecast rows whose target hour is still in the FUTURE (the next 24 hours).

    Origins are chosen by TIME, not by row count: every feature hour in (now - 24h, now].
    Each origin forecasts origin + 24h, so together they cover (now, now + 24h]. Rows whose
    target hour has already passed are dropped. If hours are missing, the curve has holes
    instead of silently using old forecasts.

    features: output of prepare_features (needs the lag columns).
    Returns (curve, status). status["ok"] is False when the newest data is older than
    max_age_hours ("stale_data") or the curve covers fewer than min_future_hours distinct
    future hours ("low_coverage"). Callers must not publish alerts or reports when not ok.
    """
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    newest = features.index.max()
    age = data_age_hours(features, now)
    status = {"ok": False, "reason": "", "now": now, "newest": newest,
              "age_hours": float(age), "future_hours": 0, "max_age_hours": max_age_hours,
              "min_future_hours": min_future_hours}
    empty = pd.DataFrame(columns=CURVE_COLUMNS + (["fallback_reason"] if reasons else []))

    if age > max_age_hours:
        status["reason"] = "stale_data"
        return empty, status

    window = features[(features.index > now - pd.Timedelta(hours=HORIZON_HOURS)) & (features.index <= now)]
    if window.empty:
        status["reason"] = "low_coverage"
        return empty, status
    curve = make_forecast(window, champions, n_origins=len(window), run_id=run_id, reasons=reasons)
    curve = curve[curve["target_time"] > now].reset_index(drop=True)

    status["future_hours"] = int(curve["target_time"].nunique())
    if status["future_hours"] < min_future_hours:
        status["reason"] = "low_coverage"
        return curve, status
    status["ok"], status["reason"] = True, "ok"
    return curve, status


def current_conditions(features, now=None, max_age_hours=MAX_AGE_HOURS):
    """The newest observed conditions, or None if there are none recent enough.

    Uses the newest row within max_age_hours whose reported values were NOT imputed
    (an imputed placeholder is not an observation). Returns the values plus 'observed_at'."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    recent = features[(features.index <= now) & (features.index >= now - pd.Timedelta(hours=max_age_hours))]
    flags = [f"{m}_imputed" for m in CURRENT_METRICS if f"{m}_imputed" in recent.columns]
    if flags:
        recent = recent[~recent[flags].astype(bool).any(axis=1)]
    recent = recent.dropna(subset=[m for m in CURRENT_METRICS if m in recent.columns])
    if recent.empty:
        return None
    row = recent.iloc[-1]
    current = {m: float(row[m]) for m in CURRENT_METRICS if m in row.index}
    current["observed_at"] = recent.index[-1]
    return current