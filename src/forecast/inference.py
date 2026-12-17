"""Day 24: the reusable inference layer. One call turns feature rows into a structured forecast.

    from src.forecast.inference import load_engine
    engine = load_engine("hopsworks")        # load and verify the 8 champions once
    result = engine.predict(features)        # never raises: problems are reported in the result
    result.metrics["temp"].value             # 24 h forecast from the newest hour
    result.curve                             # the next 24 hours (same rows as forecast.future_curve)
    result.to_dict()                         # plain JSON types, for a dashboard or an API

What it adds on top of src/forecast/forecast.py (which still does the forecasting):
  * champions are VERIFIED when loaded (check_bundle), so a damaged model is known before it is used;
  * features are VALIDATED (validate_features), with a list of everything that was wrong;
  * every metric says which model made it, or WHY it is a fallback.

It only reads. It never trains, registers, or writes to Hopsworks, and knows nothing about Streamlit.

Run:  python -m src.forecast.inference --offline                          (cached data, local models)
      python -m src.forecast.inference --offline --as-of 2026-12-13T14:30 (replay a past moment)
Options: --models hopsworks|local|snapshot, --check (verify the models only), --json PATH
"""
import argparse
import json
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.forecast.forecast import (HORIZON_HOURS, MAX_AGE_HOURS, MIN_FUTURE_HOURS, UNITS, current_conditions,
                                   data_age_hours, future_curve, load_champions, make_forecast, naive_values)
from src.training.champions import ESTIMATOR_KEYS, METRICS
from src.training.data import add_lag_features, feature_columns
from src.training.scoring import CLIP

SNAPSHOT_DIR = Path("models/registry_upload")
UNKNOWN_VERSION = -1      # a snapshot file does not say which registry version it is
MODEL_SOURCES = ["hopsworks", "local", "snapshot"]
# the columns needed even when every champion is missing: the "same as now" values
CURRENT_COLUMNS = ["aqi", "temp", "precip", "is_raining", "humidity", "uv_index", "wind_speed", "wind_dir"]


# ---------- 1. Loading and verifying the champions ----------
class SnapshotRegistry:
    """Read-only: the bundles this machine uploaded to the Model Registry (one folder per metric).
    Lets inference run without a network. It has no register() on purpose."""

    def __init__(self, root=SNAPSHOT_DIR):
        self.root = Path(root)

    def latest(self, metric):
        path = self.root / metric / "bundle.joblib"
        return (UNKNOWN_VERSION, joblib.load(path)) if path.exists() else None


def check_bundle(metric, bundle):
    """Everything wrong with a champion bundle, as a list of sentences ([] = usable).
    Checks its parts, the feature names AND their order, then makes one trial prediction."""
    if not isinstance(bundle, dict):
        return ["the bundle is not a dictionary"]
    missing = [k for k in ("metric", "model_type", "estimators", "feature_columns") if not bundle.get(k)]
    if missing:
        return [f"the bundle has no {', '.join(missing)}"]
    problems, columns = [], list(bundle["feature_columns"])
    if bundle["metric"] != metric:
        problems.append(f"the bundle is for {bundle['metric']}, not {metric}")
    if len(set(columns)) != len(columns):
        problems.append("duplicate feature columns")
    if set(bundle["estimators"]) != set(ESTIMATOR_KEYS[metric]):
        problems.append(f"estimators are {sorted(bundle['estimators'])}, expected {sorted(ESTIMATOR_KEYS[metric])}")
    if problems:
        return problems

    trial = pd.DataFrame(np.zeros((1, len(columns))), columns=columns)
    for key, model in bundle["estimators"].items():
        fitted = getattr(model, "feature_names_in_", None)
        if fitted is not None and list(fitted) != columns:
            same = set(fitted) == set(columns)
            problems.append(f"{key}: feature {'order' if same else 'names'} differ from the trained model")
            continue
        try:
            if metric == "rain_prob":
                if list(model.classes_) != [0, 1]:
                    problems.append(f"{key}: classes are {list(model.classes_)}, expected [0, 1]")
                    continue
                output = model.predict_proba(trial)[:, 1]
            else:
                output = model.predict(trial)
            if np.shape(output) != (1,) or not np.isfinite(output).all():
                problems.append(f"{key}: the trial prediction is not one finite number")
        except Exception as error:
            problems.append(f"{key}: the trial prediction failed ({type(error).__name__}: {error})")
    return problems


def stored_evaluation(info):
    """What select_best.py saved about the model's validation: training and validation period, errors of the
    model and of the naive rule. Only what is really in the bundle; nothing is calculated or assumed."""
    scores = info.get("val_scores") or {}
    found = {"train_range": info.get("train_range"), "val_range": info.get("val_range"),
             "rmse": _number(scores.get("rmse")), "mae": _number(scores.get("mae")), "auc": _number(scores.get("auc")),
             "naive_rmse": _number(info.get("naive_rmse"))}
    return {k: v for k, v in found.items() if v is not None}


class _VerifiedRegistry:
    """Wraps a registry so load_champions() only receives verified bundles.
    self.status keeps, for every metric, what was loaded or why it was refused."""

    def __init__(self, registry):
        self.registry, self.status = registry, {}

    def latest(self, metric):
        status = self.status[metric] = {"status": "missing", "model_type": None, "version": None,
                                        "n_features": None, "trained_at": None, "evaluation": {},
                                        "detail": "no model in the registry"}
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                champion = self.registry.latest(metric)
        except Exception as error:
            status.update(status="load_error", detail=f"{type(error).__name__}: {error}")
            return None
        if champion is None:
            return None
        version, bundle = champion
        status["version"] = None if version == UNKNOWN_VERSION else int(version)
        problems = check_bundle(metric, bundle)
        if problems:
            status.update(status="invalid", detail="; ".join(problems))
            return None
        info = bundle.get("info") or {}
        useful = info.get("beats_naive", True)
        version_warning = [str(w.message).split(". ")[0] for w in caught if "InconsistentVersion" in w.category.__name__]
        status.update(status="ok" if useful else "not_better_than_naive", model_type=bundle["model_type"],
                      n_features=len(bundle["feature_columns"]), trained_at=info.get("trained_at"),
                      evaluation=stored_evaluation(info),
                      detail=version_warning[0] if version_warning else "")
        return champion


class _NoRegistry:
    """Stands in for a registry that could not be opened (for example, no network)."""

    def __init__(self, error):
        self.error = error

    def latest(self, metric):
        raise ConnectionError(f"registry unavailable ({type(self.error).__name__}: {self.error})")


# ---------- 2. Validating the features ----------
class FeatureError(ValueError):
    """The features cannot be used at all (no table, no timestamps, no rows)."""


def validate_features(features, now, columns=None):
    """Returns (frame, issues): a clean copy that is safe to forecast from, and what was wrong.

    The index becomes UTC, sorted and unique, without rows after `now`. Model columns become
    numbers; text and infinities become missing values. A missing column is added as all-missing,
    so only the metrics that need it are affected. Nothing is guessed or filled in. Out-of-range
    values are reported but not changed. Raises FeatureError when there is nothing to work with.
    """
    columns = list(columns if columns is not None else feature_columns())
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise FeatureError("no feature rows")
    if pd.api.types.is_numeric_dtype(features.index):
        raise FeatureError("the index holds numbers, not timestamps")
    frame, issues = features.copy(), []

    def issue(code, detail, cols=()):
        issues.append({"code": code, "detail": detail, "columns": list(cols)})

    if not frame.columns.is_unique:
        issue("duplicate_columns", "the first copy of each repeated column is used",
              sorted(set(frame.columns[frame.columns.duplicated()])))
        frame = frame.loc[:, ~frame.columns.duplicated()]
    frame.index = pd.to_datetime(frame.index, utc=True, errors="coerce")
    unreadable = frame.index.isna()
    if unreadable.any():
        issue("bad_timestamps", f"{int(unreadable.sum())} rows with unreadable timestamps ignored")
        frame = frame[~unreadable]
    future = frame.index > now
    if future.any():
        issue("future_rows", f"{int(future.sum())} rows after the current time ignored")
        frame = frame[~future]
    if frame.index.has_duplicates:
        issue("duplicate_hours", f"{int(frame.index.duplicated().sum())} repeated hours; the last copy is used")
        frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.sort_index()
    if frame.empty:
        raise FeatureError("no feature rows at or before the current time")

    needed = list(dict.fromkeys(columns + CURRENT_COLUMNS))
    lags = [c for c in needed if c.endswith("_lag_24h") and c not in frame.columns]
    absent = [c for c in needed if c not in frame.columns and c not in lags]
    if absent:
        issue("missing_columns", "columns not supplied", absent)
        frame[absent] = np.nan
    present = [c for c in needed if c in frame.columns]
    numbers = frame[present].apply(pd.to_numeric, errors="coerce").astype(float)
    recent = frame.index > frame.index.max() - pd.Timedelta(hours=HORIZON_HOURS)  # the rows a forecast uses
    text = (numbers.isna() & frame[present].notna())[recent].any()
    infinite = np.isinf(numbers)[recent].any()
    if text.any():
        issue("not_numeric", "text treated as missing", text.index[text])
    if infinite.any():
        issue("not_finite", "infinite values treated as missing", infinite.index[infinite])
    frame[present] = numbers.replace([np.inf, -np.inf], np.nan)
    if lags:  # raw weather_features rows: build the lag columns the same way as training
        built = add_lag_features(frame)
        for c in lags:
            frame[c] = built[c] if c in built else np.nan

    window = frame.loc[recent, needed]
    gaps = [c for c in needed if c not in absent and window[c].isna().any()]
    if gaps:
        issue("missing_values", f"{int(window[gaps].isna().any(axis=1).sum())} of the last {len(window)} rows "
                                "have missing values", gaps)
    outside = [m for m, (low, high) in CLIP.items() if m in window.columns
               and ((window[m] < low) | (window[m] > (np.inf if high is None else high))).any()]
    if outside:
        issue("out_of_range", "outside the normal range (used as they are)", outside)
    return frame, issues


# ---------- 3. The structured result ----------
def _number(value):
    """A float, or None when there is no real number (JSON has no NaN)."""
    return float(value) if value is not None and np.isfinite(value) else None


def _time(value):
    return None if value is None or pd.isna(value) else pd.Timestamp(value).isoformat()


@dataclass
class MetricForecast:
    metric: str
    unit: str
    status: str = "unavailable"      # ok (champion) | fallback (same as now) | unavailable (no value)
    value: float | None = None       # the forecast for target_time
    current: float | None = None     # the value at origin_time (may be imputed; see ForecastResult.current)
    model_type: str | None = None
    model_version: int | None = None  # None for a fallback, or when the source does not know it
    reason: str = ""                 # why it is not "ok"


@dataclass
class ForecastResult:
    """status: ok | degraded (some metrics are fallbacks) | stale_data | low_coverage | unavailable.
    Check `usable` before showing the curve as the coming 24 hours."""
    status: str
    generated_at: pd.Timestamp
    origin_time: pd.Timestamp | None = None
    target_time: pd.Timestamp | None = None
    age_hours: float | None = None
    future_hours: int = 0
    metrics: dict = field(default_factory=dict)      # {metric: MetricForecast}
    curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    current: dict | None = None                      # forecast.current_conditions: real, recent observations
    issues: list = field(default_factory=list)       # from validate_features
    models: dict = field(default_factory=dict)       # {metric: verification status}
    source: dict = field(default_factory=dict)       # where the models and the features came from
    error: str = ""

    @property
    def usable(self):
        return self.status in ("ok", "degraded")

    def to_dict(self):
        curve = {}
        for metric, rows in (self.curve.groupby("metric", sort=False) if len(self.curve) else ()):
            curve[metric] = [{"target_time": _time(t), "value": _number(v), "fallback": m == "naive_fallback"}
                             for t, v, m in zip(rows["target_time"], rows["forecast_value"], rows["model_type"])]
        current = None
        if self.current:
            current = {k: _time(v) if k == "observed_at" else _number(v) for k, v in self.current.items()}
        return {
            "status": self.status, "usable": self.usable, "error": self.error,
            "generated_at": _time(self.generated_at), "origin_time": _time(self.origin_time),
            "target_time": _time(self.target_time), "horizon_hours": HORIZON_HOURS,
            "age_hours": _number(self.age_hours), "future_hours": self.future_hours,
            "source": dict(self.source), "current": current,
            "metrics": {m: dict(vars(f)) for m, f in self.metrics.items()},
            "curve": curve, "issues": [dict(i) for i in self.issues],
            "models": {m: dict(s) for m, s in self.models.items()},
        }


# ---------- 4. The engine ----------
class InferenceEngine:
    """Verified champions + predict(). Build it once and reuse it: loading is the slow part.
    `registry` is anything with latest(metric) -> (version, bundle) or None."""

    def __init__(self, registry, source="custom"):
        verified = _VerifiedRegistry(registry)
        self.champions = load_champions(verified)  # same shape the agents and the graph use
        self.models = verified.status
        self.source = source

    def required_columns(self):
        """Every column the loaded models read, in a fixed order."""
        return list(dict.fromkeys(c for champion in self.champions.values() if champion
                                  for c in champion[1]["feature_columns"]))

    def predict(self, features, now=None, data_source="", run_id=None,
                max_age_hours=MAX_AGE_HOURS, min_future_hours=MIN_FUTURE_HOURS):
        """features: rows of weather_features, with or without the lag columns.
        Returns a ForecastResult. It does not raise for bad data or broken models."""
        now = pd.Timestamp.now(tz="UTC") if now is None else pd.to_datetime(now, utc=True)
        result = ForecastResult("unavailable", now, models=self.models,
                                source={"models": self.source, "features": data_source},
                                metrics={m: MetricForecast(m, UNITS[m], reason="no_data") for m in METRICS})
        try:
            frame, result.issues = validate_features(features, now, self.required_columns())
            self._fill(result, frame, now, run_id, max_age_hours, min_future_hours)
        except FeatureError as error:
            result.error = str(error)
        except Exception as error:  # a dashboard must not crash because of one bad input
            result.status, result.error = "unavailable", f"{type(error).__name__}: {error}"
            print(f"[ERROR] Inference failed: {result.error}")
        return result

    def _fill(self, result, frame, now, run_id, max_age_hours, min_future_hours):
        newest = frame.tail(1)
        result.origin_time = newest.index[0]
        result.target_time = result.origin_time + pd.Timedelta(hours=HORIZON_HOURS)
        result.age_hours = float(data_age_hours(frame, now))

        rows = make_forecast(frame, self.champions, run_id=run_id, reasons=True).set_index("metric")
        for metric, forecast in result.metrics.items():
            row = rows.loc[metric]
            forecast.value = _number(row["forecast_value"])
            forecast.current = _number(naive_values(metric, newest).iloc[0])
            forecast.reason = self._reason(metric, row["fallback_reason"])
            if forecast.value is None:
                continue  # neither the model nor "same as now" has a value
            fallback = row["model_type"] == "naive_fallback"
            forecast.status = "fallback" if fallback else "ok"
            forecast.model_type = row["model_type"]
            forecast.model_version = None if fallback else self.models[metric]["version"]

        result.curve, curve_status = future_curve(frame, self.champions, now, run_id, max_age_hours,
                                                  min_future_hours, reasons=True)
        result.future_hours = curve_status["future_hours"]
        result.current = current_conditions(frame, now, max_age_hours)

        states = {f.status for f in result.metrics.values()}
        if states == {"unavailable"}:
            result.status, result.error = "unavailable", "no metric has a usable value"
        elif not curve_status["ok"]:
            result.status = curve_status["reason"]
        else:
            curve_complete = not result.curve["fallback_reason"].astype(bool).any()
            result.status = "ok" if states == {"ok"} and curve_complete else "degraded"

    def _reason(self, metric, reason):
        """'no_champion' becomes the real cause: missing, load_error or invalid."""
        return f"model_{self.models[metric]['status']}" if reason == "no_champion" else reason


def load_engine(source="hopsworks", root=None):
    """source: hopsworks (Model Registry, downloads only), local (models/registry_local) or
    snapshot (models/registry_upload). If the registry cannot be opened, the engine still works
    and every metric is a labelled fallback."""
    if source not in MODEL_SOURCES:
        raise ValueError(f"unknown model source {source!r}; use one of {MODEL_SOURCES}")
    try:
        if source == "snapshot":
            registry = SnapshotRegistry(root or SNAPSHOT_DIR)
        else:
            from src.training.registry import LocalRegistry, get_registry

            registry = LocalRegistry(root) if source == "local" and root else get_registry(source == "local")
    except Exception as error:
        registry = _NoRegistry(error)
    return InferenceEngine(registry, source)


# ---------- 5. Command line ----------
def print_result(result):
    print(f"\nStatus: {result.status}" + (f" ({result.error})" if result.error else ""))
    print(f"Models: {result.source['models']}. Features: {result.source['features'] or 'not stated'}.")
    if result.origin_time is not None:
        print(f"Forecast made at {result.origin_time} for {result.target_time} "
              f"(data {result.age_hours:.1f} h old, {result.future_hours} of 24 future hours)")
    for f in result.metrics.values():
        now, value = (f"{v:.2f}" if v is not None else "-" for v in (f.current, f.value))
        made_by = f.model_type or "-"
        if f.model_version is not None:
            made_by += f" v{f.model_version}"
        print(f"  {f.metric:<11} now {now:>8} -> {value:>8} {f.unit:<16} [{f.status}: {made_by}]"
              + (f" {f.reason}" if f.reason else ""))
    for i in result.issues:
        print(f"  [ISSUE] {i['code']}: {i['detail']}" + (f" ({', '.join(i['columns'][:5])})" if i["columns"] else ""))


def print_models(engine):
    print(f"\nModels from {engine.source}:")
    for metric, s in engine.models.items():
        version = f"v{s['version']}" if s["version"] is not None else "version not recorded"
        loaded = f"{s['model_type']}, {version}, {s['n_features']} features, trained {s['trained_at']}"
        print(f"  {metric:<11} {s['status']:<22} " + (loaded if s["model_type"] else "")
              + (f" {s['detail']}" if s["detail"] else ""))


def main(argv=None):
    parser = argparse.ArgumentParser(description="24-hour forecast from the champion models (read only)")
    parser.add_argument("--offline", action="store_true", help="cached features; models default to the snapshot")
    parser.add_argument("--models", choices=MODEL_SOURCES)
    parser.add_argument("--as-of", help="forecast as if it were this UTC time (a replay, not live)")
    parser.add_argument("--check", action="store_true", help="only load and verify the models")
    parser.add_argument("--json", help="also save the result to this file")
    args = parser.parse_args(argv)

    engine = load_engine(args.models or ("snapshot" if args.offline else "hopsworks"))
    print_models(engine)
    if args.check:
        return 0 if all(s["status"] == "ok" for s in engine.models.values()) else 1

    from src.training.data import load_features_any

    try:
        features = load_features_any(args.offline, incremental=not args.offline)
    except Exception as error:
        print(f"[ERROR] No features: {error}")
        features = None
    label = "local cache" if args.offline else "Hopsworks (or the local cache if it could not be read)"
    if args.as_of:
        label += f", REPLAY as of {args.as_of} UTC"
    result = engine.predict(features, now=args.as_of, data_source=label)
    print_result(result)
    if args.json:
        Path(args.json).write_text(json.dumps(result.to_dict(), indent=2, allow_nan=False), encoding="utf-8")
        print(f"[OK] Saved {args.json}")
    return 0 if result.usable else 1


if __name__ == "__main__":
    sys.exit(main())
