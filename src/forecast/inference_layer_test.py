"""Day 24 offline checks for the reusable inference layer (src/forecast/inference.py).
Trains small models on synthetic data; also uses the real local champions when they are present.
Run: python -m src.forecast.inference_layer_test
"""
import ast
import contextlib
import io
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from src.features.engineer import add_features
from src.forecast import inference as inf
from src.forecast.forecast import future_curve, load_champions, make_forecast
from src.training.champions import ESTIMATOR_KEYS, METRICS, make_bundle
from src.training.data import feature_columns, prepare_features
from src.training.registry import LocalRegistry

# ---------- synthetic features through the real feature code, and 8 small models ----------
rng = np.random.default_rng(0)
n = 240
idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC", name="timestamp")
cycle = np.sin(2 * np.pi * idx.hour / 24)
raw = pd.DataFrame({"temp": 20 + 8 * cycle + rng.normal(0, 1, n), "humidity": 60 - 20 * cycle + rng.normal(0, 3, n),
                    "wind_speed": rng.gamma(2, 1, n), "wind_dir": rng.uniform(0, 360, n),
                    "precip": np.where(rng.random(n) < 0.15, rng.gamma(1, 1, n), 0.0),
                    "uv_index": np.clip(6 * cycle, 0, None), "aqi": 150 + rng.normal(0, 20, n)}, index=idx)
engineered = add_features(raw)                       # like weather_features: no lag columns
features = prepare_features(engineered)
cols = feature_columns()
NEWEST = idx[-1]
NOW = NEWEST + pd.Timedelta(minutes=30)

train = features.dropna(subset=cols)
champions = {}
for metric in METRICS:
    if metric == "rain_prob":
        est = {metric: LogisticRegression(max_iter=5000).fit(train[cols], train["is_raining"].astype(int))}
    else:
        est = {k: LinearRegression().fit(train[cols], rng.normal(0, 0.1, len(train))) for k in ESTIMATOR_KEYS[metric]}
    champions[metric] = (3, make_bundle(metric, "ridge", est, cols, {"beats_naive": True, "trained_at": "test"}))


class FakeRegistry:
    """latest() from a dictionary. Registering or training through it is an error."""

    def __init__(self, **changes):
        self.content, self.reads = {**champions, **changes}, 0

    def latest(self, metric):
        self.reads += 1
        value = self.content[metric]
        if isinstance(value, Exception):
            raise value
        return value

    def register(self, *args, **kwargs):
        raise AssertionError("inference must never register a model")


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def engine_with(**changes):
    return quiet(inf.InferenceEngine, FakeRegistry(**changes), "test")


def predict(data, engine=None, now=NOW, **kwargs):
    return quiet((engine or engine_with()).predict, data, now=now, **kwargs)


def edited(column, value, row=-1):
    data = features.copy()
    data[column] = data[column].astype(object)
    data.iloc[row, data.columns.get_loc(column)] = value
    return data


def codes(result):
    return {i["code"] for i in result.issues}


# 1. good input: 8 champion forecasts and a full curve, the same numbers the agents get
registry = FakeRegistry()
engine = quiet(inf.InferenceEngine, registry, "test")
result = predict(features, engine, run_id="t")
expected = make_forecast(features, champions).set_index("metric")["forecast_value"]
assert result.status == "ok" and result.usable and result.issues == [] and result.error == ""
assert list(result.metrics) == METRICS
for metric, f in result.metrics.items():
    assert f.status == "ok" and f.reason == "" and f.model_type == "ridge" and f.model_version == 3
    assert f.value == expected[metric] and f.unit == inf.UNITS[metric]
assert result.origin_time == NEWEST and result.target_time - result.origin_time == pd.Timedelta(hours=24)
assert abs(result.age_hours - 0.5) < 1e-9 and result.metrics["temp"].current == features["temp"].iloc[-1]
agent_curve, _ = future_curve(features, champions, NOW)
assert result.future_hours == 24 and len(result.curve) == len(agent_curve) == 24 * 8
assert (result.curve["forecast_value"] == agent_curve["forecast_value"]).all()
assert (result.curve["target_time"] > NOW).all() and "fallback_reason" not in agent_curve.columns
assert set(engine.required_columns()) == set(cols) and engine.required_columns() == cols
predict(features, engine)
assert registry.reads == len(METRICS)                # models are loaded once, not on every prediction
print("[ok] structured forecast, identical to make_forecast and future_curve")

# 2. the result is plain JSON, without NaN, also when values are missing
text = json.dumps(result.to_dict(), allow_nan=False)
data = json.loads(text)
assert data["metrics"]["aqi"]["value"] == expected["aqi"] and len(data["curve"]["temp"]) == 24
assert data["current"]["observed_at"] == NEWEST.isoformat() and data["usable"] is True
broken = predict(edited("temp", np.nan))
json.dumps(broken.to_dict(), allow_nan=False)
json.dumps(predict(None).to_dict(), allow_nan=False)
print("[ok] JSON output")

# 3. order, duplicates and missing lag columns do not change the forecast
jumbled = features[cols[::-1] + [c for c in features.columns if c not in cols]].sample(frac=1, random_state=1)
jumbled = pd.concat([features.iloc[[5]].assign(temp=-5.0), jumbled])     # the last copy of an hour wins
again = predict(jumbled)
assert codes(again) == {"duplicate_hours"}
assert all(again.metrics[m].value == result.metrics[m].value for m in METRICS)
no_lags = predict(engineered)
assert no_lags.status == "ok" and all(no_lags.metrics[m].value == result.metrics[m].value for m in METRICS)
as_text = features.set_axis([str(t) for t in features.index])             # timestamps read from a file
assert predict(as_text).metrics["temp"].value == result.metrics["temp"].value
before = features.copy()
predict(features)
pd.testing.assert_frame_equal(features, before)                            # the caller's table is not changed
print("[ok] feature order, duplicates, lag columns")

# 4. bad values: a labelled fallback ("same as now"), never a wrong model forecast
for bad, code in ((np.nan, "missing_values"), (np.inf, "not_finite"), (-np.inf, "not_finite"), ("n/a", "not_numeric")):
    r = predict(edited("humidity_roll_3h", bad))
    assert code in codes(r) and r.status == "degraded" and r.usable, bad
    f = r.metrics["temp"]
    assert f.status == "fallback" and f.reason == "invalid_inputs" and f.model_version is None
    assert f.value == features["temp"].iloc[-1] == f.current
r = predict(edited("temp", np.nan))                  # no current value either: no forecast at all for temp
assert r.metrics["temp"].status == "unavailable" and r.metrics["temp"].value is None
assert r.metrics["aqi"].status == "fallback" and r.metrics["aqi"].value == features["aqi"].iloc[-1]
r = predict(features.drop(columns=["uv_index"]))     # the column (and nothing else) is named
assert {tuple(i["columns"]) for i in r.issues if i["code"] == "missing_columns"} == {("uv_index",)}
assert r.metrics["uv_index"].status == "unavailable" and r.metrics["temp"].status == "fallback"
r = predict(edited("temp", np.nan, row=-10))         # an older hour: now is fine, the curve has fallbacks
assert r.metrics["temp"].status == "ok" and r.status == "degraded"
r = predict(edited("aqi", 900.0))                    # reported, but a real reading is not thrown away
assert codes(r) == {"out_of_range"} and r.metrics["aqi"].status == "ok" and r.metrics["aqi"].current == 900
only_names = make_bundle("temp", "ridge", {"temp": LinearRegression().fit(train[["temp"]], np.zeros(len(train)))}, ["temp"])
small = engine_with(**{m: None for m in METRICS if m != "temp"}, temp=(1, only_names))
assert predict(edited("humidity_roll_3h", np.nan), small).metrics["temp"].status == "ok"  # not an input of this model
print("[ok] missing, text and infinite values")

# 5. unusable tables: status 'unavailable' with the cause, no exception
for table, cause in ((None, "no feature rows"), (features.iloc[:0], "no feature rows"), ([1, 2], "no feature rows"),
                     (features.reset_index(drop=True), "numbers, not timestamps"),
                     (features.set_axis(["x"] * n), "at or before"),
                     (features.set_axis(features.index + pd.Timedelta(days=30)), "at or before")):
    r = predict(table)
    assert r.status == "unavailable" and cause in r.error and not r.usable and r.curve.empty
    assert all(f.status == "unavailable" and f.value is None for f in r.metrics.values())
print("[ok] unusable tables")

# 6. old or incomplete data: the point forecast is shown, the result is not 'usable'
r = predict(features, now=NEWEST + pd.Timedelta(hours=10))
assert r.status == "stale_data" and not r.usable and r.curve.empty and r.current is None
assert r.metrics["temp"].value == expected["temp"]
r = predict(features.drop(features.index[-15:-2]))
assert r.status == "low_coverage" and not r.usable and 0 < r.future_hours < 18
future = features.iloc[[-1]].set_axis([NOW + pd.Timedelta(hours=5)])
r = predict(pd.concat([features, future]))
assert codes(r) == {"future_rows"} and r.origin_time == NEWEST and r.status == "ok"
print("[ok] stale data, low coverage, future rows")


# 7. broken champions: refused when loaded, with the reason; the other metrics keep their champion
class Crashes(DummyRegressor):
    def predict(self, X):
        raise RuntimeError("boom")


class Infinite(DummyRegressor):
    def predict(self, X):
        return np.full(len(X), np.inf)


def temp_bundle(model, columns=cols, metric="temp", keys=("temp",), **info):
    return 3, make_bundle(metric, "ridge", {k: model for k in keys}, columns, {"beats_naive": True, **info})


good = champions["temp"][1]["estimators"]["temp"]
zeros = np.zeros(len(train))
swapped = [cols[1], cols[0], *cols[2:]]
cases = [
    (None, "missing", "no model"),
    (ConnectionError("offline"), "load_error", "offline"),
    ((3, "not a bundle"), "invalid", "not a dictionary"),
    ((3, {"metric": "temp"}), "invalid", "has no model_type"),
    (temp_bundle(good, metric="aqi"), "invalid", "is for aqi"),
    (temp_bundle(good, keys=("humidity",)), "invalid", "estimators are"),
    (temp_bundle(good, swapped), "invalid", "feature order differ"),
    (temp_bundle(good, cols[:-1]), "invalid", "feature names differ"),
    (temp_bundle(good, cols + cols[:1]), "invalid", "duplicate"),
    (temp_bundle(Crashes().fit(train[cols], zeros)), "invalid", "boom"),
    (temp_bundle(Infinite().fit(train[cols], zeros)), "invalid", "finite"),
]
for champion, status, detail in cases:
    e = engine_with(temp=champion)
    assert e.models["temp"]["status"] == status and detail in e.models["temp"]["detail"], (status, e.models["temp"])
    r = predict(features, e)
    assert r.status == "degraded" and r.metrics["temp"].reason == f"model_{status}"
    assert r.metrics["temp"].status == "fallback" and r.metrics["temp"].value == features["temp"].iloc[-1]
    assert all(r.metrics[m].value == expected[m] for m in METRICS if m != "temp")
one_class = LogisticRegression(max_iter=5000).fit(train[cols], np.where(train["is_raining"] > 0, 2, 1))
e = engine_with(rain_prob=(3, make_bundle("rain_prob", "ridge", {"rain_prob": one_class}, cols)))
assert "classes" in e.models["rain_prob"]["detail"]
e = engine_with(temp=temp_bundle(good, beats_naive=False))    # the existing champion rule is kept
assert e.models["temp"]["status"] == "not_better_than_naive"
assert predict(features, e).metrics["temp"].reason == "not_better_than_naive"
e = engine_with(**{m: ConnectionError("offline") for m in METRICS})
r = predict(features, e)
assert r.status == "degraded" and {f.status for f in r.metrics.values()} == {"fallback"} and r.future_hours == 24
print("[ok] missing, damaged and failing models")


# 8. a model that passes the checks but fails later still gives a labelled fallback
class FailsLater(DummyRegressor):
    def predict(self, X):
        if np.asarray(X).any():                       # the trial row is all zeros
            raise RuntimeError("later")
        return super().predict(X)


class NanLater(FailsLater):
    def predict(self, X):
        return np.where(np.asarray(X).any(axis=1), np.nan, 0.0)


for model, reason in ((FailsLater(), "prediction_failed"), (NanLater(), "non_finite_prediction")):
    e = engine_with(temp=temp_bundle(model.fit(train[cols], zeros)))
    f = predict(features, e).metrics["temp"]
    assert e.models["temp"]["status"] == "ok" and f.status == "fallback" and f.reason == reason
    assert f.value == features["temp"].iloc[-1]
print("[ok] failures during prediction")

# 9. the shared forecast functions (agents and graph): one bad column no longer stops all 8 metrics
fc = quiet(make_forecast, features.drop(columns=["aqi_roll_3h"]), champions)
assert (fc["model_type"] == "naive_fallback").all() and len(fc) == 8 and "fallback_reason" not in fc.columns
fc = quiet(make_forecast, edited("aqi_roll_3h", np.inf), champions, reasons=True)
assert (fc["fallback_reason"] == "invalid_inputs").all()
assert set(load_champions(FakeRegistry())) == set(engine.champions) and engine.champions["temp"] is champions["temp"]
print("[ok] shared forecast functions")

# 10. sources: local registry, snapshot folder, a registry that cannot be opened
with tempfile.TemporaryDirectory() as tmp:
    local = LocalRegistry(Path(tmp) / "local")
    for metric in METRICS:
        local.register(metric, champions[metric][1], {}, "test")
        (Path(tmp) / "snap" / metric).mkdir(parents=True)
        joblib.dump(champions[metric][1], Path(tmp) / "snap" / metric / "bundle.joblib")
    from_local = predict(features, quiet(inf.load_engine, "local", Path(tmp) / "local"))
    assert from_local.status == "ok" and from_local.metrics["temp"].model_version == 1
    (Path(tmp) / "snap" / "aqi" / "bundle.joblib").write_bytes(b"damaged file")
    (Path(tmp) / "snap" / "precip" / "bundle.joblib").unlink()
    snap = quiet(inf.load_engine, "snapshot", Path(tmp) / "snap")
    assert snap.models["aqi"]["status"] == "load_error" and snap.models["precip"]["status"] == "missing"
    r = predict(features, snap)
    assert r.metrics["temp"].status == "ok" and r.metrics["temp"].model_version is None   # version is not guessed
    assert r.source["models"] == "snapshot" and r.metrics["aqi"].reason == "model_load_error"

import src.training.registry as registry_module  # noqa: E402


def no_login(local=False):
    raise ConnectionError("no network")


original, registry_module.get_registry = registry_module.get_registry, no_login
try:
    offline = quiet(inf.load_engine, "hopsworks")
finally:
    registry_module.get_registry = original
assert {s["status"] for s in offline.models.values()} == {"load_error"}
assert predict(features, offline).status == "degraded"
try:
    inf.load_engine("somewhere")
    raise SystemExit("an unknown source must be refused")
except ValueError:
    pass
print("[ok] model sources")

# 11. inference stays separate: no training, registration, ledger, agent or dashboard code
tree = ast.parse(Path(inf.__file__).read_text(encoding="utf-8"))
imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
imported |= {a.name for node in ast.walk(tree) if isinstance(node, ast.Import) for a in node.names}
assert {m for m in imported if m.startswith("src.")} == {
    "src.forecast.forecast", "src.training.champions", "src.training.data", "src.training.scoring", "src.training.registry"}
assert not any("streamlit" in m for m in imported)
used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
assert not used & {"register", "fit", "insert", "save"} and not hasattr(inf.SnapshotRegistry, "register")
print("[ok] read only")

# 12. the real champions, when this machine has them (git-ignored, so absent on GitHub)
if all((inf.SNAPSHOT_DIR / m / "bundle.joblib").exists() for m in METRICS):
    real = quiet(inf.load_engine, "snapshot")
    assert {s["status"] for s in real.models.values()} == {"ok"}, real.models
    assert real.required_columns() == cols
    r = predict(features, real)
    assert r.status == "ok" and all(np.isfinite(f.value) for f in r.metrics.values())
    direct = make_forecast(features, real.champions).set_index("metric")["forecast_value"]
    assert all(np.isclose(r.metrics[m].value, direct[m], rtol=0, atol=1e-9) for m in METRICS)
    print("[ok] the 8 real champions load, verify and predict")
else:
    print("[skip] real champions not on this machine")

print("All inference layer checks passed.")
