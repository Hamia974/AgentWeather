"""Day 23 offline checks for model inference: from a trained bundle in a registry to a forecast row.
Uses the real training functions on synthetic data and a local registry in a temporary folder.
Run: python -m src.training.inference_test
"""
import tempfile

import joblib
import numpy as np
import pandas as pd

from src.features.engineer import add_features
from src.forecast.forecast import load_champions, make_forecast
from src.training.champions import ESTIMATOR_KEYS, METRICS, load_candidate, make_bundle, predict_frame
from src.training.data import feature_columns, prepare_features, time_split
from src.features.targets import build_training_frame
from src.training.registry import LocalRegistry
from src.training.scoring import CLIP, clip_predictions
from src.training.train_classical import predict_frame as train_and_predict

# 800 hours of synthetic weather with a daily cycle, through the real feature code
rng = np.random.default_rng(0)
n = 800
idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC", name="timestamp")
cycle = np.sin(2 * np.pi * idx.hour / 24)
raw = pd.DataFrame({"temp": 20 + 8 * cycle + rng.normal(0, 1, n), "humidity": 60 - 20 * cycle + rng.normal(0, 3, n),
                    "wind_speed": rng.gamma(2, 1, n), "wind_dir": rng.uniform(0, 360, n),
                    "precip": np.where(rng.random(n) < 0.15, rng.gamma(1, 1, n), 0.0),
                    "uv_index": np.clip(6 * cycle, 0, None), "aqi": 150 + rng.normal(0, 20, n)}, index=idx)
features = prepare_features(add_features(raw))
cols = feature_columns()
frame, _ = build_training_frame(features)
train, val = time_split(frame.dropna(subset=cols))
offline_pred, models = train_and_predict("ridge", train, train[cols], val[cols])

# 1. a model that went through the registry predicts exactly what it predicted in training
registry = LocalRegistry(tempfile.mkdtemp())
for metric in METRICS:
    bundle = make_bundle(metric, "ridge", {k: models[k] for k in ESTIMATOR_KEYS[metric]}, cols, {"beats_naive": True})
    assert registry.register(metric, bundle, {}, "test") == 1
    version, loaded = registry.latest(metric)
    pred = predict_frame(loaded, val)
    assert version == 1 and list(pred.columns) == ESTIMATOR_KEYS[metric] and list(pred.index) == list(val.index)
    assert np.allclose(pred, offline_pred[ESTIMATOR_KEYS[metric]], rtol=0, atol=1e-9), metric
print("[ok] registry round trip")

# 2. the live forecast for the newest hour: 8 champion rows, finite and physically possible
champions = load_champions(registry)
fc = make_forecast(features, champions, run_id="t").set_index("metric")
assert set(fc.index) == set(METRICS) and (fc["model_type"] == "ridge").all() and (fc["model_version"] == 1).all()
assert np.isfinite(fc["forecast_value"]).all() and 0 <= fc.loc["wind_dir", "forecast_value"] < 360
for metric in set(METRICS) - {"wind_dir"}:
    low, high = CLIP[metric]
    assert fc.loc[metric, "forecast_value"] >= low and (high is None or fc.loc[metric, "forecast_value"] <= high)
expected = predict_frame(champions["temp"][1], features.tail(1))["temp"].iloc[0]
assert fc.loc["temp", "forecast_value"] == expected

# 3. the column order of the live frame does not matter; a missing column falls back to naive, labelled
shuffled = features[list(reversed(features.columns))]
again = make_forecast(shuffled, champions).set_index("metric")["forecast_value"]
assert np.allclose(again.loc[fc.index].astype(float), fc["forecast_value"].astype(float))
broken_bundle = make_bundle("temp", "ridge", {"temp": models["temp"]}, cols[:-1], {"beats_naive": True})
fb = make_forecast(features, {**champions, "temp": (1, broken_bundle)}).set_index("metric")
assert fb.loc["temp", "model_type"] == "naive_fallback" and fb.loc["temp", "forecast_value"] == features["temp"].iloc[-1]
assert fb.loc["aqi", "model_type"] == "ridge"                 # one broken champion does not affect the others
print("[ok] forecast from champions, with labelled fallbacks")


# 4. a registry that cannot be read gives no champion for that metric and does not raise
class HalfDown(LocalRegistry):
    def latest(self, metric):
        if metric == "aqi":
            raise ConnectionError("registry offline")
        return super().latest(metric)


half = load_champions(HalfDown(registry.root))
assert half["aqi"] is None and all(half[m] is not None for m in METRICS if m != "aqi")
print("[ok] unreadable registry")

# 5. impossible values are clipped; candidate files are loaded only when complete
clipped = clip_predictions(pd.DataFrame({"aqi": [-5.0, 900.0], "humidity": [-1.0, 120.0], "rain_prob": [-0.1, 1.1],
                                         "precip": [-2.0, 3.0]}))
assert clipped.to_dict("list") == {"aqi": [0, 500], "humidity": [0, 100], "rain_prob": [0, 1], "precip": [0, 3]}
folder = tempfile.mkdtemp()
joblib.dump(models["wind_dir_sin"], f"{folder}/ridge_wind_dir_sin.joblib")
assert load_candidate("ridge", "wind_dir", cols, folder) is None            # the cos half is missing
joblib.dump(models["wind_dir_cos"], f"{folder}/ridge_wind_dir_cos.joblib")
assert set(load_candidate("ridge", "wind_dir", cols, folder)["estimators"]) == {"wind_dir_sin", "wind_dir_cos"}
print("[ok] clipping and candidate files")

print("All inference checks passed.")
