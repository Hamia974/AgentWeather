"""Checks for champion selection: first registration, rejection of a worse model,
replacement by a better one, and prediction shapes for rain and wind direction."""
import tempfile

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from src.training.champions import make_bundle, predict_frame, score_bundle
from src.training.registry import LocalRegistry
from src.training.select_best import decide

rng = np.random.default_rng(0)
n = 400
idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
f1 = rng.normal(size=n)
val = pd.DataFrame({"f1": f1, "temp": 20.0, "wind_dir_sin": 0.0, "wind_dir_cos": 1.0}, index=idx)
change = 2 * f1                                   # the true 24h change depends on f1
val["target_temp_24h"] = val["temp"] + change
val["target_wind_dir_24h"] = 0.0
val["target_wind_dir_sin_24h"] = 0.0
val["target_wind_dir_cos_24h"] = 1.0
val["target_rain_24h"] = (f1 > 0.5).astype(float)

good = make_bundle("temp", "ridge", {"temp": LinearRegression().fit(val[["f1"]], change)}, ["f1"],
                   {"naive_rmse": 2.0, "val_range": "test"})
bad = make_bundle("temp", "random_forest", {"temp": DummyRegressor(strategy="constant", constant=5.0).fit(val[["f1"]], change)},
                  ["f1"], {"naive_rmse": 2.0, "val_range": "test"})
assert score_bundle(good, val)["rmse"] < 1e-6 < score_bundle(bad, val)["rmse"]

registry = LocalRegistry(tempfile.mkdtemp())

# 1. first model becomes champion (version 1)
r = decide(registry, "temp", bad, score_bundle(bad, val), val)
assert r["action"] == "registered" and r["new_version"] == 1

# 2. a better model replaces it (version 2)
r = decide(registry, "temp", good, score_bundle(good, val), val)
assert r["action"] == "registered" and r["new_version"] == 2 and r["champion_version"] == 1

# 3. a worse model must NOT replace the champion
r = decide(registry, "temp", bad, score_bundle(bad, val), val)
assert r["action"] == "kept current champion" and r["new_version"] is None
assert registry.latest("temp")[0] == 2

# 4. an equal model does not replace it either (strictly better is required)
r = decide(registry, "temp", good, score_bundle(good, val), val)
assert r["action"] == "kept current champion"

# 5. dry run registers nothing
r = decide(LocalRegistry(tempfile.mkdtemp()), "temp", good, score_bundle(good, val), val, dry_run=True)
assert r["action"] == "would register" and r["new_version"] is None

# 6. rain and wind direction bundles produce scoreable output
rain = make_bundle("rain_prob", "ridge", {"rain_prob": LogisticRegression().fit(val[["f1"]], val["target_rain_24h"])}, ["f1"])
p = predict_frame(rain, val)
assert list(p.columns) == ["rain_prob"] and p["rain_prob"].between(0, 1).all()
assert score_bundle(rain, val)["auc"] > 0.9

zero = np.zeros(n)
wind = make_bundle("wind_dir", "ridge", {"wind_dir_sin": LinearRegression().fit(val[["f1"]], zero),
                                         "wind_dir_cos": LinearRegression().fit(val[["f1"]], zero)}, ["f1"])
assert list(predict_frame(wind, val).columns) == ["wind_dir_sin", "wind_dir_cos"]
assert score_bundle(wind, val)["rmse"] < 1e-6

print("All registry checks passed.")