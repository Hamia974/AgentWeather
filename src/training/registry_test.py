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

# ---------- Day 20: registration verification, feature compatibility, decisions report ----------
import json
import os

from src.training.select_best import missing_features, verify_registration, write_decisions

good["info"]["beats_naive"] = True
# 7. a registration is read back: version and predictions must match
reg = LocalRegistry(tempfile.mkdtemp())
r = decide(reg, "temp", good, score_bundle(good, val), val)
assert r["action"] == "registered" and r["verified"] is True and r["beats_naive"] is True
assert verify_registration(reg, "temp", 1, good, val) == (True, "read back, predictions match")
assert verify_registration(reg, "temp", 2, good, val)[0] is False                     # wrong version
assert "predicts differently" in verify_registration(reg, "temp", 1, bad, val)[1]      # a different model


class LossyRegistry(LocalRegistry):
    """Stores something other than what it was given (a broken upload)."""
    def register(self, metric, bundle, metrics, description):
        return super().register(metric, bad, metrics, description)


class UnreadableRegistry(LocalRegistry):
    def latest(self, metric):
        if getattr(self, "registered", False):
            raise ConnectionError("registry offline")
        return None

    def register(self, metric, bundle, metrics, description):
        self.registered = True
        return 1


r = decide(LossyRegistry(tempfile.mkdtemp()), "temp", good, score_bundle(good, val), val)
assert r["action"] == "registered" and r["verified"] is False and "VERIFICATION FAILED" in r["reason"]
r = decide(UnreadableRegistry(tempfile.mkdtemp()), "temp", good, score_bundle(good, val), val)
assert r["verified"] is False and "could not be read back" in r["reason"]
r = decide(LocalRegistry(tempfile.mkdtemp()), "temp", good, score_bundle(good, val), val, dry_run=True)
assert r["verified"] is None                                                        # nothing to verify in a dry run
print("[ok] registration verification")

# 8. a champion that needs features the data no longer has is named in the reason (rule unchanged: replace)
reg = LocalRegistry(tempfile.mkdtemp())
old = make_bundle("temp", "ridge", {"temp": LinearRegression().fit(val[["f1"]], change)}, ["f1", "old_feature"],
                  {"naive_rmse": 2.0, "val_range": "test"})
reg.register("temp", old, {}, "old")
assert missing_features(old, val) == ["old_feature"] and missing_features(good, val) == []
r = decide(reg, "temp", good, score_bundle(good, val), val)
assert r["action"] == "registered" and "old_feature" in r["reason"] and r["champion_version"] == 1
print("[ok] feature compatibility")

# 9. the decisions report: markdown with beats-naive / verified columns, plus a JSON copy with the manifest
folder = tempfile.mkdtemp()
path = os.path.join(folder, "decisions.md")
manifest = {"train_rows": 10, "train_range": ["a", "b"], "val_rows": 5, "train_sha256": "f" * 64,
            "scikit_learn": "x", "pandas": "y", "numpy": "z", "seed": 42}
write_decisions([r], "test run", path, manifest)
text = open(path, encoding="utf-8").read()
assert "| Beats naive |" in text and "| Verified |" in text and "| yes |" in text and "seed 42" in text
saved = json.load(open(os.path.join(folder, "decisions.json"), encoding="utf-8"))
assert saved["manifest"]["seed"] == 42 and saved["decisions"][0]["metric"] == "temp"
print("[ok] decisions report")
print("All Day 20 registry checks passed.")
