"""Checks: the time split has no leakage, and wind-direction maths is right."""
import pandas as pd

from src.training.data import time_split
from src.training.metrics import circular_error, to_degrees, wind_dir_scores

hours = pd.date_range("2026-06-01", periods=500, freq="h", tz="UTC")
df = pd.DataFrame({"x": range(500)}, index=hours)
train, val = time_split(df, val_fraction=0.2, gap_hours=24)

assert len(val) == 100 and val.index.max() == hours[-1]
# the 24h-ahead target of the last training row must fall BEFORE validation starts
assert train.index.max() + pd.Timedelta(hours=24) < val.index.min()

assert circular_error(10, 350) == 20
assert circular_error(350, 10) == -20
assert round(float(to_degrees(1, 0))) == 90
assert round(float(to_degrees(0, 1))) == 0
assert round(float(to_degrees(-1, 0))) == 270

perfect = wind_dir_scores(pd.Series([90.0]), pd.Series([1.0]), pd.Series([0.0]),
                          pd.Series([1.0]), pd.Series([0.0]))
assert perfect["rmse"] < 1e-9
from src.training.scoring import score_all

fake_val = pd.DataFrame({"target_temp_24h": [10.0, 20.0, 30.0]},
                        index=pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC"))
perfect = pd.DataFrame({"temp": [10.0, 20.0, 30.0]}, index=fake_val.index)
assert score_all(fake_val, perfect)["temp"]["rmse"] == 0
assert "temp" in score_all(fake_val, perfect.iloc[:2])  # fewer origins is allowed
print("All Day 7 checks passed.")

# ---------- Day 20: training data validation, leakage checks, reproducibility ----------
import numpy as np

from src.features.targets import TARGET_COLUMNS
from src.training.data import (IMPUTED_FLAGS, TrainingDataError, check_time_split, drop_placeholder_rows,
                               feature_columns, frame_hash, placeholder_mask, training_manifest,
                               validate_training_frame)

rng = np.random.default_rng(0)
cols, n = feature_columns(), 1500
idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
good = pd.DataFrame(rng.normal(size=(n, len(cols) + len(TARGET_COLUMNS))), index=idx, columns=cols + TARGET_COLUMNS)


def fails_with(frame, text, **kwargs):
    try:
        validate_training_frame(frame, **kwargs)
    except TrainingDataError as error:
        assert text in str(error), str(error)
        return str(error)
    raise AssertionError(f"expected a TrainingDataError containing {text!r}")


# 1. a clean frame passes and is described
report = validate_training_frame(good)
assert report["rows"] == n and report["features"] == len(cols) and report["max_gap_hours"] == 1.0 and not report["problems"]
# 2. every problem is caught, and all of them are listed together
bad = good.drop(columns=["aqi_lag_24h"]).copy()
bad.iloc[3, 0] = np.nan
bad.iloc[4, 1] = np.inf
message = fails_with(bad, "missing columns: ['aqi_lag_24h']")
assert "missing values" in message and "infinite values" in message
fails_with(pd.concat([good, good.tail(1)]), "duplicate timestamps")
fails_with(good.iloc[::-1], "not sorted")
fails_with(good.set_axis(idx.tz_localize(None)), "UTC")
fails_with(good.head(500), "only 500 rows")
gappy = good.drop(good.index[100:110])
assert validate_training_frame(gappy)["max_gap_hours"] == 11.0 and validate_training_frame(gappy)["gaps_over_warn"] == 1
print("[ok] training data validation")

# 3. placeholder hours (all 7 core metrics imputed) are dropped, and so are rows whose 24 h target is one
feat = pd.DataFrame({"x": range(100)}, index=pd.date_range("2026-01-01", periods=100, freq="h", tz="UTC"))
for flag in IMPUTED_FLAGS:
    feat[flag] = False
feat.loc[feat.index[50], IMPUTED_FLAGS] = True               # a placeholder hour
feat.loc[feat.index[60], "temp_imputed"] = True               # only one metric imputed: NOT a placeholder
feat[IMPUTED_FLAGS] = feat[IMPUTED_FLAGS].astype(str)        # flags may arrive as text from the CSV cache
assert placeholder_mask(feat).sum() == 1
kept, dropped = drop_placeholder_rows(feat)
assert dropped == 2 and feat.index[50] not in kept.index and feat.index[26] not in kept.index and feat.index[60] in kept.index
assert drop_placeholder_rows(feat.drop(columns=IMPUTED_FLAGS))[1] == 0   # no flags: nothing can be judged
print("[ok] placeholder rows dropped")

# 4. leakage: a split whose last training target reaches validation is refused
train_ok, val_ok = time_split(good)
check_time_split(train_ok, val_ok)
for tr, va, text in [(good.iloc[:1000], good.iloc[1010:], "is not before validation starts"),
                     (good.iloc[:1000], good.iloc[900:], "overlap"),
                     (good.iloc[:0], good.iloc[900:], "empty split")]:
    try:
        check_time_split(tr, va)
        raise AssertionError("leaky split accepted")
    except TrainingDataError as error:
        assert text in str(error), str(error)
print("[ok] time split leakage checks")

# 5. reproducibility: same data -> same hash and manifest; one changed value -> a different hash
manifest = training_manifest(train_ok, val_ok)
again = training_manifest(train_ok.copy(), val_ok.copy())
assert manifest == again and manifest["seed"] == 42 and manifest["train_rows"] == len(train_ok)
changed = train_ok.copy()
changed.iloc[0, 0] += 1e-9
assert frame_hash(changed, cols) != frame_hash(train_ok, cols)
for key in ("python", "numpy", "pandas", "scikit_learn", "train_sha256", "val_sha256", "feature_columns"):
    assert key in manifest
# the seeded models give identical results when trained twice
from src.training.train_classical import make_classifier, make_regressor

# (n_jobs=-1 sums the trees' outputs in a varying order, so predictions may differ by ~1e-16;
#  the fitted trees themselves must be identical.)
X, y = good[cols].head(300), good["target_temp_24h"].head(300)
for kind in ("ridge", "random_forest"):
    m1, m2 = make_regressor(kind).fit(X, y), make_regressor(kind).fit(X, y)
    assert np.allclose(m1.predict(X), m2.predict(X), rtol=0, atol=1e-12), kind
    if kind == "random_forest":
        assert all(np.array_equal(t1.tree_.threshold, t2.tree_.threshold) and np.array_equal(t1.tree_.value, t2.tree_.value)
                   for t1, t2 in zip(m1.estimators_, m2.estimators_))
yc = (y > 0).astype(int)
assert np.allclose(make_classifier("random_forest").fit(X, yc).predict_proba(X),
                   make_classifier("random_forest").fit(X, yc).predict_proba(X), rtol=0, atol=1e-12)
print("[ok] reproducible manifest and seeded models")
print("All Day 20 training checks passed.")
