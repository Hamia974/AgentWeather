"""Checks that the saved LIME explanations shown on the dashboard (docs/explain/lime_latest.csv) are genuine.

1. Always: the file has the shape explain.py writes (10 conditions per model part, one data hour, finite weights).
2. When the saved data and the snapshot models are on this computer (not on GitHub or a fresh clone): LIME is run again,
   exactly as on Day 12, for the same data hour, and must give the same conditions and the same weights.
Nothing is written; no Hopsworks. Run: python -m src.explain.lime_record_test
"""
import importlib.util

import numpy as np
import pandas as pd

from src.training.champions import ESTIMATOR_KEYS, METRICS
from src.training.data import CACHE_PATH, feature_columns

SAVED = pd.read_csv("docs/explain/lime_latest.csv")

# 1. shape
assert list(SAVED.columns) == ["metric", "estimator", "origin_time", "rule", "weight"]
assert SAVED["origin_time"].nunique() == 1 and np.isfinite(SAVED["weight"]).all()
for metric in METRICS:
    part = SAVED[SAVED["metric"] == metric]
    assert set(part["estimator"]) == set(ESTIMATOR_KEYS[metric]), metric
    assert (part.groupby("estimator").size() == 10).all(), metric
assert all(any(f in rule for f in feature_columns()) for rule in SAVED["rule"])
print("[ok] shape of the saved explanations")

# 2. reproduction (local only)
origin = pd.Timestamp(SAVED["origin_time"].iloc[0])
snapshot = importlib.util.find_spec("lime") is not None and CACHE_PATH.exists()
if snapshot:
    from src.forecast.inference import load_engine

    champions = load_engine("snapshot").champions
    snapshot = all(champions.get(m) for m in METRICS)
if not snapshot:
    print("[skip] reproduction: needs the lime package, data/features_cache.csv and models/registry_upload/")
else:
    from src.explain.explain import lime_explain
    from src.features.targets import build_training_frame
    from src.training.data import prepare_features, read_feature_cache, time_split

    # the data as it was on Day 12: everything up to the explained hour
    features = prepare_features(read_feature_cache(CACHE_PATH))
    features = features[features.index <= origin]
    train_df, _ = build_training_frame(features)
    train, _ = time_split(train_df.dropna(subset=feature_columns()))
    newest = features.dropna(subset=feature_columns()).tail(1)
    assert newest.index[0] == origin, newest.index[0]
    for metric in ("aqi", "rain_prob", "wind_dir"):           # a linear model, the classifier, the two-part output
        version, bundle = champions[metric]
        cols = bundle["feature_columns"]
        background = train[cols].sample(min(100, len(train)), random_state=0)
        for key, model in bundle["estimators"].items():
            _, pairs = lime_explain(model, key, background, cols, newest[cols].iloc[0])
            saved = SAVED[SAVED["estimator"] == key]
            assert [rule for rule, _ in pairs] == list(saved["rule"]), key
            assert np.allclose([w for _, w in pairs], saved["weight"], rtol=1e-9, atol=1e-12), key
    print(f"[ok] LIME reproduced exactly for the data hour {origin}")

print("All LIME record checks passed.")
