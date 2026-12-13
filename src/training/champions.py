"""Champion models: build, load and use the best model for each metric.

A "bundle" is a small dictionary saved in the Model Registry:
    metric, model_type, estimators, feature_columns, info
Forecast = current value + predicted change (regressors), or a probability (rain).
"""
from pathlib import Path

import joblib
import pandas as pd

from src.training.scoring import clip_predictions, score_all

MODELS_DIR = Path("models")
METRICS = ["aqi", "temp", "precip", "rain_prob", "humidity", "uv_index", "wind_speed", "wind_dir"]
ESTIMATOR_KEYS = {m: [m] for m in METRICS}
ESTIMATOR_KEYS["wind_dir"] = ["wind_dir_sin", "wind_dir_cos"]  # direction = angle from sin and cos


def make_bundle(metric, model_type, estimators, feature_columns, info=None):
    return {
        "metric": metric,
        "model_type": model_type,
        "estimators": estimators,
        "feature_columns": list(feature_columns),
        "info": info or {},
    }


def load_candidate(kind, metric, feature_columns, models_dir=None):
    """Build a bundle from the files saved by train_classical.py (None if a file is missing).
    models_dir: where the files are (default models/; Day 21 retraining uses models/candidates/<run>)."""
    estimators = {}
    for key in ESTIMATOR_KEYS[metric]:
        path = Path(models_dir or MODELS_DIR) / f"{kind}_{key}.joblib"
        if not path.exists():
            return None
        estimators[key] = joblib.load(path)
    return make_bundle(metric, kind, estimators, feature_columns)


def predict_frame(bundle, frame):
    """Forecasts for every row of `frame` (needs the feature columns and the current values).
    Output columns match the prediction files, so score_all() can score them."""
    X = frame[bundle["feature_columns"]]
    estimators = bundle["estimators"]
    out = {}
    if bundle["metric"] == "rain_prob":
        out["rain_prob"] = estimators["rain_prob"].predict_proba(X)[:, 1]
    else:
        for key, model in estimators.items():
            out[key] = frame[key].to_numpy(float) + model.predict(X)  # current value + change
    return clip_predictions(pd.DataFrame(out, index=frame.index))


def score_bundle(bundle, val):
    """RMSE, MAE, R2 of one bundle on a validation frame."""
    return score_all(val, predict_frame(bundle, val))[bundle["metric"]]