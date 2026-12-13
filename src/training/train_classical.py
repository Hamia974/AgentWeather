"""Day 7 (version 2): naive baseline + Ridge + Random Forest.

The models predict the CHANGE from the current value:
    change = value 24h ahead - value now
and the final forecast is: current value + predicted change.
(The Forecast Agent must do the same addition later.)

Run:  python -m src.training.train_classical
      python -m src.training.train_classical --offline   (use cached data)
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.training.data import SEED, feature_columns, load_training_data, time_split, training_manifest
from src.training.scoring import (
    SIMPLE_METRICS, clip_predictions, save_predictions, score_all, write_results,
)

MODELS_DIR = Path("models")

# name -> (column with the current value, column with the 24h-ahead target)
LEVEL_TARGETS = {m: (m, f"target_{m}_24h") for m in SIMPLE_METRICS}
LEVEL_TARGETS["wind_dir_sin"] = ("wind_dir_sin", "target_wind_dir_sin_24h")
LEVEL_TARGETS["wind_dir_cos"] = ("wind_dir_cos", "target_wind_dir_cos_24h")


def make_regressor(kind):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    return RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=SEED
    )


def make_classifier(kind):
    if kind == "ridge":  # logistic regression is the linear model for classes
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=SEED
    )


def naive_frame(X_val):
    """Baseline: the value from 24 hours before the target = the current value."""
    pred = {m: X_val[m].to_numpy() for m in SIMPLE_METRICS}
    pred["wind_dir_sin"] = X_val["wind_dir_sin"].to_numpy()
    pred["wind_dir_cos"] = X_val["wind_dir_cos"].to_numpy()
    pred["rain_prob"] = X_val["is_raining"].astype(float).to_numpy()
    return pd.DataFrame(pred, index=X_val.index)


def predict_frame(kind, train, X_train, X_val):
    pred, models = {}, {}
    for name, (now_col, target_col) in LEVEL_TARGETS.items():
        change = train[target_col] - train[now_col]
        model = make_regressor(kind).fit(X_train, change)
        pred[name] = X_val[now_col].to_numpy() + model.predict(X_val)
        models[name] = model

    y_rain = train["target_rain_24h"]
    if y_rain.nunique() < 2:
        pred["rain_prob"] = [float(y_rain.mean())] * len(X_val)
    else:
        classifier = make_classifier(kind).fit(X_train, y_rain)
        pred["rain_prob"] = classifier.predict_proba(X_val)[:, 1]
        models["rain_prob"] = classifier
    return clip_predictions(pd.DataFrame(pred, index=X_val.index)), models


def main(offline=False, models_dir=MODELS_DIR, results_path="docs/training_results.md", save_preds=True, data=None):
    """Trains Ridge and Random Forest for every metric and saves the model files in models_dir.
    Day 21: the retraining controller passes models_dir=models/candidates/<run_id>, a results path
    inside that folder, save_preds=False and the already-loaded (data, report), so a retraining run
    never overwrites models/, docs/training_results.md or data/predictions/.
    Returns {"manifest", "results", "models_dir"}."""
    if data is None:
        data, data_report = load_training_data(offline, return_report=True)  # validated (Day 20)
    else:
        data, data_report = data
    train, val = time_split(data)                                        # checked for leakage
    cols = feature_columns()
    X_train, X_val = train[cols], val[cols]
    manifest = training_manifest(train, val, cols, extra={"placeholder_rows_dropped": data_report["placeholder_rows_dropped"]})

    info = (
        f"Training rows: {len(train)} ({train.index.min():%Y-%m-%d} to {train.index.max():%Y-%m-%d}). "
        f"Validation rows: {len(val)} ({val.index.min():%Y-%m-%d} to {val.index.max():%Y-%m-%d}). "
        "A 24-hour gap separates them. Ridge and Random Forest predict the change from the current value."
    )
    print(info)

    predictions = {"naive": naive_frame(X_val)}
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    forest = {}
    for kind in ("ridge", "random_forest"):
        predictions[kind], models = predict_frame(kind, train, X_train, X_val)
        for name, model in models.items():
            joblib.dump(model, models_dir / f"{kind}_{name}.joblib")
        if kind == "random_forest":
            forest = models
    (models_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    results = {}
    for name, pred in predictions.items():
        if save_preds:
            save_predictions(name, pred)
        results[name] = score_all(val, pred)

    top = sorted(zip(cols, forest["aqi"].feature_importances_), key=lambda x: -x[1])[:10]
    extra = ["", "## Random Forest: top 10 features for the AQI change", ""]
    extra += [f"- {name}: {value:.3f}" for name, value in top]
    extra += ["", f"Reproducibility: seed {manifest['seed']}, training data hash `{manifest['train_sha256'][:16]}`, "
                  f"scikit-learn {manifest['scikit_learn']}, pandas {manifest['pandas']}, numpy {manifest['numpy']}. "
                  f"Full manifest: {(models_dir / 'training_manifest.json').as_posix()}."]
    write_results(results, results_path, "Day 7 results: naive baseline vs classical ML", info, extra)
    return {"manifest": manifest, "results": results, "models_dir": str(models_dir)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="use cached local data")
    main(parser.parse_args().offline)