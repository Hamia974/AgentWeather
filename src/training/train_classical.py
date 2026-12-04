"""Day 7: naive baseline + Ridge + Random Forest on a time-based validation set.

Run:  python -m src.training.train_classical
      python -m src.training.train_classical --offline   (use cached data)
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.training.data import feature_columns, load_training_data, time_split
from src.training.metrics import rain_scores, regression_scores, wind_dir_scores

MODELS_DIR = Path("models")
SIMPLE_METRICS = ["temp", "humidity", "wind_speed", "precip", "uv_index", "aqi"]
METRIC_ORDER = ["aqi", "temp", "precip", "rain_prob", "humidity", "uv_index", "wind_speed", "wind_dir"]

REGRESSION_TARGETS = {m: f"target_{m}_24h" for m in SIMPLE_METRICS}
REGRESSION_TARGETS["wind_dir_sin"] = "target_wind_dir_sin_24h"
REGRESSION_TARGETS["wind_dir_cos"] = "target_wind_dir_cos_24h"

CLIP = {  # keep predictions physically possible
    "temp": (-20, 60), "humidity": (0, 100), "wind_speed": (0, None),
    "precip": (0, None), "uv_index": (0, None), "aqi": (0, 500),
    "wind_dir_sin": (-1, 1), "wind_dir_cos": (-1, 1),
}


def make_regressor(kind):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    return RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=42
    )


def make_classifier(kind):
    if kind == "ridge":  # logistic regression is the linear model for classes
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=42
    )


def naive_predictions(X):
    """Baseline: the value from 24 hours before the target = the current value."""
    pred = {m: X[m].to_numpy() for m in SIMPLE_METRICS}
    pred["wind_dir_sin"] = X["wind_dir_sin"].to_numpy()
    pred["wind_dir_cos"] = X["wind_dir_cos"].to_numpy()
    pred["rain_prob"] = X["is_raining"].astype(float).to_numpy()
    return pred


def fit_and_predict(kind, train, X_train, X_val):
    pred, models = {}, {}
    for name, target in REGRESSION_TARGETS.items():
        model = make_regressor(kind).fit(X_train, train[target])
        lo, hi = CLIP[name]
        pred[name] = np.clip(model.predict(X_val), lo, hi)
        models[name] = model

    y_rain = train["target_rain_24h"]
    if y_rain.nunique() < 2:
        pred["rain_prob"] = np.full(len(X_val), float(y_rain.mean()))
    else:
        classifier = make_classifier(kind).fit(X_train, y_rain)
        pred["rain_prob"] = classifier.predict_proba(X_val)[:, 1]
        models["rain_prob"] = classifier
    return pred, models


def evaluate(val, pred):
    scores = {m: regression_scores(val[f"target_{m}_24h"], pred[m]) for m in SIMPLE_METRICS}
    scores["wind_dir"] = wind_dir_scores(
        val["target_wind_dir_24h"], val["target_wind_dir_sin_24h"], val["target_wind_dir_cos_24h"],
        pred["wind_dir_sin"], pred["wind_dir_cos"],
    )
    scores["rain_prob"] = rain_scores(val["target_rain_24h"], pred["rain_prob"])
    return scores


def write_report(results, info, top_features):
    lines = [
        "# Day 7 results: naive baseline vs classical ML", "", info, "",
        "RMSE and MAE use each metric's own unit (wind direction in degrees, rain_prob as a probability). "
        "'RMSE vs naive' is the improvement over the baseline: positive is better.", "",
        "| Metric | Model | RMSE | MAE | R2 | RMSE vs naive |", "|---|---|---|---|---|---|",
    ]
    for metric in METRIC_ORDER:
        best = min(results, key=lambda k: results[k][metric]["rmse"])
        base = results["naive"][metric]["rmse"]
        for model, scores in ((k, v[metric]) for k, v in results.items()):
            change = (1 - scores["rmse"] / base) * 100 if base else 0.0
            star = " (best)" if model == best else ""
            lines.append(
                f"| {metric} | {model}{star} | {scores['rmse']:.3f} | {scores['mae']:.3f} | "
                f"{scores['r2']:.3f} | {change:+.1f}% |"
            )
    lines += ["", "## Rain probability AUC (0.5 = guessing, 1.0 = perfect)", ""]
    for model, metrics in results.items():
        auc = metrics["rain_prob"]["auc"]
        lines.append(f"- {model}: {'n/a' if auc is None else f'{auc:.3f}'}")
    lines += ["", "## Random Forest: top 10 features for AQI", ""]
    lines += [f"- {name}: {value:.3f}" for name, value in top_features]

    Path("docs").mkdir(exist_ok=True)
    Path("docs/training_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(offline=False):
    data = load_training_data(offline)
    train, val = time_split(data)
    cols = feature_columns()
    X_train, X_val = train[cols], val[cols]

    info = (
        f"Training rows: {len(train)} ({train.index.min():%Y-%m-%d} to {train.index.max():%Y-%m-%d}). "
        f"Validation rows: {len(val)} ({val.index.min():%Y-%m-%d} to {val.index.max():%Y-%m-%d}). "
        "A 24-hour gap separates them."
    )
    print(info)

    results = {"naive": evaluate(val, naive_predictions(X_val))}
    MODELS_DIR.mkdir(exist_ok=True)
    forests = {}
    for kind, label in (("ridge", "ridge"), ("random_forest", "random_forest")):
        pred, models = fit_and_predict(label, train, X_train, X_val)
        results[kind] = evaluate(val, pred)
        for name, model in models.items():
            joblib.dump(model, MODELS_DIR / f"{kind}_{name}.joblib")
        if kind == "random_forest":
            forests = models

    importances = sorted(zip(cols, forests["aqi"].feature_importances_), key=lambda x: -x[1])[:10]
    write_report(results, info, importances)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="use cached local data")
    main(parser.parse_args().offline)