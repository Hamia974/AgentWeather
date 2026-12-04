"""Shared scoring and prediction files, so every model family is compared the same way.

A prediction file has one row per forecast origin (time t), with columns in each
metric's own unit: temp, humidity, wind_speed, precip, uv_index, aqi,
wind_dir_sin, wind_dir_cos, rain_prob. Missing columns are allowed.
"""
from pathlib import Path

import pandas as pd

from src.training.metrics import rain_scores, regression_scores, wind_dir_scores

PRED_DIR = Path("data/predictions")
SIMPLE_METRICS = ["temp", "humidity", "wind_speed", "precip", "uv_index", "aqi"]
METRIC_ORDER = ["aqi", "temp", "precip", "rain_prob", "humidity", "uv_index", "wind_speed", "wind_dir"]

CLIP = {  # keep predictions physically possible
    "temp": (-20, 60), "humidity": (0, 100), "wind_speed": (0, None),
    "precip": (0, None), "uv_index": (0, None), "aqi": (0, 500),
    "wind_dir_sin": (-1, 1), "wind_dir_cos": (-1, 1), "rain_prob": (0, 1),
}


def clip_predictions(pred):
    pred = pred.copy()
    for col, (low, high) in CLIP.items():
        if col in pred:
            pred[col] = pred[col].clip(lower=low, upper=high)
    return pred


def save_predictions(name, pred):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pred.to_csv(PRED_DIR / f"{name}.csv")


def load_predictions(name):
    path = PRED_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the training script for '{name}' first.")
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def _rows(val, pred, cols):
    ok = pred[cols].notna().all(axis=1)
    return val.loc[pred.index][ok], pred[ok]


def score_all(val, pred):
    """Score a prediction table against the validation targets."""
    scores = {}
    for m in SIMPLE_METRICS:
        if m in pred:
            v, p = _rows(val, pred, [m])
            if len(v):
                scores[m] = regression_scores(v[f"target_{m}_24h"], p[m])
    if {"wind_dir_sin", "wind_dir_cos"} <= set(pred.columns):
        v, p = _rows(val, pred, ["wind_dir_sin", "wind_dir_cos"])
        if len(v):
            scores["wind_dir"] = wind_dir_scores(
                v["target_wind_dir_24h"], v["target_wind_dir_sin_24h"], v["target_wind_dir_cos_24h"],
                p["wind_dir_sin"], p["wind_dir_cos"],
            )
    if "rain_prob" in pred:
        v, p = _rows(val, pred, ["rain_prob"])
        if len(v):
            scores["rain_prob"] = rain_scores(v["target_rain_24h"], p["rain_prob"])
    return scores


def write_results(results, path, title, info, extra_lines=()):
    """results = {model_name: scores}. Needs a model called 'naive' as the baseline."""
    lines = [
        f"# {title}", "", info, "",
        "RMSE and MAE use each metric's own unit (wind direction in degrees, rain_prob as a probability). "
        "'RMSE vs naive' is the improvement over the baseline: positive is better.", "",
        "| Metric | Model | RMSE | MAE | R2 | RMSE vs naive |", "|---|---|---|---|---|---|",
    ]
    for metric in METRIC_ORDER:
        have = {k: v[metric] for k, v in results.items() if metric in v}
        if not have:
            continue
        best = min(have, key=lambda k: have[k]["rmse"])
        base = have["naive"]["rmse"] if "naive" in have else None
        for model, s in have.items():
            change = f"{(1 - s['rmse'] / base) * 100:+.1f}%" if base else "n/a"
            star = " (best)" if model == best else ""
            lines.append(f"| {metric} | {model}{star} | {s['rmse']:.3f} | {s['mae']:.3f} | {s['r2']:.3f} | {change} |")

    lines += ["", "## Rain probability AUC (0.5 = guessing, 1.0 = perfect)", ""]
    for model, v in results.items():
        if "rain_prob" in v:
            auc = v["rain_prob"].get("auc")
            lines.append(f"- {model}: {'n/a' if auc is None else f'{auc:.3f}'}")
    lines += list(extra_lines)

    Path(path).parent.mkdir(exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))