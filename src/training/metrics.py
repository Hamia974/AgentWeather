"""Scoring helpers: RMSE, MAE, R2 (plus circular wind direction and rain AUC)."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score


def regression_scores(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def circular_error(pred_deg, true_deg):
    """Smallest angle between two directions, in -180..180 degrees."""
    return (np.asarray(pred_deg) - np.asarray(true_deg) + 180) % 360 - 180


def to_degrees(sin_value, cos_value):
    return np.degrees(np.arctan2(sin_value, cos_value)) % 360


def wind_dir_scores(true_deg, true_sin, true_cos, pred_sin, pred_cos):
    error = circular_error(to_degrees(pred_sin, pred_cos), true_deg)
    r2 = (r2_score(true_sin, pred_sin) + r2_score(true_cos, pred_cos)) / 2
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "r2": float(r2),
    }


def rain_scores(y_true, probability):
    scores = regression_scores(y_true, probability)
    scores["auc"] = float(roc_auc_score(y_true, probability)) if len(set(y_true)) > 1 else None
    return scores