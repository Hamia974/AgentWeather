"""Drift Agent: detects data drift and model drift. No LLM is used here.

DATA drift: are the live features (last 7 days) different from the training features?
  Score = PSI (Population Stability Index). Live data is compared with training data from the
  same time of year (+-30 days), so a normal change of season does not count as drift.
  PSI below 0.10 = stable, 0.10 to 0.25 = warning, 0.25 or more = drift.
MODEL drift: is the recent forecast error worse than the usual validation error?
  Score = recent RMSE (forecasts whose hour has passed) / validation RMSE of the champion.
  Below 1.25 = fine, 1.25 to 1.5 = warning, 1.5 or more = drift.
Actions: every check is written to the drift log. Any drift alerts the team. An extra training run
is requested when ANY model drifts, or when 3 or more data features drift together. It is requested
at most once every 24 hours.

Run:  python -m src.agents.drift_agent --dry-run
      python -m src.agents.drift_agent --dry-run --threshold-scale 0.1   (demo: forces drift events)
      python -m src.agents.drift_agent                                   (saves the drift log to Hopsworks)
"""
import argparse
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents.logs import AgentLogger
from src.features.targets import RAIN_THRESHOLD_MM, build_training_frame
from src.training.champions import METRICS
from src.training.data import feature_columns, load_features_any, prepare_features, time_split

# feature checked for data drift -> the forecast metric it belongs to
DATA_FEATURES = {"temp": "temp", "humidity": "humidity", "precip": "precip", "wind_speed": "wind_speed",
                 "wind_dir_sin": "wind_dir", "wind_dir_cos": "wind_dir", "uv_index": "uv_index", "aqi": "aqi"}
PSI_WARN, PSI_DRIFT = 0.10, 0.25
RATIO_WARN, RATIO_DRIFT = 1.25, 1.50
LIVE_HOURS, MIN_LIVE_ROWS = 168, 72
SEASON_WINDOW_DAYS, MIN_BASELINE_ROWS = 30, 300
MODEL_WINDOW_HOURS, MIN_RESOLVED = 168, 24
RETRAIN_DATA_FEATURES = 3
RETRAIN_COOLDOWN_HOURS = 24


# ---------- data drift ----------
def psi(expected, actual, bins=10):
    """Population Stability Index of `actual` against `expected` (bins from expected's quantiles)."""
    expected = np.asarray(expected, float)
    actual = np.asarray(actual, float)
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    inner = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1))[1:-1])
    share = lambda x: np.bincount(np.searchsorted(inner, x, side="left"), minlength=len(inner) + 1) / len(x)
    e, a = np.clip(share(expected), 1e-4, None), np.clip(share(actual), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def seasonal_baseline(train, now, window_days=SEASON_WINDOW_DAYS, min_rows=MIN_BASELINE_ROWS):
    """Training rows from the same time of year; all training rows if there are too few."""
    diff = np.abs(np.asarray(train.index.dayofyear) - pd.Timestamp(now).dayofyear)
    diff = np.minimum(diff, 365 - diff)
    subset = train[diff <= window_days]
    if len(subset) >= min_rows:
        return subset, f"training data from the same season (+-{window_days} days)"
    return train, "all training data"


def status_for(score, warn, drift):
    return "drift" if score >= drift else "warning" if score >= warn else "ok"


def data_drift_checks(train, live, now, scale=1.0):
    baseline, baseline_name = seasonal_baseline(train, now)
    rows = []
    for feature, metric in DATA_FEATURES.items():
        row = {"metric": metric, "feature": feature, "drift_type": "data", "threshold": PSI_DRIFT * scale}
        if len(live) < MIN_LIVE_ROWS or feature not in baseline or feature not in live:
            rows.append({**row, "score": np.nan, "status": "insufficient_data",
                         "details": f"only {len(live)} live hours (need {MIN_LIVE_ROWS})"})
            continue
        score = psi(baseline[feature], live[feature])
        rows.append({**row, "score": score, "status": status_for(score, PSI_WARN * scale, PSI_DRIFT * scale),
                     "details": f"PSI of the last {len(live)} hours vs {baseline_name} ({len(baseline)} rows)"})
    return rows


# ---------- model drift ----------
def actual_values(features):
    return pd.DataFrame({
        "aqi": features["aqi"], "temp": features["temp"], "precip": features["precip"],
        "humidity": features["humidity"], "uv_index": features["uv_index"],
        "wind_speed": features["wind_speed"], "wind_dir": features["wind_dir"],
        "rain_prob": (features["precip"] > RAIN_THRESHOLD_MM).astype(float),
    })


def resolved_forecasts(ledger, features, window_hours=MODEL_WINDOW_HOURS):
    """Ledger rows whose target hour has passed, with the actual observed value attached.
    Naive-fallback forecasts are left out: they do not test the champion models."""
    last = features.index.max()
    keep = ((ledger["target_time"] <= last) & (ledger["target_time"] > last - pd.Timedelta(hours=window_hours))
            & (ledger["model_type"] != "naive_fallback"))
    actual, parts = actual_values(features), []
    for metric, sub in ledger[keep].groupby("metric"):
        if metric in actual:
            sub = sub.copy()
            sub["actual"] = actual[metric].reindex(pd.DatetimeIndex(sub["target_time"])).to_numpy()
            parts.append(sub.dropna(subset=["actual"]))
    return pd.concat(parts) if parts else pd.DataFrame(columns=["metric", "forecast_value", "actual"])


def forecast_error(metric, forecast, actual):
    error = np.asarray(forecast, float) - np.asarray(actual, float)
    return (error + 180) % 360 - 180 if metric == "wind_dir" else error  # direction is a circle


def model_drift_checks(resolved, champions, scale=1.0):
    rows = []
    for metric in METRICS:
        row = {"metric": metric, "feature": "", "drift_type": "model", "threshold": RATIO_DRIFT * scale}
        champion = champions.get(metric)
        expected = None if champion is None else champion[1].get("info", {}).get("val_scores", {}).get("rmse")
        sub = resolved[resolved["metric"] == metric] if len(resolved) else resolved
        if expected is None or not expected > 0:
            rows.append({**row, "score": np.nan, "status": "insufficient_data", "details": "no validation RMSE stored for this champion"})
        elif len(sub) < MIN_RESOLVED:
            rows.append({**row, "score": np.nan, "status": "insufficient_data",
                         "details": f"only {len(sub)} resolved forecasts (need {MIN_RESOLVED})"})
        else:
            error = forecast_error(metric, sub["forecast_value"], sub["actual"])
            recent = float(np.sqrt(np.mean(error ** 2)))
            ratio = recent / expected
            rows.append({**row, "score": ratio, "status": status_for(ratio, RATIO_WARN * scale, RATIO_DRIFT * scale),
                         "details": f"recent RMSE {recent:.3f} vs validation RMSE {expected:.3f} over {len(sub)} forecasts"})
    return rows


# ---------- decisions and actions ----------
def decide_actions(rows, last_retrain_request, now, cooldown_hours=RETRAIN_COOLDOWN_HOURS):
    """Sets row['action'] on every row and returns the overall decision."""
    drifted = [r for r in rows if r["status"] == "drift"]
    model_drift = [r for r in drifted if r["drift_type"] == "model"]
    data_drift = [r for r in drifted if r["drift_type"] == "data"]
    wants_retrain = bool(model_drift) or len(data_drift) >= RETRAIN_DATA_FEATURES
    in_cooldown = (last_retrain_request is not None
                   and pd.Timestamp(now) - pd.Timestamp(last_retrain_request) < pd.Timedelta(hours=cooldown_hours))
    retrain = wants_retrain and not in_cooldown

    for r in rows:
        r["action"] = (("retrain_requested" if retrain else "alert_team") if r["status"] == "drift"
                       else "logged" if r["status"] == "warning" else "none")

    parts = []
    if model_drift:
        parts.append("model drift in " + ", ".join(sorted({r["metric"] for r in model_drift})))
    if data_drift:
        parts.append(f"data drift in {len(data_drift)} feature(s): " + ", ".join(r["feature"] for r in data_drift))
    reason = "; ".join(parts) or "no drift"
    if wants_retrain and in_cooldown:
        reason += f" (retraining already requested within {cooldown_hours} hours, not requesting again)"
    return {"retrain": retrain, "n_drift": len(drifted), "reason": reason}


def team_message(rows, outcome, now):
    lines = [f"AgentWeather drift alert, {now:%Y-%m-%d %H:%M} UTC",
             f"Extra training run requested: {'YES' if outcome['retrain'] else 'no'}", f"Reason: {outcome['reason']}", ""]
    for r in rows:
        if r["status"] in ("drift", "warning"):
            name = r["metric"] + (f" ({r['feature']})" if r["feature"] else "")
            lines.append(f"- {r['status'].upper()} {r['drift_type']} drift, {name}: score {r['score']:.3f} "
                         f"(threshold {r['threshold']:.3f}). {r['details']}")
    return "\n".join(lines)


def notify_team(message):
    """Writes drift_report.md (the CI workflow can turn it into an issue). Optionally posts to a webhook."""
    Path("drift_report.md").write_text(message + "\n", encoding="utf-8")
    url = os.getenv("ALERT_WEBHOOK_URL")
    if not url:
        return "file"
    try:
        import requests

        requests.post(url, json={"text": message, "content": message[:1900]}, timeout=10).raise_for_status()
        return "file+webhook"
    except Exception as error:
        print(f"[WARNING] Could not post to the alert webhook: {error}")
        return "file"


def set_github_output(retrain):
    """Lets a GitHub Actions workflow decide to run the training job next."""
    path = os.getenv("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as file:
            file.write(f"retrain={'true' if retrain else 'false'}\n")


def to_log_frame(rows, now, run_id):
    return pd.DataFrame([{
        "event_id": uuid.uuid4().hex, "timestamp": pd.Timestamp(now), "run_id": run_id,
        "metric": r["metric"], "feature": r["feature"], "drift_type": r["drift_type"],
        "score": float(r["score"]), "threshold": float(r["threshold"]), "status": r["status"],
        "action": r["action"], "details": r["details"],
    } for r in rows])


def read_last_retrain_request():
    try:
        from src.agents.storage import read_fg

        df = read_fg("drift_log")
        sent = df[df["action"] == "retrain_requested"]
        return sent["timestamp"].max() if len(sent) else None
    except Exception as error:
        print(f"[INFO] No earlier drift log found ({error}).")
        return None


def main(local=False, offline=False, dry_run=False, scale=1.0):
    from src.forecast.forecast import load_champions
    from src.training.registry import get_registry

    now = pd.Timestamp.now(tz="UTC")
    run_id = now.strftime("%Y%m%d%H%M")
    features = prepare_features(load_features_any(offline))
    train_df, _ = build_training_frame(features)
    train, _val = time_split(train_df.dropna(subset=feature_columns()))

    rows = data_drift_checks(train, features.tail(LIVE_HOURS), features.index.max(), scale)

    champions = load_champions(get_registry(local))
    try:
        from src.forecast.ledger import read_ledger

        resolved = resolved_forecasts(read_ledger(hours=MODEL_WINDOW_HOURS + 48), features)
    except Exception as error:
        print(f"[WARNING] Could not read the Forecast Ledger ({error}). Model drift cannot be checked.")
        resolved = pd.DataFrame(columns=["metric", "forecast_value", "actual"])
    rows += model_drift_checks(resolved, champions, scale)

    outcome = decide_actions(rows, None if dry_run else read_last_retrain_request(), now)

    print(f"\n{'check':<26}{'score':>9}{'threshold':>11}  {'status':<18}action")
    for r in rows:
        name = f"{r['drift_type']}: {r['feature'] or r['metric']}"
        score = "n/a" if pd.isna(r["score"]) else f"{r['score']:.3f}"
        print(f"{name:<26}{score:>9}{r['threshold']:>11.3f}  {r['status']:<18}{r['action']}")
    print(f"\nDecision: {outcome['reason']}. Extra training run requested: {outcome['retrain']}")

    logger = AgentLogger(run_id)
    logger.log_decision("drift_agent", "drift_check_finished", {"retrain": outcome["retrain"], "drift_events": outcome["n_drift"], "reason": outcome["reason"]})
    if not dry_run:
        from src.agents.storage import write_fg

        try:
            write_fg("drift_log", to_log_frame(rows, now, run_id), ["event_id"], "Every drift check: time, metric, drift type, score, threshold, action")
        except Exception as error:
            print(f"[WARNING] Could not upload the drift log: {error}")
        if outcome["n_drift"]:
            print(f"[OK] Team alerted via: {notify_team(team_message(rows, outcome, now))}")
        set_github_output(outcome["retrain"])
    logger.flush(upload=not dry_run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--threshold-scale", type=float, default=1.0, help="multiply all thresholds (0.1 forces drift for a demo)")
    args = parser.parse_args()
    main(args.local, args.offline, args.dry_run, args.threshold_scale)