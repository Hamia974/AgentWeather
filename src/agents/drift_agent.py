"""Drift Agent: detects data drift and model drift. No LLM is used here.

DATA drift: are the live features (last 7 days) different from the training features?
  Score = PSI (Population Stability Index). Live data is compared with training data from the
  same time of year (+-30 days), so a normal change of season does not count as drift.
  PSI below 0.10 = stable, 0.10 to 0.25 = warning, 0.25 or more = drift.
MODEL drift: is the recent forecast error worse than the usual validation error?
  Score = recent RMSE (forecasts whose hour has passed) / validation RMSE of the champion.
  Below 1.25 = fine, 1.25 to 1.5 = warning, 1.5 or more = drift.

Day 17 reliability rules (details: docs/drift_monitoring.md):
  * Windows are real clock time: the hours in (now - 168 h, now], not "the last 168 rows".
  * Only GENUINE LIVE hours count: an hour is live when raw_observations has an AQICN AQI or an
    OpenWeather temperature for it. Historical backfill and hours recovered from Open-Meteo/CAMS
    have neither, so they are left out. Hours where a metric was imputed are left out for it.
  * Model drift uses only real champion forecasts: no naive fallbacks, no bootstrap runs, no
    forecasts created long after their origin (retro-computed), and only targets whose actual
    value is a live, non-imputed observation.
  * Retraining is requested only when there is enough evidence (>= 72 live hours for a data
    check, >= 24 resolved forecasts from >= 12 origin hours for a model check), when the cooldown
    history could actually be read, and never because of AQI data drift alone (live AQICN AQI vs
    modelled CAMS training AQI differ by design: alert only).
  * The drift log upload waits for the Hopsworks job, keeps a local backup and records failures.

Actions: every check is written to the drift log. Any drift alerts the team. An extra training run
is requested when ANY model drifts, or when 3 or more eligible data features drift together. It is
requested at most once every 24 hours. The request is only a flag (GITHUB_OUTPUT retrain=true);
this agent never trains or registers a model.

Run:  python -m src.agents.drift_agent --dry-run
      python -m src.agents.drift_agent --dry-run --threshold-scale 0.1   (demo: forces drift events)
      python -m src.agents.drift_agent                                   (saves the drift log to Hopsworks)
"""
import argparse
import json
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents.logs import LOG_DIR, AgentLogger
from src.features.targets import RAIN_THRESHOLD_MM, build_training_frame
from src.training.champions import METRICS
from src.training.data import feature_columns, load_features_any, prepare_features, time_split

# feature checked for data drift -> the forecast metric it belongs to
DATA_FEATURES = {"temp": "temp", "humidity": "humidity", "precip": "precip", "wind_speed": "wind_speed",
                 "wind_dir_sin": "wind_dir", "wind_dir_cos": "wind_dir", "uv_index": "uv_index", "aqi": "aqi"}
# metric -> the imputation flag that says its value was filled in, not observed
IMPUTED_FLAG = {"temp": "temp_imputed", "humidity": "humidity_imputed", "precip": "precip_imputed",
                "wind_speed": "wind_speed_imputed", "wind_dir": "wind_dir_imputed", "uv_index": "uv_index_imputed",
                "aqi": "aqi_imputed", "rain_prob": "precip_imputed"}
# a raw row with any of these filled came from the live APIs (history/recovery never fills them)
LIVE_SOURCE_COLUMNS = ["aqicn_aqi", "ow_temp"]
# data drift in these features alerts the team but never triggers retraining on its own
ALERT_ONLY_DATA_FEATURES = {"aqi"}

PSI_WARN, PSI_DRIFT = 0.10, 0.25
RATIO_WARN, RATIO_DRIFT = 1.25, 1.50
LIVE_WINDOW_HOURS, MIN_LIVE_HOURS = 168, 72
SEASON_WINDOW_DAYS, MIN_BASELINE_ROWS = 30, 300
MODEL_WINDOW_HOURS, MIN_RESOLVED, MIN_FORECAST_ORIGINS = 168, 24, 12
MAX_FORECAST_DELAY_HOURS = 3  # a forecast created later than this after its origin was retro-computed
FORECAST_HORIZON_HOURS = 24
RETRAIN_DATA_FEATURES = 3
RETRAIN_COOLDOWN_HOURS = 24
DRIFT_LOG_BACKUP = "drift_log.jsonl"


def _as_bool(series):
    """Imputation flags may arrive as bool, 0/1 or 'True'/'False' text (CSV cache)."""
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def time_window(df, now, hours):
    """Rows whose timestamp index is in (now - hours, now]."""
    now = pd.Timestamp(now)
    return df[(df.index > now - pd.Timedelta(hours=hours)) & (df.index <= now)]


# ---------- live-source hours ----------
def live_source_hours(raw):
    """Hours (UTC) where raw_observations holds a genuine live observation."""
    if raw is None or len(raw) == 0:
        return pd.DatetimeIndex([], tz="UTC")
    times = raw["timestamp"] if "timestamp" in raw else raw.index.to_series()
    cols = [c for c in LIVE_SOURCE_COLUMNS if c in raw]
    if not cols:
        return pd.DatetimeIndex([], tz="UTC")
    mask = raw[cols].notna().any(axis=1).to_numpy()
    hours = pd.to_datetime(pd.Series(np.asarray(times)[mask]), utc=True).dt.floor("h")
    return pd.DatetimeIndex(hours.unique()).sort_values()


def read_live_hours(now, hours=LIVE_WINDOW_HOURS):
    """Reads only the two live-source columns of raw_observations for the window."""
    from src.features.feature_store import RAW_FG, read_window

    raw = read_window(RAW_FG, pd.Timestamp(now) - pd.Timedelta(hours=hours + 1), now, columns=LIVE_SOURCE_COLUMNS)
    return live_source_hours(raw)


def live_rows(features, live_hours, now, hours=LIVE_WINDOW_HOURS):
    """Feature rows inside the time window that are genuine live hours."""
    window = time_window(features, now, hours)
    if live_hours is None:
        return window.iloc[0:0]
    return window[window.index.isin(live_hours)]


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


def observed_values(live, feature, metric):
    """The live values of one feature, without the hours where its metric was imputed."""
    if feature not in live:
        return pd.Series(dtype=float)
    values = live[feature]
    flag = IMPUTED_FLAG.get(metric)
    if flag in live:
        values = values[~_as_bool(live[flag]).to_numpy()]
    return values.dropna()


def data_drift_checks(train, live, now, scale=1.0, window_hours=LIVE_WINDOW_HOURS):
    """`live` must already be the live, in-window rows (see live_rows)."""
    baseline, baseline_name = seasonal_baseline(train, now)
    rows = []
    for feature, metric in DATA_FEATURES.items():
        values = observed_values(live, feature, metric)
        row = {"metric": metric, "feature": feature, "drift_type": "data", "threshold": PSI_DRIFT * scale,
               "n_samples": len(values), "retrain_trigger": feature not in ALERT_ONLY_DATA_FEATURES}
        if len(values) < MIN_LIVE_HOURS or feature not in baseline:
            rows.append({**row, "score": np.nan, "status": "insufficient_data",
                         "details": f"only {len(values)} live, observed hours in the last {window_hours} h "
                                    f"(need {MIN_LIVE_HOURS})"})
            continue
        score = psi(baseline[feature], values)
        note = "" if row["retrain_trigger"] else " Alert only: live AQICN AQI differs from modelled CAMS training AQI by design."
        rows.append({**row, "score": score, "status": status_for(score, PSI_WARN * scale, PSI_DRIFT * scale),
                     "details": f"PSI of {len(values)} live hours in the last {window_hours} h vs {baseline_name} "
                                f"({len(baseline)} rows).{note}"})
    return rows


# ---------- model drift ----------
def actual_values(features):
    """Observed value of every metric per hour; NaN where that metric was imputed."""
    actual = pd.DataFrame({
        "aqi": features["aqi"], "temp": features["temp"], "precip": features["precip"],
        "humidity": features["humidity"], "uv_index": features["uv_index"],
        "wind_speed": features["wind_speed"], "wind_dir": features["wind_dir"],
        "rain_prob": (features["precip"] > RAIN_THRESHOLD_MM).astype(float),
    }, index=features.index)
    for metric, flag in IMPUTED_FLAG.items():
        if flag in features:
            actual.loc[_as_bool(features[flag]).to_numpy(), metric] = np.nan
    return actual


def eligible_forecasts(ledger, now, window_hours=MODEL_WINDOW_HOURS):
    """Ledger rows that genuinely test a champion model, with targets in (now - window, now].
    Returns (rows, counts of what was excluded and why)."""
    empty = pd.DataFrame(columns=["metric", "origin_time", "target_time", "forecast_value"])
    if ledger is None or len(ledger) == 0:
        return empty, {"in_window": 0, "invalid": 0, "eligible": 0}
    ledger = ledger.copy()
    for col in ("origin_time", "target_time", "created_at"):
        if col in ledger:
            ledger[col] = pd.to_datetime(ledger[col], utc=True)
    now = pd.Timestamp(now)
    in_window = (ledger["target_time"] > now - pd.Timedelta(hours=window_hours)) & (ledger["target_time"] <= now)
    fallback = ledger["model_type"].astype(str) == "naive_fallback"
    none = pd.Series(False, index=ledger.index)
    bootstrap = ledger["run_id"].astype(str).str.startswith("bootstrap") if "run_id" in ledger else none
    if "created_at" in ledger and "origin_time" in ledger:
        late = (ledger["created_at"] - ledger["origin_time"]) > pd.Timedelta(hours=MAX_FORECAST_DELAY_HOURS)
    else:
        late = none
    # Day 19: invalid or incomplete rows never test a model (missing/non-finite value, wrong horizon)
    value = pd.to_numeric(ledger["forecast_value"], errors="coerce").to_numpy(float, na_value=np.nan)
    invalid = pd.Series(~np.isfinite(value), index=ledger.index)
    if "origin_time" in ledger:
        invalid |= (ledger["target_time"] - ledger["origin_time"]) != pd.Timedelta(hours=FORECAST_HORIZON_HOURS)
    keep = in_window & ~fallback & ~bootstrap & ~late & ~invalid
    counts = {"in_window": int(in_window.sum()), "naive_fallback": int((in_window & fallback).sum()),
              "bootstrap": int((in_window & bootstrap).sum()), "retro_computed": int((in_window & late).sum()),
              "invalid": int((in_window & invalid).sum()), "eligible": int(keep.sum())}
    return ledger[keep], counts


def resolved_forecasts(ledger, features, now, live_hours, window_hours=MODEL_WINDOW_HOURS):
    """Eligible forecasts whose target hour is a live hour with an observed (not imputed) actual.
    Returns (rows with an 'actual' column, counts)."""
    eligible, counts = eligible_forecasts(ledger, now, window_hours)
    empty = pd.DataFrame(columns=["metric", "origin_time", "target_time", "forecast_value", "actual"])
    if live_hours is None:
        counts["resolved"] = 0
        counts["note"] = "live-source hours unknown, no forecast can be judged"
        return empty, counts
    actual = actual_values(features)
    actual = actual[actual.index.isin(live_hours)]
    parts = []
    for metric, sub in eligible.groupby("metric"):
        if metric in actual:
            sub = sub.copy()
            sub["actual"] = actual[metric].reindex(pd.DatetimeIndex(sub["target_time"])).to_numpy()
            parts.append(sub.dropna(subset=["actual"]))
    resolved = pd.concat(parts) if parts else empty
    counts["resolved"] = len(resolved)
    return resolved, counts


def forecast_error(metric, forecast, actual):
    error = np.asarray(forecast, float) - np.asarray(actual, float)
    return (error + 180) % 360 - 180 if metric == "wind_dir" else error  # direction is a circle


def model_drift_checks(resolved, champions, scale=1.0):
    rows = []
    for metric in METRICS:
        champion = champions.get(metric)
        expected = None if champion is None else champion[1].get("info", {}).get("val_scores", {}).get("rmse")
        sub = resolved[resolved["metric"] == metric] if len(resolved) else resolved
        origins = sub["origin_time"].nunique() if "origin_time" in sub and len(sub) else 0
        row = {"metric": metric, "feature": "", "drift_type": "model", "threshold": RATIO_DRIFT * scale,
               "n_samples": len(sub), "retrain_trigger": True}
        if expected is None or not expected > 0:
            rows.append({**row, "score": np.nan, "status": "insufficient_data", "details": "no validation RMSE stored for this champion"})
        elif len(sub) < MIN_RESOLVED or origins < MIN_FORECAST_ORIGINS:
            rows.append({**row, "score": np.nan, "status": "insufficient_data",
                         "details": f"only {len(sub)} resolved forecasts from {origins} origin hours "
                                    f"(need {MIN_RESOLVED} from {MIN_FORECAST_ORIGINS})"})
        else:
            error = forecast_error(metric, sub["forecast_value"], sub["actual"])
            recent = float(np.sqrt(np.mean(error ** 2)))
            ratio = recent / expected
            rows.append({**row, "score": ratio, "status": status_for(ratio, RATIO_WARN * scale, RATIO_DRIFT * scale),
                         "details": f"recent RMSE {recent:.3f} vs validation RMSE {expected:.3f} over {len(sub)} "
                                    f"forecasts from {origins} origin hours"})
    return rows


# ---------- decisions and actions ----------
def decide_actions(rows, last_retrain_request, now, cooldown_hours=RETRAIN_COOLDOWN_HOURS, history_known=True):
    """Sets row['action'] on every row and returns the overall decision.
    history_known=False means the earlier retrain requests could not be read: the cooldown cannot
    be checked, so no retraining is requested (fail safe)."""
    drifted = [r for r in rows if r["status"] == "drift"]
    triggers = [r for r in drifted if r.get("retrain_trigger", True)]
    model_drift = [r for r in triggers if r["drift_type"] == "model"]
    data_drift = [r for r in triggers if r["drift_type"] == "data"]
    alert_only = [r for r in drifted if not r.get("retrain_trigger", True)]
    wants_retrain = bool(model_drift) or len(data_drift) >= RETRAIN_DATA_FEATURES
    in_cooldown = (last_retrain_request is not None
                   and pd.Timestamp(now) - pd.Timestamp(last_retrain_request) < pd.Timedelta(hours=cooldown_hours))
    retrain = wants_retrain and history_known and not in_cooldown

    for r in rows:
        if r["status"] == "drift":
            r["action"] = "retrain_requested" if retrain and any(r is t for t in triggers) else "alert_team"
        else:
            r["action"] = "logged" if r["status"] == "warning" else "none"

    parts = []
    if model_drift:
        parts.append("model drift in " + ", ".join(sorted({r["metric"] for r in model_drift})))
    if data_drift:
        parts.append(f"data drift in {len(data_drift)} feature(s): " + ", ".join(r["feature"] for r in data_drift))
    if alert_only:
        parts.append("alert-only data drift in " + ", ".join(r["feature"] for r in alert_only))
    # A check without enough data is not a check that found no drift (Day 27): say how many were really assessed.
    assessed = sum(r["status"] != "insufficient_data" for r in rows)
    unassessed = len(rows) - assessed
    if parts:
        reason = "; ".join(parts)
    elif not assessed:
        reason = "drift not assessed: not enough data"
    elif unassessed:
        reason = f"no drift in {assessed} assessed check(s); {unassessed} not assessed (not enough data)"
    else:
        reason = "no drift"
    if wants_retrain and not history_known:
        reason += " (earlier retrain requests could not be read, so no retraining is requested)"
    elif wants_retrain and in_cooldown:
        reason += f" (retraining already requested within {cooldown_hours} hours, not requesting again)"
    return {"retrain": retrain, "wants_retrain": wants_retrain, "n_drift": len(drifted), "reason": reason,
            "assessed": assessed, "not_assessed": unassessed}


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


# ---------- drift log ----------
LOG_COLUMNS = ["event_id", "timestamp", "run_id", "metric", "feature_name", "drift_type", "score", "threshold",
               "n_samples", "status", "action", "details"]


def to_log_frame(rows, now, run_id):
    """One row per check, with fixed, explicit types (string / timestamp / double / bigint).
    The column is called feature_name, not feature (Day 17: see docs/drift_monitoring.md)."""
    frame = pd.DataFrame([{
        "event_id": uuid.uuid4().hex, "timestamp": pd.Timestamp(now), "run_id": str(run_id),
        "metric": str(r["metric"]), "feature_name": str(r["feature"]), "drift_type": str(r["drift_type"]),
        "score": float(r["score"]), "threshold": float(r["threshold"]), "n_samples": int(r.get("n_samples", 0)),
        "status": str(r["status"]), "action": str(r["action"]), "details": str(r["details"]),
    } for r in rows], columns=LOG_COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.astype({"score": "float64", "threshold": "float64", "n_samples": "int64"})


def backup_drift_log(frame, log_dir=LOG_DIR):
    Path(log_dir).mkdir(exist_ok=True)
    with open(Path(log_dir) / DRIFT_LOG_BACKUP, "a", encoding="utf-8") as file:
        file.write(frame.to_json(orient="records", lines=True, date_format="iso") + "\n")


def save_drift_log(frame, logger, write=None, log_dir=LOG_DIR):
    """Local backup first, then upload and WAIT for the Hopsworks job. A failure is printed as an
    error and recorded in the decision log (which is uploaded separately), never swallowed."""
    backup_drift_log(frame, log_dir)
    if write is None:
        from src.agents.storage import write_fg

        write = lambda df: write_fg("drift_log", df, ["event_id"],
                                    "Every drift check: time, metric, drift type, score, threshold, action", wait=True)
    try:
        write(frame)
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        print(f"[ERROR] Could not upload the drift log (local backup kept in {log_dir}/{DRIFT_LOG_BACKUP}): {message}")
        logger.log_decision("drift_agent", "drift_log_upload_failed", {"rows": len(frame), "error": message[:2000]})
        return False
    logger.log_decision("drift_agent", "drift_log_saved", {"rows": len(frame)})
    print(f"[OK] Saved {len(frame)} drift checks to the drift_log feature group.")
    return True


def last_retrain_from_tables(drift_log, decision_log):
    """Newest retrain request found in the drift log, else in the drift agent's decision log."""
    times = []
    if drift_log is not None and len(drift_log):
        sent = drift_log[drift_log["action"] == "retrain_requested"]
        times += list(pd.to_datetime(sent["timestamp"], utc=True))
    if decision_log is not None and len(decision_log):
        rows = decision_log[(decision_log["agent"] == "drift_agent") & (decision_log["decision"] == "drift_check_finished")]
        for ts, details in zip(rows["timestamp"], rows["details"]):
            try:
                if json.loads(details).get("retrain") is True:
                    times.append(pd.to_datetime(ts, utc=True))
            except (TypeError, ValueError):
                continue
    return max(times) if times else None


def read_last_retrain_request():
    """Returns (time of the last retrain request or None, history_known).
    history_known is False when Hopsworks could not be read: the caller must not request retraining."""
    try:
        from src.agents.storage import read_fg_if_exists

        return last_retrain_from_tables(read_fg_if_exists("drift_log"), read_fg_if_exists("agent_decision_log")), True
    except Exception as error:
        print(f"[WARNING] Could not read earlier retrain requests ({type(error).__name__}: {error}).")
        return None, False


def run_drift_checks(features, champions, now, logger, offline=False, dry_run=False, scale=1.0):
    """The whole drift check on already-loaded features and champions (used by main and by the
    LangGraph drift node). Saves the drift log, alerts the team and sets the GitHub output unless
    dry_run. Does NOT flush the logger: the caller does that once per run.
    Returns {"rows", "outcome", "forecast_counts", "live_hours"}."""
    run_id = logger.run_id
    train_df, _ = build_training_frame(features)
    train, _val = time_split(train_df.dropna(subset=feature_columns()))

    live_hours = None
    if offline:
        print("[INFO] Offline: live-source hours cannot be read, so drift checks report insufficient data.")
    else:
        try:
            live_hours = read_live_hours(now)
        except Exception as error:
            print(f"[WARNING] Could not read live-source hours ({error}). Drift cannot be judged.")
    live = live_rows(features, live_hours, now)
    window = time_window(features, now, LIVE_WINDOW_HOURS)
    print(f"[INFO] Last {LIVE_WINDOW_HOURS} h: {len(window)} feature rows, "
          f"{'unknown' if live_hours is None else len(live)} of them genuine live hours.")
    rows = data_drift_checks(train, live, now, scale)

    counts = {}
    try:
        if offline:
            raise RuntimeError("offline mode")
        from src.forecast.ledger import read_ledger

        resolved, counts = resolved_forecasts(read_ledger(hours=MODEL_WINDOW_HOURS + 48), features, now, live_hours)
    except Exception as error:
        print(f"[WARNING] Could not read the Forecast Ledger ({error}). Model drift cannot be checked.")
        resolved = pd.DataFrame(columns=["metric", "origin_time", "forecast_value", "actual"])
    print(f"[INFO] Forecast Ledger, last {MODEL_WINDOW_HOURS} h: {counts or 'not available'}")
    rows += model_drift_checks(resolved, champions, scale)

    if offline:
        last_request, history_known = None, False
    else:
        last_request, history_known = read_last_retrain_request()
    outcome = decide_actions(rows, last_request, now, history_known=history_known)

    print(f"\n{'check':<26}{'score':>9}{'threshold':>11}{'n':>6}  {'status':<18}action")
    for r in rows:
        name = f"{r['drift_type']}: {r['feature'] or r['metric']}"
        score = "n/a" if pd.isna(r["score"]) else f"{r['score']:.3f}"
        print(f"{name:<26}{score:>9}{r['threshold']:>11.3f}{r['n_samples']:>6}  {r['status']:<18}{r['action']}")
    print(f"\nDecision: {outcome['reason']}. Extra training run requested: {outcome['retrain']}")

    logger.log_decision("drift_agent", "drift_check_finished", {
        "retrain": outcome["retrain"], "wants_retrain": outcome["wants_retrain"], "drift_events": outcome["n_drift"],
        "reason": outcome["reason"], "assessed": outcome["assessed"], "not_assessed": outcome["not_assessed"],
        "live_hours": None if live_hours is None else len(live), "forecasts": counts})
    if not dry_run:
        save_drift_log(to_log_frame(rows, now, run_id), logger)
        if outcome["n_drift"]:
            print(f"[OK] Team alerted via: {notify_team(team_message(rows, outcome, now))}")
        set_github_output(outcome["retrain"])
    return {"rows": rows, "outcome": outcome, "forecast_counts": counts,
            "live_hours": None if live_hours is None else len(live)}


def main(local=False, offline=False, dry_run=False, scale=1.0):
    from src.forecast.forecast import load_champions
    from src.training.registry import get_registry

    now = pd.Timestamp.now(tz="UTC")
    logger = AgentLogger(now.strftime("%Y%m%d%H%M"))
    features = prepare_features(load_features_any(offline))
    champions = load_champions(get_registry(local))
    run_drift_checks(features, champions, now, logger, offline, dry_run, scale)
    logger.flush(upload=not dry_run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--threshold-scale", type=float, default=1.0, help="multiply all thresholds (0.1 forces drift for a demo)")
    args = parser.parse_args()
    main(args.local, args.offline, args.dry_run, args.threshold_scale)
