"""Checks for drift detection: PSI, seasonal baseline, time windows, live-only hours, data drift,
eligible forecasts, model drift, retrain rules and safeguards, and drift log persistence.
Offline: no API or Hopsworks calls; files are written to temporary folders only."""
import json
import os
import tempfile

import numpy as np
import pandas as pd

from src.agents import drift_agent as d
from src.agents.logs import AgentLogger
from src.training.champions import METRICS

rng = np.random.default_rng(0)
NOW = pd.Timestamp("2026-12-12 12:00", tz="UTC")

# 1. PSI: same distribution is small; a shifted one is large; zero-heavy rain works; edge cases do not crash
assert d.psi(rng.normal(0, 1, 5000), rng.normal(0, 1, 500)) < 0.1
assert d.psi(rng.normal(0, 1, 5000), rng.normal(1.5, 1, 500)) > 0.25
dry = np.where(rng.random(5000) < 0.05, rng.random(5000), 0.0)
assert d.psi(dry, np.where(rng.random(300) < 0.05, rng.random(300), 0.0)) < 0.1
assert d.psi(dry, np.where(rng.random(300) < 0.30, rng.random(300), 0.0)) > 0.25
assert d.psi(np.ones(100), np.ones(50)) == 0.0
assert d.psi([1, 2, np.nan, 3] * 50, [1, 2, 3] * 20) < 0.5
assert np.isnan(d.psi([], [1, 2]))

# 2. seasonal baseline: only rows near the same day of year; all rows if too few
idx = pd.date_range("2024-12-05", periods=24 * 600, freq="h", tz="UTC")
train = pd.DataFrame({"x": 1.0}, index=idx)
base, name = d.seasonal_baseline(train, pd.Timestamp("2026-12-06", tz="UTC"))
doy = np.abs(np.asarray(base.index.dayofyear) - 340)
assert len(base) < len(train) and np.minimum(doy, 365 - doy).max() <= 30 and "same season" in name
summer_only = train[(train.index.month >= 6) & (train.index.month <= 8)]
base, name = d.seasonal_baseline(summer_only, pd.Timestamp("2026-12-06", tz="UTC"))
assert len(base) == len(summer_only) and name == "all training data"
print("[ok] PSI and seasonal baseline")

# 3. time windows are clock time, not row counts.
#    Regression for the Day 14 bug: "last 168 rows" reached back over a gap into old data.
hours = pd.date_range(NOW - pd.Timedelta(hours=400), NOW, freq="h", tz="UTC")
gappy = pd.DataFrame({"temp": 1.0}, index=hours.delete(slice(250, 380)))   # 130-hour hole before now
window = d.time_window(gappy, NOW, 168)
assert window.index.min() > NOW - pd.Timedelta(hours=168) and window.index.max() <= NOW
assert len(window) < 168 and len(gappy.tail(168)) == 168          # the old method took 168 rows anyway
assert gappy.tail(168).index.min() < NOW - pd.Timedelta(hours=168)
future = pd.DataFrame({"temp": 1.0}, index=[NOW + pd.Timedelta(hours=1)])
assert len(d.time_window(pd.concat([window, future]), NOW, 168)) == len(window)   # nothing after now
print("[ok] clock-time windows")

# 4. live-source hours: AQICN AQI or OpenWeather temperature present = live.
#    Backfill and Open-Meteo/CAMS recovery rows have neither, so they are not live.
raw = pd.DataFrame({
    "timestamp": pd.date_range(NOW - pd.Timedelta(hours=5), periods=6, freq="h", tz="UTC"),
    "aqicn_aqi": [np.nan, np.nan, 150.0, np.nan, 160.0, np.nan],
    "ow_temp":   [np.nan, np.nan, 20.0, 21.0, np.nan, np.nan],
    "temp":      [18.0, 18.5, 20.0, 21.0, 21.5, 22.0],                     # every row has a core value
})
live_hours = d.live_source_hours(raw)
assert list(live_hours) == list(raw["timestamp"][[2, 3, 4]])
assert len(d.live_source_hours(raw.drop(columns=["aqicn_aqi", "ow_temp"]))) == 0
assert len(d.live_source_hours(None)) == 0
feat6 = raw.set_index("timestamp")[["temp"]]
assert list(d.live_rows(feat6, live_hours, NOW).index) == list(live_hours)
assert len(d.live_rows(feat6, None, NOW)) == 0                      # unknown -> nothing counts as live
print("[ok] live-source hours")

# 5. data drift: only the shifted feature is flagged; imputed hours do not count; too few live hours are not judged
n = 24 * 600
train = pd.DataFrame({f: rng.normal(10, 2, n) for f in d.DATA_FEATURES}, index=idx)
live = pd.DataFrame({f: rng.normal(10, 2, 168) for f in d.DATA_FEATURES},
                    index=pd.date_range(NOW - pd.Timedelta(hours=167), NOW, freq="h", tz="UTC"))
live["temp"] += 6
rows = {r["feature"]: r for r in d.data_drift_checks(train, live, NOW)}
assert rows["temp"]["status"] == "drift" and rows["humidity"]["status"] == "ok" and len(rows) == 8
assert rows["wind_dir_sin"]["metric"] == "wind_dir" and rows["temp"]["n_samples"] == 168
assert rows["aqi"]["retrain_trigger"] is False and rows["temp"]["retrain_trigger"] is True
short = d.data_drift_checks(train, live.head(10), NOW)
assert all(r["status"] == "insufficient_data" for r in short)
forced = d.data_drift_checks(train, live, NOW, scale=0.01)  # tiny thresholds
assert all(r["status"] == "drift" for r in forced)
# imputation flags, also as text from the CSV cache: 100 imputed temp hours leave 68 < 72
flagged = live.copy()
flagged["temp_imputed"] = ["True"] * 100 + ["False"] * 68
flagged["humidity_imputed"] = False
rows = {r["feature"]: r for r in d.data_drift_checks(train, flagged, NOW)}
assert rows["temp"]["status"] == "insufficient_data" and rows["temp"]["n_samples"] == 68
assert rows["humidity"]["n_samples"] == 168
# regression for the 2026-12-06 check: 167 backfill hours + 1 live hour must not be judged
all_rows = live.copy()
one_live = all_rows.index[-1:]
rows = d.data_drift_checks(train, d.live_rows(all_rows, one_live, NOW), NOW)
assert all(r["status"] == "insufficient_data" and r["n_samples"] <= 1 for r in rows)
print("[ok] data drift on live, observed hours only")

# 6. eligible forecasts: no naive fallback, no bootstrap, no retro-computed rows, target in window
t = lambda h: NOW + pd.Timedelta(hours=h)
ledger = pd.DataFrame({
    "metric":        ["aqi"] * 9,
    "origin_time":   [t(-30), t(-30), t(-30), t(-40), t(-200), t(-10), t(-48), t(-30), t(-20)],
    "target_time":   [t(-6),  t(-6),  t(-6),  t(-16), t(-176), t(14), t(-24), t(-6), t(-6)],
    "created_at":    [t(-30), t(-30), t(-30), t(-39.5), t(-200), t(-10), t(-2), t(-30), t(-20)],
    "model_type":    ["ridge", "naive_fallback", "ridge", "rf", "ridge", "ridge", "ridge", "ridge", "ridge"],
    "run_id":        ["r1", "r1", "bootstrap-1", "r2", "r3", "r4", "r5", "r6", "r7"],
    "forecast_value": [1.0] * 7 + [np.nan, 1.0],
})
# rows: 0 ok | 1 fallback | 2 bootstrap | 3 ok | 4 target too old | 5 target in the future | 6 retro-computed
#       7 missing value (invalid) | 8 14-hour horizon (invalid)
eligible, counts = d.eligible_forecasts(ledger, NOW)
assert sorted(eligible.index) == [0, 3]
assert counts == {"in_window": 7, "naive_fallback": 1, "bootstrap": 1, "retro_computed": 1, "invalid": 2, "eligible": 2}
assert d.eligible_forecasts(None, NOW)[1]["eligible"] == 0
print("[ok] eligible forecasts")

# 7. resolved forecasts: the actual must be a live hour where that metric was observed
hours = pd.date_range(NOW - pd.Timedelta(hours=99), NOW, freq="h", tz="UTC")
feat = pd.DataFrame({"aqi": np.arange(100.0), "temp": 20.0, "precip": 0.0, "humidity": 50.0,
                     "uv_index": 1.0, "wind_speed": 2.0, "wind_dir": 90.0,
                     "aqi_imputed": False, "precip_imputed": False}, index=hours)
feat.loc[hours[50], "precip"] = 2.0
feat.loc[hours[60], "aqi_imputed"] = True
ledger = pd.DataFrame({
    "metric":      ["aqi", "aqi", "aqi", "aqi", "rain_prob"],
    "target_time": [hours[10], hours[20], hours[60], hours[30], hours[50]],
    "model_type":  ["ridge", "naive_fallback", "ridge", "ridge", "ridge"],
    "run_id":      "r",
    "forecast_value": [11.0, 20.0, 5.0, 7.0, 0.4],
})
ledger["origin_time"] = ledger["target_time"] - pd.Timedelta(hours=24)
ledger["created_at"] = ledger["origin_time"]
live_h = hours.delete(30)                                   # hour 30 came from recovery, not live
res, counts = d.resolved_forecasts(ledger, feat, NOW, live_h)
assert sorted(res["metric"]) == ["aqi", "rain_prob"] and counts["resolved"] == 2
assert res[res.metric == "aqi"]["actual"].iloc[0] == 10.0 and res[res.metric == "rain_prob"]["actual"].iloc[0] == 1.0
res, counts = d.resolved_forecasts(ledger, feat, NOW, None)
assert len(res) == 0 and counts["resolved"] == 0 and "unknown" in counts["note"]
print("[ok] resolved forecasts use live, observed actuals")

# 8. model drift: ratio of recent error to validation error, with enough forecasts AND origin hours
champions = {m: (1, {"info": {"val_scores": {"rmse": 1.0}}}) for m in METRICS}
champions["uv_index"] = None  # no champion


def resolved(metric, errors, forecast=10.0, origins=None):
    errors = np.asarray(errors, float)
    count = len(errors)
    origin = pd.date_range(NOW - pd.Timedelta(hours=100), periods=count, freq="h", tz="UTC")
    if origins is not None:
        origin = origin[:origins].repeat(int(np.ceil(count / origins)))[:count]
    return pd.DataFrame({"metric": metric, "forecast_value": forecast, "actual": forecast - errors, "origin_time": origin})


frames = [
    resolved("aqi", rng.choice([-2.0, 2.0], 48)),            # RMSE 2.0 -> ratio 2.0 -> drift
    resolved("temp", rng.choice([-1.1, 1.1], 48)),           # ratio 1.1 -> ok
    resolved("humidity", rng.choice([-1.3, 1.3], 48)),       # ratio 1.3 -> warning
    resolved("wind_dir", [-2.0] * 24 + [2.0] * 24, 359.0),   # forecast 359 vs actual 1 / 357: circular error 2
    resolved("rain_prob", [0.5] * 10),                       # only 10 forecasts -> not judged
    resolved("wind_speed", [3.0] * 30, origins=2),           # 30 forecasts but from 2 origin hours -> not judged
]
frames[3]["actual"] = [1.0] * 24 + [357.0] * 24
result = {r["metric"]: r for r in d.model_drift_checks(pd.concat(frames), champions)}
assert result["aqi"]["status"] == "drift" and abs(result["aqi"]["score"] - 2.0) < 1e-9
assert result["temp"]["status"] == "ok" and result["humidity"]["status"] == "warning"
assert result["wind_dir"]["status"] == "drift" and abs(result["wind_dir"]["score"] - 2.0) < 1e-9
assert result["rain_prob"]["status"] == "insufficient_data" and result["uv_index"]["status"] == "insufficient_data"
assert result["wind_speed"]["status"] == "insufficient_data" and "2 origin hours" in result["wind_speed"]["details"]
assert result["precip"]["status"] == "insufficient_data" and result["precip"]["n_samples"] == 0
print("[ok] model drift")

# 9. retrain rules and safeguards
now = pd.Timestamp("2026-12-06 12:00", tz="UTC")


def mk(status, kind="data", metric="temp", feat_="temp", trigger=True):
    return {"metric": metric, "feature": feat_, "drift_type": kind, "status": status, "score": 1.0,
            "threshold": 0.25, "details": "", "n_samples": 100, "retrain_trigger": trigger}


one = [mk("drift"), mk("ok", metric="humidity", feat_="humidity")]
out = d.decide_actions(one, None, now)
assert not out["retrain"] and one[0]["action"] == "alert_team" and one[1]["action"] == "none"
three = [mk("drift", metric=f, feat_=f) for f in ("temp", "humidity", "precip")]
out = d.decide_actions(three, None, now)
assert out["retrain"] and all(r["action"] == "retrain_requested" for r in three)
model = [mk("drift", kind="model", metric="aqi", feat_="")]
assert d.decide_actions(model, None, now)["retrain"]
assert not d.decide_actions([mk("drift", kind="model", feat_="")], now - pd.Timedelta(hours=2), now)["retrain"]   # cooldown
assert d.decide_actions([mk("drift", kind="model", feat_="")], now - pd.Timedelta(hours=30), now)["retrain"]
warn = [mk("warning")]
out = d.decide_actions(warn, None, now)
assert not out["retrain"] and warn[0]["action"] == "logged" and out["n_drift"] == 0 and out["reason"] == "no drift"
# Day 27: checks without enough data are never reported as "no drift"
short = {**mk("insufficient_data"), "score": np.nan}
out = d.decide_actions([dict(short), dict(short)], None, now)
assert out["reason"] == "drift not assessed: not enough data" and (out["assessed"], out["not_assessed"]) == (0, 2)
out = d.decide_actions([mk("ok"), dict(short)], None, now)
assert out["reason"] == "no drift in 1 assessed check(s); 1 not assessed (not enough data)" and not out["retrain"]
assert d.decide_actions([], None, now)["reason"] == "drift not assessed: not enough data"
# AQI data drift is alert-only: aqi + 2 other features is not 3 eligible triggers
mixed = [mk("drift", metric="aqi", feat_="aqi", trigger=False), mk("drift", feat_="temp"), mk("drift", metric="humidity", feat_="humidity")]
out = d.decide_actions(mixed, None, now)
assert not out["retrain"] and not out["wants_retrain"] and out["n_drift"] == 3
assert all(r["action"] == "alert_team" for r in mixed) and "alert-only data drift in aqi" in out["reason"]
# with 3 eligible features + AQI, only the eligible rows carry retrain_requested
mixed4 = mixed + [mk("drift", metric="precip", feat_="precip")]
out = d.decide_actions(mixed4, None, now)
assert out["retrain"] and mixed4[0]["action"] == "alert_team" and all(r["action"] == "retrain_requested" for r in mixed4[1:])
# history could not be read -> cooldown unknown -> no request (fail safe)
out = d.decide_actions([mk("drift", kind="model", feat_="")], None, now, history_known=False)
assert out["wants_retrain"] and not out["retrain"] and "could not be read" in out["reason"]
# insufficient data never triggers anything
out = d.decide_actions([{**mk("insufficient_data"), "score": np.nan}], None, now)
assert not out["wants_retrain"] and out["n_drift"] == 0
print("[ok] retrain rules and safeguards")

# 10. last retrain request: from the drift log, else from the drift agent's decision log
drift_log = pd.DataFrame({"timestamp": [now - pd.Timedelta(hours=5), now - pd.Timedelta(hours=1)],
                          "action": ["retrain_requested", "alert_team"]})
decisions = pd.DataFrame({
    "timestamp": [now - pd.Timedelta(hours=3), now - pd.Timedelta(hours=2), now - pd.Timedelta(hours=1)],
    "agent": ["drift_agent", "drift_agent", "alert_agent"],
    "decision": ["drift_check_finished"] * 3,
    "details": [json.dumps({"retrain": True}), json.dumps({"retrain": False}), json.dumps({"retrain": True})],
})
assert d.last_retrain_from_tables(drift_log, None) == now - pd.Timedelta(hours=5)
assert d.last_retrain_from_tables(None, decisions) == now - pd.Timedelta(hours=3)
assert d.last_retrain_from_tables(drift_log, decisions) == now - pd.Timedelta(hours=3)
assert d.last_retrain_from_tables(None, None) is None
print("[ok] last retrain request lookup")

# 11. outputs: GitHub flag, team report file, log table with explicit types
path = tempfile.mktemp()
os.environ["GITHUB_OUTPUT"] = path
d.set_github_output(True)
d.set_github_output(False)
assert open(path).read() == "retrain=true\nretrain=false\n"
os.environ.pop("GITHUB_OUTPUT")
os.chdir(tempfile.mkdtemp())
os.environ.pop("ALERT_WEBHOOK_URL", None)
assert d.notify_team("hello") == "file" and open("drift_report.md").read().strip() == "hello"
insufficient = [{**mk("insufficient_data"), "score": np.nan, "action": "none", "n_samples": 3}]
model_row = [{**mk("ok", kind="model", feat_=""), "action": "none"}]
frame = d.to_log_frame(insufficient + three + model_row, now, 202612061212)
assert list(frame.columns) == d.LOG_COLUMNS and "feature" not in frame.columns
assert frame["event_id"].is_unique and len(frame) == 5
assert str(frame["timestamp"].dtype) == "datetime64[ns, UTC]"
assert frame["score"].dtype == "float64" and frame["n_samples"].dtype == "int64" and frame["run_id"].iloc[0] == "202612061212"
message = d.team_message(three, d.decide_actions(three, None, now), now)
assert "requested: yes" in message.lower() and "DRIFT data drift, temp" in message
print("[ok] outputs and log frame")

# 12. drift log persistence: local backup always; a failed upload is reported and logged, not swallowed
log_dir = tempfile.mkdtemp()
logger = AgentLogger("run1")
captured = []


def broken_write(df):
    raise RuntimeError("insert job failed")


assert d.save_drift_log(frame, logger, write=broken_write, log_dir=log_dir) is False
assert logger.decisions[-1]["decision"] == "drift_log_upload_failed"
assert "RuntimeError: insert job failed" in logger.decisions[-1]["details"]
assert d.save_drift_log(frame, logger, write=captured.append, log_dir=log_dir) is True
assert logger.decisions[-1]["decision"] == "drift_log_saved" and len(captured) == 1 and len(captured[0]) == 5
backup = [json.loads(line) for line in open(os.path.join(log_dir, d.DRIFT_LOG_BACKUP)) if line.strip()]
assert len(backup) == 10 and backup[0]["feature_name"] == "temp"     # both runs backed up locally
print("[ok] drift log persistence")

# 13. the whole check (Day 23): when the evidence cannot be read, nothing is judged and nothing is requested
from src.training.data import prepare_features

hours = pd.date_range(NOW - pd.Timedelta(hours=1499), NOW, freq="h", tz="UTC")
base = pd.DataFrame({**{m: rng.normal(10, 2, 1500) for m in ("temp", "humidity", "wind_speed", "precip", "uv_index", "aqi")},
                     "wind_dir": rng.uniform(0, 360, 1500)}, index=hours.rename("timestamp"))
from src.features.engineer import add_features

features = prepare_features(add_features(base))
features.iloc[-168:, features.columns.get_loc("temp")] += 50              # an obvious shift, if it could be judged
none = {m: None for m in METRICS}


def whole_check(**kwargs):
    run_logger = AgentLogger("t")
    return d.run_drift_checks(features, none, NOW, run_logger, dry_run=True, **kwargs), run_logger


def refuse(*args, **kwargs):
    raise ConnectionError("Hopsworks is down")


result, run_logger = whole_check(offline=True)
assert {r["status"] for r in result["rows"]} == {"insufficient_data"} and len(result["rows"]) == 16
assert result["outcome"]["retrain"] is False and result["live_hours"] is None
assert run_logger.decisions[-1]["decision"] == "drift_check_finished"
d.read_live_hours = refuse                                                # online, but every read fails
import src.agents.storage as storage
import src.forecast.ledger as ledger_module

storage.read_fg_if_exists = ledger_module.read_ledger = refuse
result, _ = whole_check()
assert {r["status"] for r in result["rows"]} == {"insufficient_data"} and result["outcome"]["retrain"] is False
d.read_live_hours = lambda now: hours[-168:]                              # live hours known: the shift is found ...
result, _ = whole_check()
found = {r["feature"]: r["status"] for r in result["rows"] if r["drift_type"] == "data"}
assert found["temp"] == "drift" and found["humidity"] != "drift" and result["live_hours"] == 168
assert result["outcome"]["retrain"] is False                              # ... but the retrain history is unknown
print("[ok] whole drift check with unreadable sources")

print("All drift agent checks passed.")
