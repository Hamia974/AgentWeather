"""Checks for drift detection: PSI, seasonal baseline, data drift, model drift, retrain rules."""
import os
import tempfile

import numpy as np
import pandas as pd

from src.agents import drift_agent as d
from src.training.champions import METRICS

rng = np.random.default_rng(0)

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

# 3. data drift: only the shifted feature is flagged; too little live data is not judged
n = 24 * 600
train = pd.DataFrame({f: rng.normal(10, 2, n) for f in d.DATA_FEATURES}, index=idx)
live = pd.DataFrame({f: rng.normal(10, 2, 168) for f in d.DATA_FEATURES}, index=pd.date_range("2026-12-01", periods=168, freq="h", tz="UTC"))
live["temp"] += 6
rows = {r["feature"]: r for r in d.data_drift_checks(train, live, pd.Timestamp("2026-12-06", tz="UTC"))}
assert rows["temp"]["status"] == "drift" and rows["aqi"]["status"] == "ok" and len(rows) == 8
assert rows["wind_dir_sin"]["metric"] == "wind_dir"
short = d.data_drift_checks(train, live.head(10), pd.Timestamp("2026-12-06", tz="UTC"))
assert all(r["status"] == "insufficient_data" for r in short)
forced = d.data_drift_checks(train, live, pd.Timestamp("2026-12-06", tz="UTC"), scale=0.01)  # tiny thresholds
assert all(r["status"] == "drift" for r in forced)

# 4. model drift: the ratio of recent error to validation error
champions = {m: (1, {"info": {"val_scores": {"rmse": 1.0}}}) for m in METRICS}
champions["uv_index"] = None  # no champion


def resolved(metric, errors, forecast=10.0):
    errors = np.asarray(errors, float)
    return pd.DataFrame({"metric": metric, "forecast_value": forecast, "actual": forecast - errors})


frames = [
    resolved("aqi", rng.choice([-2.0, 2.0], 48)),            # RMSE 2.0 -> ratio 2.0 -> drift
    resolved("temp", rng.choice([-1.1, 1.1], 48)),           # ratio 1.1 -> ok
    resolved("humidity", rng.choice([-1.3, 1.3], 48)),       # ratio 1.3 -> warning
    resolved("wind_dir", [-2.0] * 24 + [2.0] * 24, 359.0),   # forecast 359 vs actual 1 / 361: circular error 2
    resolved("rain_prob", [0.5] * 10),                       # only 10 forecasts -> not judged
]
frames[3]["actual"] = [1.0] * 24 + [357.0] * 24            # 359 vs 1 -> error -2 ; 359 vs 357 -> +2
result = {r["metric"]: r for r in d.model_drift_checks(pd.concat(frames), champions)}
assert result["aqi"]["status"] == "drift" and abs(result["aqi"]["score"] - 2.0) < 1e-9
assert result["temp"]["status"] == "ok" and result["humidity"]["status"] == "warning"
assert result["wind_dir"]["status"] == "drift" and abs(result["wind_dir"]["score"] - 2.0) < 1e-9
assert result["rain_prob"]["status"] == "insufficient_data" and result["uv_index"]["status"] == "insufficient_data"
assert result["precip"]["status"] == "insufficient_data"  # no forecasts at all

# 5. resolved_forecasts: attaches the actual value, drops future targets and naive fallbacks
hours = pd.date_range("2026-12-01", periods=100, freq="h", tz="UTC")
feat = pd.DataFrame({"aqi": np.arange(100.0), "temp": 20.0, "precip": 0.0, "humidity": 50.0,
                     "uv_index": 1.0, "wind_speed": 2.0, "wind_dir": 90.0}, index=hours)
feat.loc[hours[50], "precip"] = 2.0
ledger = pd.DataFrame({
    "metric": ["aqi", "aqi", "aqi", "rain_prob"],
    "target_time": [hours[10], hours[20], hours[99] + pd.Timedelta(hours=5), hours[50]],  # 3rd is in the future
    "model_type": ["ridge", "naive_fallback", "ridge", "ridge"],                          # 2nd is a fallback
    "forecast_value": [11.0, 20.0, 5.0, 0.4],
})
res = d.resolved_forecasts(ledger, feat)
assert sorted(res["metric"]) == ["aqi", "rain_prob"]
assert res[res.metric == "aqi"]["actual"].iloc[0] == 10.0 and res[res.metric == "rain_prob"]["actual"].iloc[0] == 1.0

# 6. retrain rules
now = pd.Timestamp("2026-12-06 12:00", tz="UTC")
mk = lambda status, kind="data", metric="aqi", feat_="aqi": {"metric": metric, "feature": feat_, "drift_type": kind, "status": status, "score": 1.0, "threshold": 0.25, "details": ""}
one = [mk("drift"), mk("ok", metric="temp", feat_="temp")]
out = d.decide_actions(one, None, now)
assert not out["retrain"] and one[0]["action"] == "alert_team" and one[1]["action"] == "none"
three = [mk("drift", feat_=f) for f in ("aqi", "temp", "humidity")]
out = d.decide_actions(three, None, now)
assert out["retrain"] and all(r["action"] == "retrain_requested" for r in three)
model = [mk("drift", kind="model", metric="aqi", feat_="")]
assert d.decide_actions(model, None, now)["retrain"]
assert not d.decide_actions([mk("drift", kind="model", metric="aqi", feat_="")], now - pd.Timedelta(hours=2), now)["retrain"]   # cooldown
assert d.decide_actions([mk("drift", kind="model", metric="aqi", feat_="")], now - pd.Timedelta(hours=30), now)["retrain"]
warn = [mk("warning")]
out = d.decide_actions(warn, None, now)
assert not out["retrain"] and warn[0]["action"] == "logged" and out["n_drift"] == 0 and out["reason"] == "no drift"

# 7. outputs: GitHub flag, team report file, log table
path = tempfile.mktemp()
os.environ["GITHUB_OUTPUT"] = path
d.set_github_output(True)
d.set_github_output(False)
assert open(path).read() == "retrain=true\nretrain=false\n"
os.chdir(tempfile.mkdtemp())
os.environ.pop("ALERT_WEBHOOK_URL", None)
assert d.notify_team("hello") == "file" and open("drift_report.md").read().strip() == "hello"
insufficient = [{**mk("insufficient_data"), "score": np.nan, "action": "none"}]
frame = d.to_log_frame(insufficient + three, now, "run1")
assert list(frame.columns) == ["event_id", "timestamp", "run_id", "metric", "feature", "drift_type", "score", "threshold", "status", "action", "details"]
assert frame["event_id"].is_unique and len(frame) == 4 and "drift_report" not in frame.columns
message = d.team_message(three, d.decide_actions(three, None, now), now)
assert "requested: yes" in message.lower() and "DRIFT data drift, aqi" in message

print("All drift agent checks passed.")
