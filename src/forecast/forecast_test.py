"""Checks: output layout, 24h target time, wind direction range, and the fallbacks."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LogisticRegression

from src.forecast.forecast import make_forecast
from src.training.champions import METRICS, make_bundle

rng = np.random.default_rng(0)
n = 100
idx = pd.date_range("2026-12-01", periods=n, freq="h", tz="UTC")
deg = rng.uniform(0, 360, n)
frame = pd.DataFrame({
    "f1": rng.normal(size=n), "temp": 15.0, "humidity": 60.0, "wind_speed": 2.0, "precip": 0.0,
    "uv_index": 1.0, "aqi": 150.0, "wind_dir": deg,
    "wind_dir_sin": np.sin(np.deg2rad(deg)), "wind_dir_cos": np.cos(np.deg2rad(deg)),
    "is_raining": rng.integers(0, 2, n),
}, index=idx)


def zero_change(metric, keys, change=0.0, beats=True):
    est = {k: DummyRegressor(strategy="constant", constant=change).fit(frame[["f1"]], np.zeros(n)) for k in keys}
    return 1, make_bundle(metric, "ridge", est, ["f1"], {"beats_naive": beats})


champions = {m: zero_change(m, [m]) for m in METRICS if m not in ("rain_prob", "wind_dir")}
champions["wind_dir"] = zero_change("wind_dir", ["wind_dir_sin", "wind_dir_cos"])
champions["rain_prob"] = (1, make_bundle("rain_prob", "ridge",
                          {"rain_prob": LogisticRegression().fit(frame[["f1"]], frame["is_raining"])}, ["f1"], {"beats_naive": True}))
champions["temp"] = zero_change("temp", ["temp"], change=3.0)  # a champion that adds +3 degrees

# 1. layout: one row per metric for one origin; target time = origin + 24h
fc = make_forecast(frame, champions, n_origins=1, run_id="t")
assert len(fc) == len(METRICS) and set(fc["metric"]) == set(METRICS)
assert (fc["target_time"] - fc["origin_time"] == pd.Timedelta(hours=24)).all()
assert (fc["origin_time"] == idx[-1]).all()

# 2. values: 'no change' models return the current value; temp adds 3
v = fc.set_index("metric")["forecast_value"]
assert v["aqi"] == 150 and v["humidity"] == 60 and abs(v["temp"] - 18.0) < 1e-9
assert abs(v["wind_dir"] - deg[-1]) < 1e-6 and 0 <= v["wind_dir"] < 360
assert 0 <= v["rain_prob"] <= 1

# 3. bootstrap: 24 origins x 8 metrics
assert len(make_forecast(frame, champions, n_origins=24)) == 24 * len(METRICS)

# 4. fallbacks
fb = make_forecast(frame, {m: None for m in METRICS}, run_id="t").set_index("metric")
assert (fb["model_type"] == "naive_fallback").all() and fb.loc["temp", "forecast_value"] == 15.0
assert fb.loc["rain_prob", "forecast_value"] == float(frame["is_raining"].iloc[-1])

not_better = dict(champions)
not_better["temp"] = zero_change("temp", ["temp"], change=3.0, beats=False)
assert make_forecast(frame, not_better).set_index("metric").loc["temp", "model_type"] == "naive_fallback"

gap = frame.copy()
gap.loc[idx[-1], "f1"] = np.nan           # a missing input in the newest row
gp = make_forecast(gap, champions).set_index("metric")
assert gp.loc["temp", "model_type"] == "naive_fallback" and gp.loc["temp", "forecast_value"] == 15.0

# ---------- Day 16: future_curve and current_conditions ----------
from src.forecast.forecast import current_conditions, future_curve

H = pd.Timedelta(hours=1)
newest = idx[-1]
now = newest + pd.Timedelta(minutes=20)  # normal case: the newest hour is the current hour

# 5. fresh, complete data: 24 future target hours, all after now, covering (now, now+24h]
curve, status = future_curve(frame, champions, now=now, run_id="t")
assert status["ok"] and status["reason"] == "ok" and status["future_hours"] == 24
assert (curve["target_time"] > now).all() and curve["target_time"].max() == newest + 24 * H
assert curve["target_time"].min() == newest + H and len(curve) == 24 * len(METRICS)

# 6. the old bug: with a gap, the last 24 ROWS reach back before the gap and give PAST targets.
#    future_curve chooses origins by TIME, so no target is ever in the past.
gappy = frame.drop(idx[-30:-10])                    # 20 missing hours, newest hour present
old_style = make_forecast(gappy, champions, n_origins=24)
assert (old_style["target_time"] <= now).any()       # the bug this fixes
curve, status = future_curve(gappy, champions, now=now)
assert (curve["target_time"] > now).all()
assert status["future_hours"] == 10 and not status["ok"] and status["reason"] == "low_coverage"
curve, status = future_curve(gappy, champions, now=now, min_future_hours=10)  # threshold is configurable
assert status["ok"] and status["future_hours"] == 10

# 7. stale data: newest row older than 3 hours -> nothing to publish
curve, status = future_curve(frame, champions, now=newest + 4 * H)
assert not status["ok"] and status["reason"] == "stale_data" and curve.empty and status["age_hours"] == 4
curve, status = future_curve(frame, champions, now=newest + 3 * H)  # exactly at the limit is still fresh
assert status["ok"] and status["future_hours"] == 21  # 3 of the 24 targets have already passed
assert (curve["target_time"] > newest + 3 * H).all()

# 8. a row 'from the future' (clock skew) is not used as an origin
ahead = pd.concat([frame, frame.iloc[[-1]].set_axis([newest + 2 * H])])
curve, status = future_curve(ahead, champions, now=now)
assert curve["origin_time"].max() == newest

# 9. current_conditions: newest non-imputed recent row, with its time
cur = current_conditions(frame, now=now)
assert cur["observed_at"] == newest and cur["temp"] == 15.0 and set(cur) >= {"temp", "humidity", "aqi", "wind_speed"}
flagged = frame.assign(temp_imputed=False, humidity_imputed=False, aqi_imputed=False,
                       wind_speed_imputed=False, uv_index_imputed=False)
flagged.loc[newest, "aqi_imputed"] = True               # newest row is an imputed placeholder
assert current_conditions(flagged, now=now)["observed_at"] == newest - H
assert current_conditions(frame, now=newest + 4 * H) is None   # too old -> no "Now" line

print("All forecast checks passed.")