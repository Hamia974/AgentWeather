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

print("All forecast checks passed.")