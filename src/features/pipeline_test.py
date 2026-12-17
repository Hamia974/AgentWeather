"""Offline checks for fuse -> impute -> engineer with fake data that has gaps.
Run: python -m src.features.pipeline_test
(Until Day 23 this script only printed values; it now asserts them.)
"""
import numpy as np
import pandas as pd

from src.features.engineer import add_features
from src.features.fuse import fuse_record, pm25_to_aqi
from src.features.impute import CORE, MAX_INTERP_HOURS, impute

H = pd.Timedelta(hours=1)
hours = pd.date_range("2026-11-27", periods=48, freq="h", tz="UTC")
rng = np.random.default_rng(0)
DOWN = (10, 11, 12, 30)  # hours when every API was down

# ---------- 1. fusion: source priority, AQI fallback, extra columns kept ----------
T = hours[0]
r = fuse_record({"timestamp": T, "ow_temp": 15.0, "aqicn_t": 99.0, "aqicn_h": 70.0, "aqicn_aqi": 180, "ow_pm2_5": 60.0})
assert r["temp"] == 15.0                      # OpenWeather has priority over AQICN
assert r["humidity"] == 70.0                  # OpenWeather is missing, so AQICN is used
assert r["aqi"] == 180                        # the observed AQI wins over the PM2.5 estimate
assert r["wind_dir"] is None and r["aqicn_t"] == 99.0 and r["ow_pm2_5"] == 60.0
assert fuse_record({"timestamp": T, "ow_temp": 0.0, "aqicn_t": 9.0})["temp"] == 0.0   # 0 is a value, not "missing"
assert fuse_record({"timestamp": T, "ow_pm2_5": 60.0})["aqi"] == pm25_to_aqi(60.0)
assert fuse_record({"timestamp": T})["aqi"] is None
# US EPA breakpoints
assert [pm25_to_aqi(v) for v in (0.0, 9.0, 35.4, 55.4, 125.4, 225.4)] == [0, 50, 100, 150, 200, 300]
assert pm25_to_aqi(1000) == 500 and pm25_to_aqi(None) is None
curve = [pm25_to_aqi(v) for v in np.arange(0, 400, 0.05)]
assert curve == sorted(curve)                 # more PM2.5 never gives a lower AQI
print("[ok] fusion")

# ---------- 2. the whole chain on 48 hours with gaps ----------
records = []
for i, ts in enumerate(hours):
    if i in DOWN:
        continue
    records.append(fuse_record({
        "timestamp": ts,
        "ow_temp": 15 + rng.normal(),
        "ow_humidity": 80 + rng.normal(),
        "ow_wind_speed": 2.0,
        "ow_wind_deg": 350,
        "ow_precip_1h": 0.0,
        "uv_index": max(0, 5 * np.sin((ts.hour - 6) / 12 * np.pi)),
        "aqicn_aqi": None if i == 20 else 150 + rng.normal() * 5,
        "ow_pm2_5": 60.0,
    }))
raw = pd.DataFrame(records)
filled = impute(raw)
df = add_features(filled)

assert len(df) == 48 and list(df.index) == list(hours)          # strictly hourly again
assert int(df.isna().sum().sum()) == 0
assert int(df["aqi_imputed"].sum()) == len(DOWN)                # hour 20 used the PM2.5 fallback: not imputed
for col in CORE:
    assert list(df.index[df[f"{col}_imputed"]]) == [hours[i] for i in DOWN], col
observed = raw.set_index("timestamp")["temp"]
assert np.allclose(df.loc[observed.index, "temp"], observed)    # observed values are never changed
print("[ok] 48 hours with gaps")

# ---------- 3. each imputation rule ----------
n = 30
grid = pd.date_range(T, periods=n, freq="h")
base = pd.DataFrame({"timestamp": grid, "temp": np.arange(n, dtype=float), "humidity": 50.0, "wind_speed": 2.0,
                     "wind_dir": 350.0, "precip": 1.0, "uv_index": 1.0, "aqi": 100.0})
gap = base.copy()
gap.loc[5:7, ["temp", "precip", "wind_dir"]] = np.nan
gap.loc[8:, "wind_dir"] = 10.0
out = impute(gap)
assert np.allclose(out["temp"], base["temp"])                   # a short gap follows the line between its neighbours
assert (out["precip"].iloc[5:8] == 0).all()                     # no rain report = no rain, not "1 mm"
assert (out["wind_dir"].iloc[5:8] == 350).all()                 # an angle is copied (350 -> 10 must not average to 180)
assert out["temp_imputed"].sum() == 3 and not out["humidity_imputed"].any()
long_gap = base.copy()
long_gap.loc[5:24, "temp"] = np.nan                             # 20 hours: longer than both interpolation limits
out = impute(long_gap)
middle = out["temp"].iloc[5 + MAX_INTERP_HOURS:25 - MAX_INTERP_HOURS]
assert len(middle) == 8 and middle.nunique() == 1 and out["temp"].notna().all()   # the middle gets the median
# duplicates and unsorted input give one row per hour, in order
out = impute(pd.concat([base.iloc[10:], base.iloc[:12]]))
assert len(out) == n and out.index.is_monotonic_increasing and out.index.is_unique
print("[ok] imputation rules")

# ---------- 4. engineered features ----------
f = add_features(impute(base.assign(precip=[0.0, 0.1, 0.2] * 10, wind_dir=90.0)))
assert np.allclose(f["hour_sin"] ** 2 + f["hour_cos"] ** 2, 1)
assert f["hour_sin"].iloc[0] == 0 and abs(f["hour_sin"].iloc[6] - 1) < 1e-12      # 00:00 and 06:00
assert np.allclose(f["wind_dir_sin"], 1) and np.allclose(f["wind_dir_cos"], 0)
assert list(f["is_raining"].iloc[:3]) == [0, 0, 1]                                # rain means more than 0.1 mm
assert f["temp_roll_3h"].iloc[10] == 9 and f["temp_roll_24h"].iloc[29] == np.arange(6, 30).mean()
assert f["temp_diff_1h"].iloc[0] == 0 and (f["temp_diff_1h"].iloc[1:] == 1).all() and f["temp_diff_3h"].iloc[5] == 3
# no look-ahead: changing the future must not change the features of earlier hours
changed = base.copy()
changed.loc[20:, ["temp", "aqi", "humidity"]] += 100
a, b = add_features(impute(base)).iloc[:20], add_features(impute(changed)).iloc[:20]
assert a.equals(b)
print("[ok] engineered features, no look-ahead")

print("All feature pipeline checks passed.")
