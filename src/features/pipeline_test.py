"""Quick test with fake data that has gaps."""
import numpy as np
import pandas as pd

from src.features.fuse import fuse_record
from src.features.impute import impute
from src.features.engineer import add_features

hours = pd.date_range("2026-11-27", periods=48, freq="h", tz="UTC")
rng = np.random.default_rng(0)

records = []
for i, ts in enumerate(hours):
    if i in (10, 11, 12, 30):  # pretend the API was down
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

df = add_features(impute(pd.DataFrame(records)))
print("Rows:", len(df), "(should be 48)")
print("Missing values left:", int(df.isna().sum().sum()))
print("Imputed AQI hours:", int(df["aqi_imputed"].sum()))
print(df[["temp", "aqi", "aqi_imputed", "hour_sin", "temp_roll_3h"]].head())