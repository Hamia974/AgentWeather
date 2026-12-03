"""Test that targets are aligned, the newest 24h are forecast-only,
and missing hours do not shift targets."""
import numpy as np
import pandas as pd

from src.features.targets import build_training_frame, TARGET_COLUMNS

hours = pd.date_range("2026-11-01", periods=240, freq="h", tz="UTC")
df = pd.DataFrame(index=hours)
i = np.arange(len(hours), dtype=float)       # i = hour number
for col in ["temp", "humidity", "wind_speed", "uv_index", "aqi"]:
    df[col] = i
df["wind_dir"] = (i * 10) % 360
df["precip"] = np.where(i % 2 == 0, 0.5, 0.0)

# Remove hours 100-105 to simulate an API outage
df = df.drop(hours[100:106])

train, forecast_only = build_training_frame(df)
start = hours[0]


def hour_number(ts):
    return int((ts - start) / pd.Timedelta(hours=1))


# 1. Every training target is exactly the value 24 hours later
for ts, row in train.iterrows():
    assert row["target_temp_24h"] == hour_number(ts) + 24, f"misaligned at {ts}"

# 2. A gap does not shift targets: hour 110 -> 134
assert train.loc[hours[110], "target_temp_24h"] == 134

# 3. Rows whose future hour is missing (76..81) are not in training
for h in range(76, 82):
    assert hours[h] not in train.index

# 4. Newest 24 hours are forecast-only and have no targets
assert len(forecast_only) == 24
assert forecast_only.index.max() == hours[-1]
assert not any(c in forecast_only.columns for c in TARGET_COLUMNS)
assert train.index.max() < forecast_only.index.min()

# 5. Rain target: precip is 0.5 at even hours, so target_rain = 1 when (i+24) is even
for ts, row in train.iterrows():
    assert row["target_rain_24h"] == (1.0 if hour_number(ts) % 2 == 0 else 0.0)

print(f"All target tests passed. Training rows: {len(train)}, forecast-only: {len(forecast_only)}")