"""Checks: the time split has no leakage, and wind-direction maths is right."""
import pandas as pd

from src.training.data import time_split
from src.training.metrics import circular_error, to_degrees, wind_dir_scores

hours = pd.date_range("2026-06-01", periods=500, freq="h", tz="UTC")
df = pd.DataFrame({"x": range(500)}, index=hours)
train, val = time_split(df, val_fraction=0.2, gap_hours=24)

assert len(val) == 100 and val.index.max() == hours[-1]
# the 24h-ahead target of the last training row must fall BEFORE validation starts
assert train.index.max() + pd.Timedelta(hours=24) < val.index.min()

assert circular_error(10, 350) == 20
assert circular_error(350, 10) == -20
assert round(float(to_degrees(1, 0))) == 90
assert round(float(to_degrees(0, 1))) == 0
assert round(float(to_degrees(-1, 0))) == 270

perfect = wind_dir_scores(pd.Series([90.0]), pd.Series([1.0]), pd.Series([0.0]),
                          pd.Series([1.0]), pd.Series([0.0]))
assert perfect["rmse"] < 1e-9
from src.training.scoring import score_all

fake_val = pd.DataFrame({"target_temp_24h": [10.0, 20.0, 30.0]},
                        index=pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC"))
perfect = pd.DataFrame({"temp": [10.0, 20.0, 30.0]}, index=fake_val.index)
assert score_all(fake_val, perfect)["temp"]["rmse"] == 0
assert "temp" in score_all(fake_val, perfect.iloc[:2])  # fewer origins is allowed
print("All Day 7 checks passed.")