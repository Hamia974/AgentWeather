"""Offline checks for gap recovery (fill_gaps.py) and hourly persistence (run_pipeline.py).
No API or Hopsworks calls.  Run:  python -m src.features.fill_gaps_test
"""
import numpy as np
import pandas as pd

from src.features.engineer import add_features
from src.features.feature_store import to_raw_frame
from src.features.fill_gaps import (
    IMPUTED_FLAGS, check_no_overlap, default_end, hour_ranges, hourly_grid, is_live,
    missing_hours, placeholder_hours, plan_gap_fill,
)
from src.features.impute import CORE, impute
from src.features.run_pipeline import rows_to_save

H = pd.Timedelta(hours=1)
T0 = pd.Timestamp("2026-12-04 00:00", tz="UTC")
context_hours = pd.date_range(T0, periods=96, freq="h")  # 4 days of context + window
grid = context_hours[48:]                                  # the window: last 48 hours
gap = pd.date_range(T0 + 50 * H, periods=18, freq="h")   # 18 missing raw hours in the window
hole = T0 + 80 * H                                        # one more missing raw hour
live_hour = T0 + 70 * H                                   # a real AQICN observation (must not change)


def raw_frame(hours, aqi, temp, live=False):
    n = len(hours)
    df = pd.DataFrame({
        "timestamp": hours, "temp": temp, "humidity": 50.0, "wind_speed": 2.0, "wind_dir": 90.0,
        "precip": 0.0, "uv_index": 1.0, "aqi": aqi,
    })
    if live:
        df["aqicn_aqi"], df["ow_temp"] = aqi, temp
    return to_raw_frame(df)


# Existing raw data: everything except the gap and the hole. One live AQICN row with AQI 300.
existing_hours_raw = context_hours.difference(gap).difference([hole])
existing_raw = raw_frame(existing_hours_raw.difference([live_hour]), aqi=150.0, temp=15.0)
existing_raw = pd.concat([existing_raw, raw_frame([live_hour], aqi=300.0, temp=15.0, live=True)])
existing_raw = existing_raw.sort_values("timestamp").reset_index(drop=True)

# Open-Meteo covers every hour, with clearly different values (AQI 100, 20 °C)
recovered = raw_frame(context_hours, aqi=100.0, temp=20.0)


def flags_for(hours, all_imputed=False):
    df = pd.DataFrame({"timestamp": pd.DatetimeIndex(hours)})
    for f in IMPUTED_FLAGS:
        df[f] = all_imputed
    return df


# Existing feature rows in the window:
# - every hour that has raw data, EXCEPT live_hour + 2 (raw exists, feature row missing)
# - a PLACEHOLDER (all flags True) for the hole, written earlier by run_pipeline
# - a NON-placeholder feature row inside the gap (gap[3]); it must be kept, not replaced
feature_hours = grid.intersection(existing_hours_raw).difference([live_hour + 2 * H])
feature_flags = pd.concat([
    flags_for(feature_hours), flags_for([hole], all_imputed=True), flags_for([gap[3]]),
], ignore_index=True)

plan = plan_gap_fill(grid, existing_raw, feature_flags, recovered)
raw_rows, feat_rows = plan["raw_rows"], plan["feature_rows"]

# 1. Raw: exactly the missing hours (gap + hole), never an existing hour
assert set(raw_rows["timestamp"]) == set(gap) | {hole}, sorted(raw_rows["timestamp"])
assert not set(raw_rows["timestamp"]) & set(existing_raw["timestamp"])
assert live_hour not in set(raw_rows["timestamp"])
assert (raw_rows["aqi"] == 100.0).all() and raw_rows["aqicn_aqi"].isna().all()
assert list(raw_rows.columns) == list(to_raw_frame(existing_raw).columns)

# 2. Features: missing hours with raw data + the placeholder; the real row at gap[3] is kept
expected = (set(gap) - {gap[3]}) | {live_hour + 2 * H, hole}
assert set(feat_rows.index) == expected, sorted(set(feat_rows.index) ^ expected)
assert plan["replace_placeholders"] == [hole]
assert plan["kept_existing_features"] == [gap[3]]
assert plan["unrecoverable"] == []

# 3. Recovered hours carry Open-Meteo values and are NOT flagged as imputed
recovered_feats = feat_rows.loc[sorted(set(gap) - {gap[3]})]
assert (recovered_feats["aqi"] == 100.0).all() and (recovered_feats["temp"] == 20.0).all()
assert not recovered_feats[IMPUTED_FLAGS].any().any()

# 4. The live observation is not replaced: a feature row built from the existing raw keeps AQI 300
plan_live = plan_gap_fill(grid, existing_raw, flags_for(feature_hours.difference([live_hour])), recovered)
assert plan_live["feature_rows"].loc[live_hour, "aqi"] == 300.0
assert not plan_live["feature_rows"].loc[live_hour, "aqi_imputed"]

# 5. Feature rows have the same columns as the live pipeline produces (same impute + engineer code)
pipeline_cols = add_features(impute(existing_raw)).columns
assert list(feat_rows.columns) == list(pipeline_cols)
# ...and survive the exact write path (feature_store.write_features: reset_index + _add_keys)
from src.features.feature_store import _add_keys
written = _add_keys(feat_rows.reset_index())
assert {"timestamp", "city", "ts_key"} <= set(written.columns) and len(written) == len(feat_rows)
assert written["ts_key"].tolist() == [int(t.timestamp() // 3600) for t in feat_rows.index]

# 6. Rolling features use real context: 3h mean right after the gap mixes 100 (recovered) and 150
after_gap = gap[-1] + H
plan_after = plan_gap_fill(grid, existing_raw, flags_for(feature_hours.difference([after_gap])), recovered)
assert np.isclose(plan_after["feature_rows"].loc[after_gap, "aqi_roll_3h"], (100 + 100 + 150) / 3)

# 7. Hours Open-Meteo cannot supply are reported and not written
partial = recovered[~recovered["timestamp"].isin(gap[:2])]
plan_partial = plan_gap_fill(grid, existing_raw, feature_flags, partial)
assert plan_partial["unrecoverable"] == list(gap[:2])
assert not set(gap[:2]) & set(plan_partial["raw_rows"]["timestamp"])
assert not set(gap[:2]) & set(plan_partial["feature_rows"].index)

# 8. Nothing missing -> nothing to write
full_raw = pd.concat([existing_raw, raw_rows]).sort_values("timestamp")
plan_none = plan_gap_fill(grid, full_raw, flags_for(grid), recovered)
assert plan_none["raw_rows"].empty and plan_none["feature_rows"].empty

# 9. Overlap guard refuses to overwrite existing hours
try:
    check_no_overlap({live_hour}, set(existing_raw["timestamp"]), "raw")
    raise AssertionError("overlap was not detected")
except ValueError:
    pass

# 10. Helpers: current hour excluded, grid and ranges correct, live detection, placeholders
assert default_end(pd.Timestamp("2026-12-11 16:40", tz="UTC")) == pd.Timestamp("2026-12-11 15:00", tz="UTC")
assert len(hourly_grid("2026-12-04 07:00", "2026-12-06 04:00")) == 46
assert hour_ranges(list(gap) + [hole]) == [(gap[0], gap[-1], 18), (hole, hole, 1)]
assert list(missing_hours(grid, existing_raw["timestamp"])) == sorted(set(gap) | {hole})
assert is_live(existing_raw).sum() == 1
assert placeholder_hours(feature_flags) == {hole}

# 11. run_pipeline.rows_to_save: newest hour always + missing hours of the last 48 only
features = add_features(impute(existing_raw))  # hourly frame over all 96 hours
newest = features.index.max()
have = set(features.index) - {newest - 5 * H, newest - 30 * H, newest - 60 * H}
saved = rows_to_save(features, have)
assert set(saved.index) == {newest, newest - 5 * H, newest - 30 * H}  # 60h ago is outside the window
assert set(rows_to_save(features, set(features.index)).index) == {newest}  # nothing missing: newest only

# 12. A raw gap inside the pipeline window becomes a placeholder row (all core metrics imputed)
gappy = full_raw[~full_raw["timestamp"].isin([newest - 10 * H])]  # only this one hour missing
pipe = add_features(impute(gappy))
assert pipe.loc[newest - 10 * H, IMPUTED_FLAGS].all()
assert placeholder_hours(pipe.reset_index()[["timestamp"] + IMPUTED_FLAGS]) == {newest - 10 * H}

print("All gap recovery checks passed.")
