"""Hourly feature pipeline: fetch -> fuse -> impute -> engineer -> save.

Day 15 changes:
- Only the last HISTORY_HOURS of raw data are read (filtered in Hopsworks), not the whole table.
- Every hour in the last PERSIST_HOURS that weather_features does not have is saved too, not
  only the newest hour. Hours with no raw data at all are saved as imputed PLACEHOLDERS (all
  <core>_imputed flags True). fill_gaps.py replaces them once Open-Meteo data is recovered.
  Run fill_gaps BEFORE this pipeline so most gaps are filled with real modelled data instead.
"""
import pandas as pd

from src.features.fetch_data import fetch_all
from src.features.fuse import fuse_record
from src.features.impute import impute
from src.features.engineer import add_features
from src.features.feature_store import (
    FEATURE_FG, existing_hours, read_raw_history, to_raw_frame, write_raw, write_features,
)

HISTORY_HOURS = 72  # raw hours read back: rolling 24h features need context before PERSIST_HOURS
PERSIST_HOURS = 48  # missing feature hours inside this window are saved


def rows_to_save(features, existing, persist_hours=PERSIST_HOURS):
    """The newest hour (always, so a rerun in the same hour refreshes it) plus every hour
    of the last `persist_hours` that weather_features does not have yet."""
    newest = features.index.max()
    recent = features[features.index > newest - pd.Timedelta(hours=persist_hours)]
    have = pd.DatetimeIndex(pd.to_datetime(list(existing), utc=True))
    return recent[~recent.index.isin(have) | (recent.index == newest)]


def run():
    # 1. New observation
    new_raw = to_raw_frame(pd.DataFrame([fuse_record(fetch_all())]))

    # 2. Recent history (needed for rolling features) + new row
    history = read_raw_history(hours=HISTORY_HOURS)
    all_raw = pd.concat([history, new_raw]).drop_duplicates("timestamp", keep="last")

    # 3. Impute + engineer
    features = add_features(impute(all_raw))
    newest = features.index.max()

    # 4. Which hours does weather_features still need?
    try:
        existing = existing_hours(FEATURE_FG, newest - pd.Timedelta(hours=PERSIST_HOURS))
    except Exception as error:  # unknown: fall back to saving only the newest hour
        print(f"[WARNING] Could not read existing feature hours ({error}). Saving the newest hour only.")
        existing = set(features.index)
    to_save = rows_to_save(features, existing)

    # 5. Save to Hopsworks
    write_raw(new_raw)
    write_features(to_save)
    extra = len(to_save) - 1
    print(f"[OK] Saved hour {newest} | AQI={features.loc[newest, 'aqi']}"
          + (f" | plus {extra} missing hour(s)" if extra else ""))


if __name__ == "__main__":
    run()
