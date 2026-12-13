"""Hourly feature pipeline: fetch -> fuse -> impute -> engineer -> save.

Day 15 changes:
- Only the last HISTORY_HOURS of raw data are read (filtered in Hopsworks), not the whole table.
- Every hour in the last PERSIST_HOURS that weather_features does not have is saved too, not
  only the newest hour. Hours with no raw data at all are saved as imputed PLACEHOLDERS (all
  <core>_imputed flags True). fill_gaps.py replaces them once Open-Meteo data is recovered.
  Run fill_gaps BEFORE this pipeline so most gaps are filled with real modelled data instead.

Day 22 options for the hourly workflow (the defaults keep the old behaviour):
  --wait            block until the Hopsworks insert jobs finish, so a failed insert raises here
  --keep-existing   never overwrite an hour that raw_observations already has (a retry or a second run
                    in the same hour); if that cannot be checked, write nothing
  --require-live    save the new raw row only if a live source (AQICN AQI or OpenWeather temperature)
                    answered; otherwise raise SourceUnavailable, so fill_gaps can recover the hour later
"""
import argparse

import pandas as pd

from src.features.fetch_data import fetch_all
from src.features.fuse import fuse_record
from src.features.impute import impute
from src.features.engineer import add_features
from src.features.feature_store import (
    FEATURE_FG, RAW_FG, existing_hours, read_raw_history, to_raw_frame, write_raw, write_features,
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


LIVE_SOURCE_COLUMNS = ["aqicn_aqi", "ow_temp"]  # same definition as the Drift Agent's live hours


class SourceUnavailable(RuntimeError):
    """No live source answered this hour (a temporary API problem): nothing is saved."""


def has_live_values(raw):
    cols = [c for c in LIVE_SOURCE_COLUMNS if c in raw]
    return bool(cols) and bool(raw[cols].notna().any(axis=None))


def hour_already_saved(hour, read_hours=None):
    """True if raw_observations already has this hour. Raises if it cannot be checked."""
    read_hours = read_hours or (lambda h: existing_hours(RAW_FG, h, h))
    have = pd.DatetimeIndex(pd.to_datetime(list(read_hours(hour)), utc=True))
    return pd.Timestamp(hour) in have


def run(wait=False, keep_existing=False, require_live=False):
    # 1. New observation
    new_raw = to_raw_frame(pd.DataFrame([fuse_record(fetch_all())]))
    hour = pd.to_datetime(new_raw["timestamp"], utc=True).iloc[0]
    save_raw = True
    if keep_existing:
        try:
            exists = hour_already_saved(hour)
        except Exception as error:
            raise RuntimeError(f"could not check whether {hour} is already saved ({error}); nothing written") from error
        if exists:
            print(f"[INFO] raw_observations already has {hour}: the stored observation is kept, not overwritten.")
            save_raw = False
    if save_raw and require_live and not has_live_values(new_raw):
        raise SourceUnavailable(f"source unavailable: no live source answered for {hour}; nothing saved "
                                "(fill_gaps recovers the hour later)")

    # 2. Recent history (needed for rolling features) + new row
    history = read_raw_history(hours=HISTORY_HOURS)
    if save_raw:
        all_raw = pd.concat([history, new_raw]).drop_duplicates("timestamp", keep="last")
    else:  # use the stored row for this hour, not the new fetch
        all_raw = pd.concat([history, new_raw]).drop_duplicates("timestamp", keep="first")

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
    if save_raw:
        write_raw(new_raw, wait=wait)
    write_features(to_save, wait=wait)
    extra = len(to_save) - 1
    print(f"[OK] Saved hour {newest} | AQI={features.loc[newest, 'aqi']}"
          + (f" | plus {extra} missing hour(s)" if extra else "")
          + ("" if save_raw else " | raw row kept from the earlier run"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true", help="wait for the Hopsworks insert jobs")
    parser.add_argument("--keep-existing", action="store_true", help="never overwrite an hour already saved")
    parser.add_argument("--require-live", action="store_true", help="save only if a live source answered")
    args = parser.parse_args()
    run(args.wait, args.keep_existing, args.require_live)
