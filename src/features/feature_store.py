"""Read and write the two Hopsworks feature groups."""
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.features.schema import RAW_COLUMNS, NUMERIC_RAW_COLUMNS
from src.utils.config import CITY
from src.utils.hopsworks_client import get_feature_store

RAW_FG = "raw_observations"
FEATURE_FG = "weather_features"
VERSION = 2 # if the schema changes later, make a new version (2)
READ_ATTEMPTS = 3
READ_RETRY_WAIT_S = 10


def _add_keys(df):
    """Add the city and hour-number columns used as the primary key."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["city"] = CITY.lower()
    df["ts_key"] = df["timestamp"].apply(lambda t: int(t.timestamp() // 3600))
    return df


def to_raw_frame(df):
    """Force the exact raw columns, so inserts never fail on missing columns."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.reindex(columns=RAW_COLUMNS)
    df[NUMERIC_RAW_COLUMNS] = df[NUMERIC_RAW_COLUMNS].astype(float)
    return df


def _get_fg(name, description):
    return get_feature_store().get_or_create_feature_group(
        name=name,
        version=VERSION,
        primary_key=["city", "ts_key"],
        event_time="timestamp",
        description=description,
        online_enabled=False,
        time_travel_format="HUDI",
    )

def get_raw_fg():
    return _get_fg(RAW_FG, "Fused raw hourly observations for Lahore (gaps not filled)")


def get_feature_fg():
    return _get_fg(FEATURE_FG, "Imputed + engineered hourly features for Lahore")


def _existing_fg(name):
    """Get a feature group for READING. Unlike get_or_create, this never creates one."""
    return get_feature_store().get_feature_group(name, version=VERSION)


def read_window(name, start, end=None, columns=None):
    """Rows of a feature group with start <= timestamp <= end (UTC), filtered on the
    Hopsworks side, so only this time window is downloaded (not the whole table).
    columns=None reads every column. Returns a frame sorted by timestamp."""
    fg = _existing_fg(name)
    condition = fg.timestamp >= pd.Timestamp(start).to_pydatetime()
    if end is not None:
        condition = condition & (fg.timestamp <= pd.Timestamp(end).to_pydatetime())
    query = fg.select(["timestamp"] + [c for c in columns if c != "timestamp"]) if columns else fg.select_all()
    query = query.filter(condition)
    # The Hopsworks query service is slow on the first query of a session (cold start) and
    # can exceed its deadline ("Deadline Exceeded"); later queries take seconds. So retry.
    for attempt in range(1, READ_ATTEMPTS + 1):
        try:
            df = query.read()
            break
        except Exception as error:
            if attempt == READ_ATTEMPTS:
                raise
            print(f"[WARNING] Read of {name} failed (attempt {attempt}/{READ_ATTEMPTS}): {error}. Retrying...")
            time.sleep(READ_RETRY_WAIT_S * attempt)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def read_raw_window(start, end=None):
    """Raw rows in a time window, in the fixed raw schema."""
    return to_raw_frame(read_window(RAW_FG, start, end))


def read_raw_history(hours=48):
    """Last N hours of raw data. Returns an empty frame if there is none yet."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    try:
        return read_raw_window(cutoff)
    except Exception as error:
        print(f"[INFO] No raw history yet ({error})")
        return pd.DataFrame(columns=RAW_COLUMNS)


def existing_hours(name, start, end=None):
    """The set of hours (UTC timestamps) a feature group already has in a window.
    Reads only the timestamp column."""
    return set(read_window(name, start, end, columns=["timestamp"])["timestamp"])


def write_raw(df, wait=False):
    """Insert raw rows. NOTE: an insert UPSERTS on (city, ts_key), so an existing hour is
    overwritten. Callers that must not overwrite (fill_gaps) check the keys first."""
    get_raw_fg().insert(_add_keys(to_raw_frame(df)), wait=wait)


def write_features(df, wait=False):
    """df has the timestamp as index (output of add_features). Upserts like write_raw."""
    df = df.reset_index()
    get_feature_fg().insert(_add_keys(df), wait=wait)