"""Read and write the two Hopsworks feature groups."""
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.features.schema import RAW_COLUMNS, NUMERIC_RAW_COLUMNS
from src.utils.config import CITY
from src.utils.hopsworks_client import get_feature_store

RAW_FG = "raw_observations"
FEATURE_FG = "weather_features"
VERSION = 2 # if the schema changes later, make a new version (2)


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


def read_raw_history(hours=48):
    """Last N hours of raw data. Returns an empty frame if there is none yet."""
    try:
        df = get_raw_fg().read()
    except Exception as error:
        print(f"[INFO] No raw history yet ({error})")
        return pd.DataFrame(columns=RAW_COLUMNS)
    if df.empty:
        return pd.DataFrame(columns=RAW_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    df = df[df["timestamp"] >= cutoff].sort_values("timestamp")
    return to_raw_frame(df)


def write_raw(df):
    get_raw_fg().insert(_add_keys(to_raw_frame(df)))


def write_features(df):
    """df has the timestamp as index (output of add_features)."""
    df = df.reset_index()
    get_feature_fg().insert(_add_keys(df))