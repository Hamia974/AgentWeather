"""The Forecast Ledger: every model forecast, stored in a Hopsworks feature group.

One row per (origin hour, metric). The primary key makes a rerun of the same hour
update its rows instead of duplicating them.
"""
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.utils.config import CITY

LEDGER_FG = "forecast_ledger"
VERSION = 1


def _add_keys(df):
    df = df.copy()
    df["city"] = CITY.lower()
    df["origin_key"] = df["origin_time"].apply(lambda t: int(t.timestamp() // 3600))
    return df


def get_ledger_fg():
    from src.utils.hopsworks_client import get_feature_store

    return get_feature_store().get_or_create_feature_group(
        name=LEDGER_FG,
        version=VERSION,
        primary_key=["city", "origin_key", "metric"],
        event_time="origin_time",
        description="Every model forecast: origin time, target time, metric, forecast value, model used",
        online_enabled=False,
        time_travel_format="HUDI",
    )


def write_ledger(forecast):
    get_ledger_fg().insert(_add_keys(forecast))


def read_ledger(hours=None):
    df = get_ledger_fg().read()
    for col in ("origin_time", "target_time", "created_at"):
        df[col] = pd.to_datetime(df[col], utc=True)
    if hours is not None:
        df = df[df["origin_time"] >= datetime.now(timezone.utc) - timedelta(hours=hours)]
    return df.sort_values(["origin_time", "metric"]).reset_index(drop=True)