"""Small helpers to write and read Hopsworks feature groups used by the agents."""
import pandas as pd


def write_fg(name, df, primary_key, description, version=1, wait=False):
    """Insert a DataFrame into a feature group (created on first use). Needs a 'timestamp' column.
    wait=True blocks until the Hopsworks insert job has finished, so a failed job raises
    here instead of failing silently in the background (Day 17)."""
    from src.utils.hopsworks_client import get_feature_store

    fg = get_feature_store().get_or_create_feature_group(
        name=name, version=version, primary_key=primary_key, event_time="timestamp",
        description=description, online_enabled=False, time_travel_format="HUDI",
    )
    fg.insert(df, wait=wait)


def read_fg(name, version=1):
    """Read a whole feature group. Raises an error if it does not exist yet."""
    df = read_fg_if_exists(name, version)
    if df is None:
        raise LookupError(f"feature group {name} v{version} does not exist")
    return df


def read_fg_if_exists(name, version=1):
    """Read a whole feature group, or return None if it does not exist yet.
    A connection or query error still raises, so callers can tell 'no table yet'
    apart from 'could not check' (Day 17)."""
    from src.utils.hopsworks_client import get_feature_store

    fg = get_feature_store().get_feature_group(name, version=version)
    if fg is None:
        return None
    df = fg.read()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df