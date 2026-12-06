"""Small helpers to write and read Hopsworks feature groups used by the agents."""
import pandas as pd


def write_fg(name, df, primary_key, description, version=1):
    """Insert a DataFrame into a feature group (created on first use). Needs a 'timestamp' column."""
    from src.utils.hopsworks_client import get_feature_store

    fg = get_feature_store().get_or_create_feature_group(
        name=name, version=version, primary_key=primary_key, event_time="timestamp",
        description=description, online_enabled=False, time_travel_format="HUDI",
    )
    fg.insert(df)


def read_fg(name, version=1):
    """Read a whole feature group. Raises an error if it does not exist yet."""
    from src.utils.hopsworks_client import get_feature_store

    df = get_feature_store().get_feature_group(name, version=version).read()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df