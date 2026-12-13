"""Build 24-hour-ahead targets.

We shift by TIME (not by row count): the value at time t+24h is labelled
with time t. So if some hours are missing, targets never move to a wrong
hour. The newest 24 hours have no target; they are kept for forecasting only.
"""
import pandas as pd

HORIZON_HOURS = 24
TARGET_METRICS = ["temp", "humidity", "wind_speed", "wind_dir", "precip", "uv_index", "aqi"]
RAIN_THRESHOLD_MM = 0.1

TARGET_COLUMNS = (
    [f"target_{m}_24h" for m in TARGET_METRICS]
    + ["target_wind_dir_sin_24h", "target_wind_dir_cos_24h", "target_rain_24h"]
)


def add_targets(df):
    """df: features indexed by UTC timestamp. Returns df + target columns."""
    import numpy as np

    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()

    future = df[TARGET_METRICS].copy()
    future.index = future.index - pd.Timedelta(hours=HORIZON_HOURS)
    future = future.reindex(df.index)  # NaN where the future hour does not exist
    future.columns = [f"target_{m}_24h" for m in TARGET_METRICS]

    rad = np.deg2rad(future["target_wind_dir_24h"])
    future["target_wind_dir_sin_24h"] = np.sin(rad)
    future["target_wind_dir_cos_24h"] = np.cos(rad)

    precip = future["target_precip_24h"]
    future["target_rain_24h"] = (precip > RAIN_THRESHOLD_MM).astype(float).where(precip.notna())

    return df.join(future)


def build_training_frame(features_df):
    """Returns (train_df, forecast_only_df)."""
    df = add_targets(features_df)
    last_ts = df.index.max()
    forecast_mask = df.index > last_ts - pd.Timedelta(hours=HORIZON_HOURS)
    has_target = df[TARGET_COLUMNS].notna().all(axis=1)

    train = df[~forecast_mask & has_target]
    forecast_only = df[forecast_mask].drop(columns=TARGET_COLUMNS)
    return train, forecast_only


def load_features(hours=None, start=None):
    """Read the weather_features group from Hopsworks.
    hours=None and start=None read every row (training). hours=N reads only the last N hours and
    start=T only the rows from T on, filtered on the Hopsworks side (much faster)."""
    from src.features.feature_store import FEATURE_FG, get_feature_fg, read_window

    if start is not None:
        df = read_window(FEATURE_FG, pd.Timestamp(start))
    elif hours is None:
        df = get_feature_fg().read()
    else:
        df = read_window(FEATURE_FG, pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours))
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop(columns=["city", "ts_key"], errors="ignore")
    return df.sort_values("timestamp").set_index("timestamp")


if __name__ == "__main__":
    train, forecast_only = build_training_frame(load_features())
    print(f"Training rows: {len(train)}  ({train.index.min()} to {train.index.max()})")
    print(f"Forecast-only rows: {len(forecast_only)}")
    print("Target columns:", TARGET_COLUMNS)