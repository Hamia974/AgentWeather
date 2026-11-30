"""Create time-based and derived features."""
import numpy as np


def add_features(df):
    df = df.copy()
    idx = df.index

    # Time features
    df["hour"] = idx.hour
    df["day_of_week"] = idx.dayofweek
    df["month"] = idx.month
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # Wind direction is an angle, so use sin/cos
    rad = np.deg2rad(df["wind_dir"])
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)

    # Rain flag (used later for rain probability)
    df["is_raining"] = (df["precip"] > 0.1).astype(int)

    # Rolling averages and rate of change
    for col in ["temp", "humidity", "wind_speed", "aqi", "uv_index", "precip"]:
        df[f"{col}_roll_3h"] = df[col].rolling(3, min_periods=1).mean()
        df[f"{col}_roll_24h"] = df[col].rolling(24, min_periods=1).mean()
        df[f"{col}_diff_1h"] = df[col].diff(1).fillna(0)
        df[f"{col}_diff_3h"] = df[col].diff(3).fillna(0)

    return df