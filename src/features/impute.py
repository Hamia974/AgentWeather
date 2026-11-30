"""Impute missing values caused by API downtime or sensor gaps.

Documented strategy:
1. Make the data strictly hourly (missing hours appear as empty rows).
2. Precipitation gaps -> 0 (no report usually means no rain).
3. Wind direction gaps -> copy nearest value (it is a circular angle).
4. Other numeric gaps -> time interpolation for up to 6 hours.
5. Anything still empty -> column median.
6. Core metrics get an <name>_imputed flag so we know what was filled.
"""
import pandas as pd

CORE = ["temp", "humidity", "wind_speed", "wind_dir", "precip", "uv_index", "aqi"]
MAX_INTERP_HOURS = 6


def impute(df):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates("timestamp").sort_values("timestamp").set_index("timestamp")
    df = df.asfreq("h")  # one row per hour

    # Flags (before filling)
    for col in CORE:
        if col in df.columns:
            df[f"{col}_imputed"] = df[col].isna()

    numeric = [c for c in df.select_dtypes("number").columns if c != "wind_dir"]

    if "precip" in df.columns:
        df["precip"] = df["precip"].fillna(0.0)
    if "wind_dir" in df.columns:
        df["wind_dir"] = df["wind_dir"].ffill(limit=MAX_INTERP_HOURS).bfill(limit=MAX_INTERP_HOURS)

    df[numeric] = df[numeric].interpolate(
        method="time", limit=MAX_INTERP_HOURS, limit_direction="both"
    )
    df[numeric + ["wind_dir"]] = df[numeric + ["wind_dir"]].fillna(
        df[numeric + ["wind_dir"]].median()
    )
    return df