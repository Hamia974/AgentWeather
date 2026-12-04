"""Load features, add lag features and targets, and split by time."""
from pathlib import Path

import pandas as pd

from src.features.targets import build_training_frame

CORE_METRICS = ["temp", "humidity", "wind_speed", "precip", "uv_index", "aqi"]
CACHE_PATH = Path("data/features_cache.csv")
FALLBACK_PATH = Path("data/backfill_features.csv")


def feature_columns():
    """Columns the models are allowed to use (no month/day, no ow_*/aqicn_*)."""
    cols = ["hour_sin", "hour_cos", "wind_dir_sin", "wind_dir_cos", "is_raining"]
    for m in CORE_METRICS:
        cols += [m, f"{m}_roll_3h", f"{m}_roll_24h", f"{m}_diff_1h", f"{m}_diff_3h", f"{m}_lag_24h"]
    return cols


def add_lag_features(df):
    """Add <metric>_lag_24h = the value 24 hours before each row (by time)."""
    df = df.copy()
    for m in CORE_METRICS:
        past = df[m].copy()
        past.index = past.index + pd.Timedelta(hours=24)  # value at t is labelled t+24
        df[f"{m}_lag_24h"] = past.reindex(df.index)
    return df


def prepare_features(df):
    """Clean the index and add lags. Used for training AND live forecasting."""
    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return add_lag_features(df)


def load_features_any(offline=False):
    """Hopsworks first (and cache it). Falls back to local files."""
    if not offline:
        try:
            from src.features.targets import load_features
            df = load_features()
            CACHE_PATH.parent.mkdir(exist_ok=True)
            df.to_csv(CACHE_PATH)
            print(f"[INFO] Loaded {len(df)} rows from Hopsworks (cached to {CACHE_PATH})")
            return df
        except Exception as error:
            print(f"[WARNING] Hopsworks read failed: {error}")
    for path in (CACHE_PATH, FALLBACK_PATH):
        if path.exists():
            print(f"[INFO] Using local file {path}")
            return pd.read_csv(path, index_col=0, parse_dates=True)
    raise RuntimeError("No data available. Run the backfill first.")


def load_training_data(offline=False):
    """Rows that have all features and all 24h targets."""
    features = prepare_features(load_features_any(offline))
    train_df, _forecast_only = build_training_frame(features)
    return train_df.dropna(subset=feature_columns())


def time_split(df, val_fraction=0.2, gap_hours=24):
    """Train = early part, validation = last part, with a gap between them."""
    cut = df.index[int(len(df) * (1 - val_fraction))]
    train = df[df.index < cut - pd.Timedelta(hours=gap_hours)]
    val = df[df.index >= cut]
    return train, val