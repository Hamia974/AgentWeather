"""Load features, add lag features and targets, and split by time.

Day 20 hardening (shared by every training script, so there is no duplicate logic):
  * load_training_data drops PLACEHOLDER hours (all 7 core metrics imputed) and rows whose
    24 h target is a placeholder, then validates the frame (validate_training_frame).
  * time_split checks that no training target reaches into the validation period (check_time_split).
  * training_manifest records what a model was trained on (rows, time ranges, a data hash,
    library versions, seed), so a run can be reproduced and compared.
"""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.targets import HORIZON_HOURS, TARGET_COLUMNS, build_training_frame

CORE_METRICS = ["temp", "humidity", "wind_speed", "precip", "uv_index", "aqi"]
CACHE_PATH = Path("data/features_cache.csv")
FALLBACK_PATH = Path("data/backfill_features.csv")
IMPUTED_FLAGS = [f"{m}_imputed" for m in ["temp", "humidity", "wind_speed", "wind_dir", "precip", "uv_index", "aqi"]]
MIN_TRAIN_ROWS = 1000      # fewer usable rows than this is not a trustworthy training set
MAX_GAP_WARN_HOURS = 6     # gaps longer than this are reported (rolling features span them)
SEED = 42                  # used by Random Forest and the LSTM


class TrainingDataError(ValueError):
    """The training frame failed validation. The message lists every problem found."""


def _as_bool(series):
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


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


CACHE_OVERLAP_HOURS = 72      # an incremental read re-reads this much before the cache's newest row
CACHE_FULL_REFRESH_HOURS = 168  # after this long, read the whole table again (catches older rewrites)


def _cache_meta_path(cache_path):
    return Path(cache_path).with_suffix(".meta.json")


def read_feature_cache(cache_path=CACHE_PATH):
    df = pd.read_csv(cache_path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "timestamp"
    return df


def merge_recent(cache, recent, start):
    """Cache rows before `start` + every row read from Hopsworks from `start` on (they replace
    the cached copies, e.g. placeholders that fill_gaps has since recovered). An empty read keeps
    the cache unchanged (rows never disappear from the table, so empty means 'nothing new')."""
    if recent is None or len(recent) == 0:
        return cache
    recent = recent.copy()
    recent.index = pd.to_datetime(recent.index, utc=True)
    merged = pd.concat([cache[cache.index < pd.Timestamp(start)], recent])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    merged.index.name = "timestamp"
    return merged


def load_features_incremental(cache_path=CACHE_PATH, now=None, overlap_hours=CACHE_OVERLAP_HOURS,
                              full_refresh_hours=CACHE_FULL_REFRESH_HOURS, read_recent=None, read_all=None):
    """Day 22: features for the hourly run without downloading the whole table every hour.
    A full read happens when there is no cache, no metadata, or the last full read is older than
    full_refresh_hours. Otherwise only the rows from (newest cached hour - overlap_hours) are read,
    filtered on the Hopsworks side. Returns (frame, info) where info["mode"] is "full" or "incremental".
    read_recent(start) and read_all() default to targets.load_features (tests pass fakes)."""
    if read_recent is None or read_all is None:
        from src.features.targets import load_features

        read_recent = read_recent or (lambda start: load_features(start=start))
        read_all = read_all or load_features
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    cache_path, meta_path = Path(cache_path), _cache_meta_path(cache_path)

    meta, cache = {}, None
    if cache_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            full_at = pd.Timestamp(meta["full_read_at"])
            if now - full_at < pd.Timedelta(hours=full_refresh_hours):
                cache = read_feature_cache(cache_path)
        except (ValueError, KeyError, OSError) as error:
            print(f"[WARNING] Feature cache unusable ({error}); doing a full read.")
            cache = None

    if cache is None or len(cache) == 0:
        df, info = read_all(), {"mode": "full"}
        meta = {"full_read_at": str(now)}
    else:
        start = cache.index.max() - pd.Timedelta(hours=overlap_hours)
        recent = read_recent(start)
        df = merge_recent(cache, recent, start)
        info = {"mode": "incremental", "read_from": str(start), "rows_read": int(len(recent))}
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "timestamp"
    meta["last_read_at"] = str(now)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    info.update(rows=int(len(df)), newest=str(df.index.max()) if len(df) else None)
    print(f"[INFO] Features: {info['mode']} read, {info['rows']} rows"
          + (f" ({info['rows_read']} read from {info['read_from']})" if info["mode"] == "incremental" else ""))
    return df, info


def load_features_any(offline=False, incremental=False):
    """Hopsworks first (and cache it). Falls back to local files.
    incremental=True (Day 22, hourly workflow): only recent rows are read (load_features_incremental)."""
    if not offline and incremental:
        try:
            return load_features_incremental()[0]
        except Exception as error:
            print(f"[WARNING] Incremental Hopsworks read failed: {error}")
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


def placeholder_mask(df):
    """True for placeholder hours: all 7 core metrics imputed (no data existed for that hour)."""
    flags = [c for c in IMPUTED_FLAGS if c in df]
    if len(flags) < len(IMPUTED_FLAGS):
        return pd.Series(False, index=df.index)
    return pd.concat([_as_bool(df[c]) for c in flags], axis=1).all(axis=1)


def drop_placeholder_rows(features):
    """Drop placeholder hours AND rows whose 24 h target hour is a placeholder (that target would be
    an imputed value, not an observation). Returns (features, number of rows dropped)."""
    mask = placeholder_mask(features)
    target_is_placeholder = mask.reindex(features.index + pd.Timedelta(hours=HORIZON_HOURS), fill_value=False).to_numpy(bool)
    drop = mask.to_numpy() | target_is_placeholder
    return features[~drop], int(drop.sum())


def validate_training_frame(df, cols=None, targets=None, min_rows=MIN_TRAIN_ROWS):
    """Check a training frame before any model sees it. Returns a report dict; raises
    TrainingDataError listing EVERY problem when the frame is not usable:
    missing feature or target columns, missing or infinite values, duplicate or unsorted
    timestamps, a non-UTC index, or too few rows. Long gaps are only reported."""
    cols = feature_columns() if cols is None else list(cols)
    targets = TARGET_COLUMNS if targets is None else list(targets)
    problems = []
    missing = [c for c in cols + targets if c not in df.columns]
    if missing:
        problems.append(f"missing columns: {missing}")
    present = [c for c in cols + targets if c in df.columns]
    values = df[present].apply(pd.to_numeric, errors="coerce")
    nan_counts = {c: int(n) for c, n in values.isna().sum().items() if n}
    inf_per_column = np.isinf(values.to_numpy(float)).sum(axis=0)
    inf_counts = {c: int(n) for c, n in zip(present, inf_per_column) if n}
    if nan_counts:
        problems.append(f"missing values: {nan_counts}")
    if inf_counts:
        problems.append(f"infinite values: {inf_counts}")
    index = df.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or str(index.tz) != "UTC":
        problems.append("index is not a UTC DatetimeIndex")
    elif len(index):
        if index.has_duplicates:
            problems.append(f"{int(index.duplicated().sum())} duplicate timestamps")
        if not index.is_monotonic_increasing:
            problems.append("timestamps are not sorted")
    if len(df) < min_rows:
        problems.append(f"only {len(df)} rows (need {min_rows})")
    gaps = index.to_series().diff().dropna() / pd.Timedelta(hours=1) if isinstance(index, pd.DatetimeIndex) and len(index) > 1 else pd.Series(dtype=float)
    report = {
        "rows": len(df), "start": str(index.min()) if len(df) else None, "end": str(index.max()) if len(df) else None,
        "features": len(cols), "targets": len(targets), "missing_columns": missing,
        "nan_counts": nan_counts, "inf_counts": inf_counts,
        "max_gap_hours": float(gaps.max()) if len(gaps) else 0.0,
        "gaps_over_warn": int((gaps > MAX_GAP_WARN_HOURS).sum()) if len(gaps) else 0,
        "problems": problems,
    }
    if problems:
        raise TrainingDataError("Training data failed validation: " + "; ".join(problems))
    return report


def load_training_data(offline=False, return_report=False):
    """Rows that have all features and all 24 h targets, without placeholder hours, validated.
    return_report=True also returns the validation report (with the placeholder count)."""
    features = prepare_features(load_features_any(offline))
    features, dropped = drop_placeholder_rows(features)
    train_df, _forecast_only = build_training_frame(features)
    data = train_df.dropna(subset=feature_columns())
    report = validate_training_frame(data)
    report["placeholder_rows_dropped"] = dropped
    print(f"[INFO] Training data: {report['rows']} rows ({report['start']} -> {report['end']}), "
          f"{dropped} placeholder row(s) dropped, longest gap {report['max_gap_hours']:.0f} h.")
    return (data, report) if return_report else data


def check_time_split(train, val, gap_hours=24):
    """Raise if the split could leak: empty parts, overlapping periods, or a training row whose
    24 h target falls inside (or after the start of) the validation period."""
    problems = []
    if len(train) == 0 or len(val) == 0:
        problems.append(f"empty split (train {len(train)} rows, validation {len(val)} rows)")
    else:
        if train.index.max() >= val.index.min():
            problems.append("training and validation periods overlap")
        if train.index.max() + pd.Timedelta(hours=gap_hours) >= val.index.min():
            problems.append(f"the last training target ({train.index.max() + pd.Timedelta(hours=gap_hours)}) "
                            f"is not before validation starts ({val.index.min()})")
    if problems:
        raise TrainingDataError("Unsafe train/validation split: " + "; ".join(problems))


def time_split(df, val_fraction=0.2, gap_hours=24):
    """Train = early part, validation = last part, with a gap between them. Checked for leakage."""
    cut = df.index[int(len(df) * (1 - val_fraction))]
    train = df[df.index < cut - pd.Timedelta(hours=gap_hours)]
    val = df[df.index >= cut]
    check_time_split(train, val, gap_hours)
    return train, val


def frame_hash(df, cols):
    """SHA-256 of the given columns and the index: the same data always gives the same hash."""
    present = [c for c in cols if c in df.columns]
    hashed = pd.util.hash_pandas_object(df[present], index=True).to_numpy()
    return hashlib.sha256(hashed.tobytes() + ",".join(present).encode()).hexdigest()


def training_manifest(train, val, cols=None, targets=None, extra=None):
    """What a model was trained on, for reproducibility: rows, ranges, data hashes, versions, seed."""
    import sklearn

    cols = feature_columns() if cols is None else list(cols)
    targets = TARGET_COLUMNS if targets is None else list(targets)
    manifest = {
        "train_rows": len(train), "train_range": [str(train.index.min()), str(train.index.max())],
        "val_rows": len(val), "val_range": [str(val.index.min()), str(val.index.max())],
        "feature_columns": cols, "target_columns": targets,
        "train_sha256": frame_hash(train, cols + targets), "val_sha256": frame_hash(val, cols + targets),
        "seed": SEED, "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
    }
    manifest.update(extra or {})
    return manifest