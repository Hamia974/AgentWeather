"""The Forecast Ledger: every model forecast, stored in a Hopsworks feature group.

One row per (origin hour, metric). The primary key makes a rerun of the same hour
update its rows instead of duplicating them.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src.utils.config import CITY

HORIZON_HOURS = 24
MAX_ORIGIN_AGE_HOURS = 3   # a forecast from an older origin is retro-computed, not a live forecast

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


def write_ledger(forecast, wait=False):
    """Insert ledger rows. NOTE: an insert UPSERTS on (city, origin_key, metric), so an existing
    row would be overwritten. Callers that must not overwrite use plan_ledger_write first."""
    get_ledger_fg().insert(_add_keys(forecast), wait=wait)


# ---------- Day 19: safe ledger writes (used by the LangGraph record_forecast node) ----------
def origin_key(ts):
    return int(pd.Timestamp(ts).timestamp() // 3600)


def validate_ledger_rows(rows, now, metrics=None, max_origin_age_hours=MAX_ORIGIN_AGE_HOURS):
    """Split forecast rows (output of forecast.make_forecast) into (valid, rejected).
    A row is rejected when its origin is in the future or too old (retro-computed), its target is
    not origin + 24 h, its metric is unknown, its value is missing or not finite, or it repeats an
    (origin, metric) pair of the same batch. rejected has a 'reason' column."""
    from src.training.champions import METRICS

    metrics = METRICS if metrics is None else metrics
    rows = rows.copy().reset_index(drop=True)
    for col in ("origin_time", "target_time"):
        rows[col] = pd.to_datetime(rows[col], utc=True)
    now = pd.Timestamp(now)
    age = (now - rows["origin_time"]) / pd.Timedelta(hours=1)
    value = pd.to_numeric(rows["forecast_value"], errors="coerce")
    reason = pd.Series("", index=rows.index, dtype=object)
    checks = [  # first failing check wins
        (rows["origin_time"].isna() | (age < 0), "future_origin"),
        (age > max_origin_age_hours, "stale_origin"),
        (rows["target_time"] != rows["origin_time"] + pd.Timedelta(hours=HORIZON_HOURS), "bad_horizon"),
        (~rows["metric"].isin(metrics), "unknown_metric"),
        (~np.isfinite(value.to_numpy(float, na_value=np.nan)), "invalid_value"),
    ]
    for mask, name in checks:
        reason[(reason == "").to_numpy() & np.asarray(mask, dtype=bool)] = name
    # among the rows that passed, keep the first of each (origin, metric) pair
    passed = reason == ""
    repeat = rows[passed].duplicated(["origin_time", "metric"], keep="first")
    reason[repeat[repeat].index] = "duplicate_in_batch"
    ok = reason == ""
    return rows[ok].reset_index(drop=True), rows[~ok].assign(reason=reason[~ok]).reset_index(drop=True)


def plan_ledger_write(rows, now, existing_keys, metrics=None):
    """Pure planning step: which forecast rows may be written to the ledger.
    existing_keys: set of (origin_key, metric) already in the ledger. None = could not be checked,
    in which case NOTHING is written (an insert would overwrite an existing row).
    Returns (rows_to_write, report)."""
    from src.training.champions import METRICS

    metrics = METRICS if metrics is None else metrics
    valid, rejected = validate_ledger_rows(rows, now, metrics)
    report = {"prepared": len(rows), "valid": len(valid), "rejected": rejected["reason"].value_counts().to_dict(),
              "champion": int((valid["model_type"] != "naive_fallback").sum()) if len(valid) else 0,
              "naive_fallback": int((valid["model_type"] == "naive_fallback").sum()) if len(valid) else 0,
              "missing_metrics": sorted(set(metrics) - set(valid["metric"])), "already_in_ledger": 0, "to_write": 0}
    if existing_keys is None:
        report["status"] = "not_checked"
        return valid.iloc[0:0], report
    keys = list(zip(valid["origin_time"].map(origin_key), valid["metric"]))
    new = np.array([k not in existing_keys for k in keys], dtype=bool)
    to_write = valid[new].reset_index(drop=True)
    report["already_in_ledger"] = int((~new).sum())
    report["to_write"] = len(to_write)
    report["status"] = "ok" if len(to_write) else ("duplicate" if len(valid) else "nothing_valid")
    return to_write, report


def existing_ledger_keys(origin_times):
    """{(origin_key, metric)} already in the ledger for these origin hours. Filters on the Hopsworks
    side and never creates the feature group. Raises if the ledger cannot be read."""
    from src.utils.hopsworks_client import get_feature_store

    keys = [origin_key(t) for t in origin_times]
    if not keys:
        return set()
    fg = get_feature_store().get_feature_group(LEDGER_FG, version=VERSION)
    if fg is None:
        return set()
    df = fg.select(["origin_key", "metric"]).filter((fg.origin_key >= min(keys)) & (fg.origin_key <= max(keys))).read()
    return set(zip(df["origin_key"].astype(int), df["metric"].astype(str)))


def read_ledger(hours=None):
    df = get_ledger_fg().read()
    for col in ("origin_time", "target_time", "created_at"):
        df[col] = pd.to_datetime(df[col], utc=True)
    if hours is not None:
        df = df[df["origin_time"] >= datetime.now(timezone.utc) - timedelta(hours=hours)]
    return df.sort_values(["origin_time", "metric"]).reset_index(drop=True)