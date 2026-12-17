"""Day 23 offline checks for feature_store.py with a fake feature group (nothing reaches Hopsworks).
Run: python -m src.features.feature_store_test
"""
import numpy as np
import pandas as pd

from src.features import feature_store as fs
from src.features.schema import NUMERIC_RAW_COLUMNS, RAW_COLUMNS

T = pd.Timestamp("2026-12-13 08:00", tz="UTC")
idx = pd.date_range(T, periods=10, freq="h")


# 1. the raw frame always has the same columns and types (Hopsworks rejects anything else)
raw = fs.to_raw_frame(pd.DataFrame({"timestamp": ["2026-12-13T08:00:00Z"], "temp": [15], "new_field": ["x"]}))
assert list(raw.columns) == RAW_COLUMNS and len(RAW_COLUMNS) == len(set(RAW_COLUMNS)) == 36
assert (raw[NUMERIC_RAW_COLUMNS].dtypes == "float64").all() and raw["temp"].iloc[0] == 15.0
assert raw["aqi"].isna().all() and str(raw["timestamp"].dt.tz) == "UTC" and "new_field" not in raw
try:
    fs.to_raw_frame(pd.DataFrame({"timestamp": [T], "temp": ["warm"]}))
    raise AssertionError("text in a numeric column was accepted")
except ValueError:
    pass
print("[ok] raw schema")

# 2. the primary key: the same hour always gives the same key, whatever the time zone or minute
keyed = fs._add_keys(pd.DataFrame({"timestamp": [T, T + pd.Timedelta(minutes=59), T + pd.Timedelta(hours=1),
                                                 T.tz_convert("Asia/Karachi")]}))
k = int(T.timestamp() // 3600)
assert list(keyed["ts_key"]) == [k, k, k + 1, k] and set(keyed["city"]) == {"lahore"}
print("[ok] primary key")


# 3. inserts: exact frame and the wait flag reach the feature group
class FakeGroup:
    def __init__(self):
        self.inserts = []

    def insert(self, df, wait=None):
        self.inserts.append((df, wait))


group = FakeGroup()
fs.get_raw_fg = fs.get_feature_fg = lambda: group
fs.write_raw(pd.DataFrame({"timestamp": [T], "temp": [15.0]}), wait=True)
fs.write_features(pd.DataFrame({"temp": [1.0]}, index=pd.DatetimeIndex([T], name="timestamp")))
(raw_df, raw_wait), (feature_df, feature_wait) = group.inserts
assert list(raw_df.columns) == RAW_COLUMNS + ["city", "ts_key"] and raw_wait is True
assert list(feature_df.columns) == ["timestamp", "temp", "city", "ts_key"] and feature_wait is False
print("[ok] inserts")


# 4. feature groups keep their agreed definition (changing it needs a new version and approval)
class FakeStore:
    def get_or_create_feature_group(self, **kwargs):
        self.kwargs = kwargs
        return group


store = FakeStore()
fs.get_feature_store = lambda: store
for name in (fs.RAW_FG, fs.FEATURE_FG):
    fs._get_fg(name, "d")
    assert store.kwargs["name"] == name and store.kwargs["version"] == 2 and store.kwargs["online_enabled"] is False
    assert store.kwargs["primary_key"] == ["city", "ts_key"] and store.kwargs["event_time"] == "timestamp"
    assert store.kwargs["time_travel_format"] == "HUDI"
print("[ok] feature group definition")


# ---------- filtered reads ----------
class Column:
    def __ge__(self, other):
        return [("ge", other)]

    def __le__(self, other):
        return Both([("le", other)])


class Both(list):
    def __rand__(self, left):
        return left + list(self)


class FakeQuery:
    """Applies the filter like Hopsworks does; fails the first `failures` reads."""
    def __init__(self, table, failures=0):
        self.table, self.failures, self.reads, self.columns = table, failures, 0, None
        self.timestamp = Column()

    def select(self, columns):
        self.columns = columns
        return self

    def select_all(self):
        self.columns = None
        return self

    def filter(self, condition):
        self.condition = condition
        return self

    def read(self):
        self.reads += 1
        if self.reads <= self.failures:
            raise ConnectionError("Deadline Exceeded")
        out = self.table
        for op, value in self.condition:
            out = out[out["timestamp"] >= value] if op == "ge" else out[out["timestamp"] <= value]
        return (out[self.columns] if self.columns else out).copy()


table = pd.DataFrame({"timestamp": idx, "temp": np.arange(10.0)}).sample(frac=1, random_state=0)
waits = []
fs.time.sleep = waits.append


def use(query):
    fs._existing_fg = lambda name: query
    return query


# 5. only the window is read, both ends included, sorted
use(FakeQuery(table))
out = fs.read_window("x", idx[2], idx[5])
assert list(out["temp"]) == [2, 3, 4, 5] and list(out.index) == [0, 1, 2, 3]
assert len(fs.read_window("x", idx[7])) == 3
query = use(FakeQuery(table))
assert fs.existing_hours("x", idx[8]) == {idx[8], idx[9]} and query.columns == ["timestamp"]
# 6. a temporary read error is retried with a growing wait, then raised
query = use(FakeQuery(table, failures=2))
assert len(fs.read_window("x", idx[0])) == 10 and query.reads == 3 and waits == [10, 20]
use(FakeQuery(table, failures=9))
try:
    fs.read_window("x", idx[0])
    raise AssertionError("expected the read error")
except ConnectionError:
    pass
print("[ok] filtered reads and retries")

print("All feature store checks passed.")
