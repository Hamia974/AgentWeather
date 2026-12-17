"""Day 23 offline checks for the data sources: fetch_data.py (live) and history.py (Open-Meteo).
Every HTTP call is faked. Run: python -m src.features.fetch_test
"""
from datetime import date

import pandas as pd
import requests

from src.features import fetch_data, history
from src.features.feature_store import to_raw_frame
from src.features.fuse import fuse_record, pm25_to_aqi
from src.features.schema import RAW_COLUMNS

WEATHER = {"main": {"temp": 14.5, "humidity": 80, "pressure": 1015}, "wind": {"speed": 1.5}, "clouds": {"all": 20}}
POLLUTION = {"list": [{"main": {"aqi": 4}, "components": {"pm2_5": 60.0, "pm10": 90.0, "co": 500.0}}]}
AQICN = {"status": "ok", "data": {"aqi": 157, "iaqi": {"pm25": {"v": 157}, "t": {"v": 15}, "h": {"v": 76}}}}
UV = {"current": {"uv_index": 3.0}}


class Reply:
    def __init__(self, payload=None, status=200):
        self.payload, self.status = payload, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"{self.status} error")

    def json(self):
        if self.payload is None:
            raise ValueError("not json")
        return self.payload


def serve(weather=WEATHER, pollution=POLLUTION, aqicn=AQICN, uv=UV):
    """Fakes requests.get. A value can be a payload, a Reply or an exception."""
    def get(url, params=None, timeout=None):
        assert timeout, "every request needs a timeout"
        item = (weather if "/weather" in url else pollution if "air_pollution" in url
                else aqicn if "waqi" in url else uv)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, Reply) else Reply(item)
    requests.get = get


def one_row(record):
    return to_raw_frame(pd.DataFrame([fuse_record(record)])).iloc[0]


# 1. all sources up: one record, hour-aligned UTC time, in the fixed schema
serve()
record = fetch_data.fetch_all()
ts = record["timestamp"]
assert ts.minute == ts.second == ts.microsecond == 0 and ts.utcoffset().total_seconds() == 0
assert record["ow_temp"] == 14.5 and record["aqicn_aqi"] == 157 and record["uv_index"] == 3.0
assert record["ow_wind_deg"] is None and record["ow_precip_1h"] == 0.0    # no "rain" block = no rain
row = one_row(record)
assert list(row.index) == RAW_COLUMNS and row["aqi"] == 157 and row["temp"] == 14.5
print("[ok] all sources answer")

# 2. a failed source leaves its columns out and never raises
for failure in (requests.Timeout("slow"), requests.ConnectionError("down"), Reply(status=401), Reply(status=503), Reply()):
    serve(weather=failure, pollution=failure)
    row = one_row(fetch_data.fetch_all())
    assert pd.isna(row["ow_temp"]) and row["temp"] == 15 and row["aqi"] == 157    # AQICN fills in
serve(aqicn={"status": "error", "data": "Invalid key"})
row = one_row(fetch_data.fetch_all())
assert pd.isna(row["aqicn_aqi"]) and row["aqi"] == pm25_to_aqi(60.0)
down = requests.ConnectionError("down")
serve(down, down, down, down)
assert set(fetch_data.fetch_all()) == {"timestamp"}
print("[ok] failed sources")

# 3. regression (Day 23): AQICN sends "-" when a station has no reading. It used to reach
#    astype(float) and crash the whole hourly step; now it is a missing value.
serve(aqicn={"status": "ok", "data": {"aqi": "-", "iaqi": {"pm25": {"v": "-"}, "t": {"v": "15.5"}}}})
record = fetch_data.fetch_all()
assert record["aqicn_aqi"] is None and record["aqicn_pm25"] is None and record["aqicn_t"] == 15.5
assert one_row(record)["aqi"] == pm25_to_aqi(60.0)                         # falls back to OpenWeather PM2.5
print("[ok] AQICN '-' is a missing value")


# ---------- history.py ----------
def hourly(url, params=None, timeout=None):
    start = params.get("start_date", "2026-12-01")
    times = pd.date_range(start, params.get("end_date", start), freq="D")
    stamps = pd.date_range(times[0], times[-1] + pd.Timedelta(hours=23), freq="h").strftime("%Y-%m-%dT%H:%M")
    names = params["hourly"].split(",")
    return Reply({"hourly": {"time": list(stamps), **{name: [float(i)] * len(stamps) for i, name in enumerate(names)}}})


# 4. long periods are cut into pieces without a gap or an overlap
pieces = list(history._chunks(date(2026, 1, 1), date(2026, 6, 30), size=60))
assert pieces[0][0] == date(2026, 1, 1) and pieces[-1][1] == date(2026, 6, 30)
assert all((b[0] - a[1]).days == 1 for a, b in zip(pieces, pieces[1:]))
assert all((e - s).days < 60 for s, e in pieces)
assert list(history._chunks(date(2026, 1, 2), date(2026, 1, 1))) == []

# 5. fetch_range: raw schema, one row per hour, and no live-source column (so it never looks live)
requests.get = hourly
df = history.fetch_range(date(2026, 12, 1), date(2026, 12, 2))
assert df["timestamp"].is_unique and str(df["timestamp"].dt.tz) == "UTC" and len(df) == 48
assert set(df.columns) <= set(RAW_COLUMNS) and not {"aqicn_aqi", "ow_temp"} & set(df.columns)
assert df["temp"].iloc[0] == history.WEATHER_VARS.index("temperature_2m")
assert df["wind_dir"].iloc[0] == history.WEATHER_VARS.index("wind_direction_10m")
assert df["aqi"].iloc[0] == history.AIR_VARS.index("us_aqi") and df["ow_o3"].iloc[0] == history.AIR_VARS.index("ozone")

# 6. downloads are retried, then raise (a silent gap in the history would be worse)
waits, calls = [], []
history.time.sleep = waits.append


def flaky(url, params=None, timeout=None):
    calls.append(url)
    return Reply(status=503) if len(calls) < 3 else Reply({"ok": True})


requests.get = flaky
assert history._get_json("u", {}) == {"ok": True} and len(calls) == 3 and waits == [2, 4]
requests.get = lambda *a, **k: Reply(status=500)
try:
    history._get_json("u", {}, tries=2)
    raise AssertionError("expected RuntimeError")
except RuntimeError as error:
    assert "Could not download" in str(error)
print("[ok] Open-Meteo history")

print("All fetch checks passed.")
