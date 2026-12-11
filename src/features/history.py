"""Download past hourly data for Lahore from Open-Meteo (free, no API key).

Weather: archive API for older days, forecast API (past_days) for the most
recent days, because the archive has a delay of a few days.
Air quality: Open-Meteo air-quality API (CAMS model data).
Everything is requested in UTC, wind in m/s.
"""
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from src.utils.config import LAT, LON

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARS = [
    "temperature_2m", "relative_humidity_2m", "surface_pressure",
    "cloud_cover", "wind_speed_10m", "wind_direction_10m", "precipitation",
]
AIR_VARS = [
    "us_aqi", "pm2_5", "pm10", "carbon_monoxide",
    "nitrogen_dioxide", "sulphur_dioxide", "ozone", "uv_index",
]

ARCHIVE_DELAY_DAYS = 7   # archive data is complete up to about a week ago
CHUNK_DAYS = 60          # download long periods in pieces


def _get_json(url, params, tries=4):
    """Call an API with retries. Raises an error if all tries fail."""
    for attempt in range(1, tries + 1):
        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            return response.json()
        except Exception as error:
            print(f"[WARNING] attempt {attempt}/{tries} failed for {url}: {error}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Could not download data from {url}")


def _chunks(start, end, size=CHUNK_DAYS):
    """Split a date range into pieces of at most `size` days."""
    current = start
    while current <= end:
        stop = min(current + timedelta(days=size - 1), end)
        yield current, stop
        current = stop + timedelta(days=1)


def _hourly_frame(result):
    df = pd.DataFrame(result["hourly"])
    df["timestamp"] = pd.to_datetime(df.pop("time"), utc=True)
    return df


def fetch_weather(start, end):
    today = datetime.now(timezone.utc).date()
    archive_end = min(end, today - timedelta(days=ARCHIVE_DELAY_DAYS))
    common = {
        "latitude": LAT, "longitude": LON,
        "hourly": ",".join(WEATHER_VARS),
        "timezone": "UTC", "wind_speed_unit": "ms",
    }
    parts = []
    for s, e in _chunks(start, archive_end):
        params = dict(common, start_date=s.isoformat(), end_date=e.isoformat())
        parts.append(_hourly_frame(_get_json(ARCHIVE_URL, params)))
        print(f"[INFO] weather archive {s} to {e} downloaded")

    recent = dict(common, past_days=ARCHIVE_DELAY_DAYS + 3, forecast_days=1)
    parts.append(_hourly_frame(_get_json(FORECAST_URL, recent)))
    print("[INFO] recent weather downloaded")

    # keep="first": the archive wins where both sources overlap
    df = pd.concat(parts).drop_duplicates("timestamp", keep="first")
    return df.rename(columns={
        "temperature_2m": "temp",
        "relative_humidity_2m": "humidity",
        "surface_pressure": "pressure",
        "cloud_cover": "clouds",
        "wind_speed_10m": "wind_speed",
        "wind_direction_10m": "wind_dir",
        "precipitation": "precip",
    })


def fetch_air(start, end):
    parts = []
    for s, e in _chunks(start, end):
        params = {
            "latitude": LAT, "longitude": LON,
            "hourly": ",".join(AIR_VARS), "timezone": "UTC",
            "start_date": s.isoformat(), "end_date": e.isoformat(),
        }
        parts.append(_hourly_frame(_get_json(AIR_URL, params)))
        print(f"[INFO] air quality {s} to {e} downloaded")
    df = pd.concat(parts).drop_duplicates("timestamp", keep="last")
    return df.rename(columns={"us_aqi": "aqi"})


def to_raw_schema(df):
    """Map Open-Meteo columns to our core + raw columns.

    Pollutants go into the matching ow_* columns as stand-ins (both are
    ug/m3). Other ow_* / aqicn_* columns stay empty for history.
    """
    out = pd.DataFrame({"timestamp": df["timestamp"]})
    for col in ["temp", "humidity", "wind_speed", "wind_dir", "precip", "uv_index", "aqi"]:
        out[col] = df[col]
    out["ow_pressure"] = df["pressure"]
    out["ow_clouds"] = df["clouds"]
    out["ow_pm2_5"] = df["pm2_5"]
    out["ow_pm10"] = df["pm10"]
    out["ow_co"] = df["carbon_monoxide"]
    out["ow_no2"] = df["nitrogen_dioxide"]
    out["ow_so2"] = df["sulphur_dioxide"]
    out["ow_o3"] = df["ozone"]
    return out


def fetch_range(start, end):
    """Hourly history (raw schema) from date `start` to date `end`, inclusive (UTC dates)."""
    weather = fetch_weather(start, end)
    air = fetch_air(start, end)
    df = weather.merge(air, on="timestamp", how="outer").sort_values("timestamp")
    return to_raw_schema(df).reset_index(drop=True)


def fetch_history(days):
    """Hourly history for the last `days` days, up to the current UTC hour."""
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = (now - timedelta(days=days)).date()

    df = fetch_range(start, now.date())
    start_ts = pd.Timestamp(start, tz="UTC")
    df = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= now)]
    return df.reset_index(drop=True)