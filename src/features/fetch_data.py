"""Fetch raw weather and air-quality data for Lahore from 3 sources.

Sources:
- OpenWeather: temperature, humidity, wind, rain, pollutants
- AQICN: official AQI and pollutant readings
- Open-Meteo: UV index (free, no key needed)

If a source fails, its values are None. We handle missing values later
in the imputation step.
"""
from datetime import datetime, timezone

import requests

from src.utils.config import LAT, LON, OPENWEATHER_API_KEY, AQICN_API_KEY

TIMEOUT = 15  # seconds


def _get_json(url, params=None):
    """Call an API safely. Returns JSON, or None if anything goes wrong."""
    try:
        response = requests.get(url, params=params, timeout=TIMEOUT)
        response.raise_for_status()
        return response.json()
    except Exception as error:
        print(f"[WARNING] Request failed for {url}: {error}")
        return None


def fetch_openweather():
    """Current weather + air pollution from OpenWeather."""
    weather = _get_json(
        "https://api.openweathermap.org/data/2.5/weather",
        {"lat": LAT, "lon": LON, "appid": OPENWEATHER_API_KEY, "units": "metric"},
    )
    pollution = _get_json(
        "https://api.openweathermap.org/data/2.5/air_pollution",
        {"lat": LAT, "lon": LON, "appid": OPENWEATHER_API_KEY},
    )

    data = {}
    if weather:
        data["ow_temp"] = weather["main"]["temp"]
        data["ow_humidity"] = weather["main"]["humidity"]
        data["ow_pressure"] = weather["main"]["pressure"]
        data["ow_wind_speed"] = weather["wind"].get("speed")
        data["ow_wind_deg"] = weather["wind"].get("deg")
        data["ow_precip_1h"] = weather.get("rain", {}).get("1h", 0.0)
        data["ow_clouds"] = weather["clouds"]["all"]
    if pollution:
        item = pollution["list"][0]
        data["ow_aqi_level"] = item["main"]["aqi"]  # scale 1-5
        for name, value in item["components"].items():
            data[f"ow_{name}"] = value
    return data


def _number(value):
    """A float, or None. AQICN sends "-" when a station has no reading."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fetch_aqicn():
    """Official AQI and pollutants from AQICN (nearest station)."""
    result = _get_json(
        f"https://api.waqi.info/feed/geo:{LAT};{LON}/",
        {"token": AQICN_API_KEY},
    )
    data = {}
    if result and result.get("status") == "ok":
        info = result["data"]
        data["aqicn_aqi"] = _number(info.get("aqi"))
        for key, value in info.get("iaqi", {}).items():
            data[f"aqicn_{key}"] = _number(value.get("v"))
    return data


def fetch_uv():
    """UV index from Open-Meteo (free, no API key)."""
    result = _get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": LAT,
            "longitude": LON,
            "current": "uv_index",
            "timezone": "UTC",
        },
    )
    data = {}
    if result and "current" in result:
        data["uv_index"] = result["current"].get("uv_index")
    return data


def fetch_all():
    """Fetch every source and merge into one record with a UTC timestamp."""
    record = {"timestamp": datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)}
    record.update(fetch_openweather())
    record.update(fetch_aqicn())
    record.update(fetch_uv())
    return record


if __name__ == "__main__":
    import pprint
    pprint.pprint(fetch_all())