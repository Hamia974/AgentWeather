"""Fuse raw records from several APIs into one clean record per timestamp.

Strategy: source priority. For each core metric we take the first
source that has a value. All raw columns are kept as extra features.
"""

CORE_PRIORITY = {
    "temp": ["ow_temp", "aqicn_t"],
    "humidity": ["ow_humidity", "aqicn_h"],
    "wind_speed": ["ow_wind_speed", "aqicn_w"],
    "wind_dir": ["ow_wind_deg"],
    "precip": ["ow_precip_1h"],
    "uv_index": ["uv_index"],
    "aqi": ["aqicn_aqi"],
}

# US EPA PM2.5 breakpoints: (conc_low, conc_high, aqi_low, aqi_high)
_PM25_BREAKPOINTS = [
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),
]


def pm25_to_aqi(pm25):
    """Convert PM2.5 concentration (ug/m3) to a rough US AQI value."""
    if pm25 is None:
        return None
    for c_low, c_high, a_low, a_high in _PM25_BREAKPOINTS:
        if pm25 <= c_high:
            return round((a_high - a_low) / (c_high - c_low) * (pm25 - c_low) + a_low)
    return 500


def fuse_record(record):
    """Turn one raw record (dict) into one fused record (dict)."""
    fused = {"timestamp": record["timestamp"]}

    for name, sources in CORE_PRIORITY.items():
        fused[name] = next(
            (record[s] for s in sources if record.get(s) is not None), None
        )

    # Fallback for AQI if AQICN was down: estimate from OpenWeather PM2.5
    if fused["aqi"] is None:
        fused["aqi"] = pm25_to_aqi(record.get("ow_pm2_5"))

    # Keep all raw columns as extra features
    for key, value in record.items():
        if key not in fused:
            fused[key] = value
    return fused