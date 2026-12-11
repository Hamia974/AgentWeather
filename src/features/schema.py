"""Fixed column lists. Hopsworks needs the same columns on every insert,
even when an API was down, so we always reindex to these lists."""

CORE_COLUMNS = ["temp", "humidity", "wind_speed", "wind_dir", "precip", "uv_index", "aqi"]

OPENWEATHER_COLUMNS = [
    "ow_temp", "ow_humidity", "ow_pressure", "ow_wind_speed", "ow_wind_deg",
    "ow_precip_1h", "ow_clouds", "ow_aqi_level", "ow_co", "ow_no", "ow_no2",
    "ow_o3", "ow_so2", "ow_pm2_5", "ow_pm10", "ow_nh3",
]

AQICN_COLUMNS = [
    "aqicn_aqi", "aqicn_co", "aqicn_dew", "aqicn_h", "aqicn_no2", "aqicn_o3",
    "aqicn_p", "aqicn_pm10", "aqicn_pm25", "aqicn_so2", "aqicn_t", "aqicn_w",
]

NUMERIC_RAW_COLUMNS = CORE_COLUMNS + OPENWEATHER_COLUMNS + AQICN_COLUMNS
RAW_COLUMNS = ["timestamp"] + NUMERIC_RAW_COLUMNS