"""Turns values into text a visitor understands. Pure functions: no Streamlit, no data loading.

Every function accepts a missing value (None, NaN, infinity) and returns NO_VALUE for it, so a gap in
the data is shown as a gap and never as 0.
"""
import math

import pandas as pd

from src.agents.alert_rules import AQI_CATEGORIES, LOCAL_TZ, aqi_category, compass
from src.features.targets import RAIN_THRESHOLD_MM

NO_VALUE = "–"
# metric -> (title, unit shown after the number, decimals). rain_prob is stored as 0-1, shown as %.
METRICS = {
    "aqi": ("Air quality index", "US AQI", 0),
    "temp": ("Temperature", "°C", 1),
    "humidity": ("Humidity", "%", 0),
    "precip": ("Precipitation", "mm/h", 1),
    "rain_prob": ("Chance of rain", "%", 0),
    "uv_index": ("UV index", "", 1),
    "wind_speed": ("Wind speed", "m/s", 1),
    "wind_dir": ("Wind direction", "°", 0),
}
DESCRIPTIONS = {
    "aqi": "How polluted the air is, on the US scale from 0 (clean) to 500 (hazardous).",
    "temp": "Air temperature near the ground.",
    "humidity": "How much water vapour the air holds, compared with the most it can hold at that temperature.",
    "precip": "The amount of rain in one hour. 1 mm is one litre of water on every square metre.",
    "rain_prob": f"How likely it is that more than {RAIN_THRESHOLD_MM} mm of rain falls in that hour. "
                 "It says nothing about how much.",
    "uv_index": "The strength of the sun's ultraviolet radiation. It is 0 at night and highest around midday.",
    "wind_speed": "Average wind speed. 1 m/s is 3.6 km/h.",
    "wind_dir": "Where the wind comes from: a west wind blows from west to east.",
}
AQI_ADVICE = {
    "Good": "Air pollution poses little or no risk.",
    "Moderate": "Fine for most people. Unusually sensitive people may notice effects.",
    "Unhealthy for sensitive groups": "Children, older adults and people with heart or lung disease "
                                      "should limit long outdoor effort.",
    "Unhealthy": "Everyone may feel effects. Limit long or heavy outdoor effort.",
    "Very unhealthy": "Health warning: everyone should avoid long outdoor effort.",
    "Hazardous": "Emergency conditions: everyone should stay indoors if possible.",
}
UV_LEVELS = [(3, "Low"), (6, "Moderate"), (8, "High"), (11, "Very high"), (math.inf, "Extreme")]
UV_ADVICE = {
    "Low": "No sun protection needed.",
    "Moderate": "Seek shade around midday; use sunscreen and a hat.",
    "High": "Protection needed: shade around midday, long sleeves, sunscreen and a hat.",
    "Very high": "Extra protection needed: avoid the sun around midday.",
    "Extreme": "Extra protection needed: stay out of the sun around midday.",
}
FALLBACK_HELP = ("A fallback is used when a model cannot make a forecast. It assumes that each hour will be the same as "
                 "that hour the day before. It does not know about a change in the weather.")
RAIN_WORDS = [(0.2, "unlikely"), (0.5, "possible"), (0.7, "likely"), (math.inf, "very likely")]
REASONS = {  # src/forecast/inference.py reason codes, in plain words
    "model_missing": "no model is installed",
    "model_load_error": "the model could not be loaded",
    "model_invalid": "the model failed its checks",
    "not_better_than_naive": "the model is not better than the simple rule",
    "missing_columns": "a model input is missing",
    "invalid_inputs": "a model input is missing or not a number",
    "prediction_failed": "the model raised an error",
    "non_finite_prediction": "the model gave no valid number",
    "no_data": "there is no data",
}
ISSUES = {  # src/forecast/inference.py issue codes, in plain words
    "missing_values": "Some hours have missing values",
    "missing_columns": "Some measurements are missing completely",
    "not_numeric": "Text was found where a number belongs, and was ignored",
    "not_finite": "Infinite values were found, and were ignored",
    "out_of_range": "Some values are outside the normal range",
    "duplicate_hours": "Some hours appear twice; the last copy is used",
    "duplicate_columns": "Some columns appear twice; the first copy is used",
    "future_rows": "Rows dated after the current time were ignored",
    "bad_timestamps": "Rows with unreadable times were ignored",
}


def is_number(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def display_value(metric, value):
    """The number as it is displayed and plotted (rain probability in %), or None."""
    if not is_number(value):
        return None
    return float(value) * 100 if metric == "rain_prob" else float(value)


def number(metric, value):
    """'15.0', without the unit."""
    shown = display_value(metric, value)
    if shown is None:
        return NO_VALUE
    text = f"{shown:.{METRICS[metric][2]}f}"
    if metric == "wind_dir" and text == "360":
        return "0"
    return text[1:] if float(text) == 0 and text.startswith("-") else text      # never "-0.0"


def with_unit(metric, value):
    """'15.0 °C', '76%', '277° (west)'."""
    text = number(metric, value)
    if text == NO_VALUE:
        return text
    if metric == "wind_dir":
        return f"{text}° ({compass(float(value))})"
    unit = METRICS[metric][1]
    return f"{text}{unit}" if unit == "%" else f"{text} {unit}".strip()


def aqi_level(value):
    """'Unhealthy', or None without a value."""
    return aqi_category(float(value)) if is_number(value) else None


def uv_level(value):
    return next(name for limit, name in UV_LEVELS if float(value) < limit) if is_number(value) else None


def rain_word(chance):
    """'unlikely' ... 'very likely' for one hour. 50% and 70% are the Alert Agent's rain thresholds."""
    return next(word for limit, word in RAIN_WORDS if float(chance) < limit) if is_number(chance) else None


def levels(metric):
    """[(first value, category name, advice)] for the metrics that have official categories, else []."""
    if metric == "aqi":
        starts = [0] + [limit + 1 for limit, _ in AQI_CATEGORIES[:-1]]
        return [(start, name, AQI_ADVICE[name]) for start, (_, name) in zip(starts, AQI_CATEGORIES)]
    if metric == "uv_index":
        starts = [0] + [limit for limit, _ in UV_LEVELS[:-1]]
        return [(start, name, UV_ADVICE[name]) for start, (_, name) in zip(starts, UV_LEVELS)]
    return []


def level_name(metric, value):
    return {"aqi": aqi_level, "uv_index": uv_level}[metric](value)


def local(ts):
    return pd.Timestamp(ts).tz_convert(LOCAL_TZ)


def clock(ts):
    """'Sat 13 Dec 2026, 13:00' in Pakistan time."""
    if ts is None or pd.isna(ts):
        return NO_VALUE
    t = local(ts)
    return f"{t:%a} {t.day} {t:%b %Y, %H:%M}"


def hour(ts):
    """'Mon 14:00' in Pakistan time."""
    return f"{local(ts):%a %H:%M}"


def day(text):
    """'9 Jul 2026' from a stored date or time, or NO_VALUE."""
    t = pd.to_datetime(str(text).replace(" UTC", ""), errors="coerce")
    return NO_VALUE if pd.isna(t) else f"{t.day} {t:%b %Y}"


def amount(metric, value):
    """A difference or an error in the metric's unit: '1.1 °C', '12.6 percentage points', '54°'."""
    if not is_number(value):
        return NO_VALUE
    text = number(metric, abs(float(value))) if metric != "wind_dir" else f"{abs(float(value)):.0f}"
    unit = {"rain_prob": " percentage points", "humidity": " percentage points", "aqi": " points", "uv_index": " points",
            "wind_dir": "°"}.get(metric, f" {METRICS[metric][1]}")
    return text + unit


def duration(hours):
    """'30 minutes', '6 hours', '4 days'."""
    if not is_number(hours):
        return NO_VALUE
    hours = max(float(hours), 0.0)
    if hours < 1:
        count, word = round(hours * 60), "minute"
    elif hours < 48:
        count, word = round(hours), "hour"
    else:
        count, word = round(hours / 24), "day"
    return f"{count} {word}{'' if count == 1 else 's'}"


def join_words(words):
    words = list(words)
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}" if words else ""


def titles(metrics):
    """Metric names inside a sentence: 'temperature and UV index'."""
    names = [METRICS[m][0] if m in METRICS else m for m in metrics]
    return join_words(n if n.startswith("UV") else n[0].lower() + n[1:] for n in names)


def heading(metric):
    """'Temperature (°C)'"""
    title, unit, _ = METRICS[metric]
    return f"{title} ({unit})" if unit and unit not in title else title


def model_name(forecast):
    """Who made this forecast: 'Ridge v1', 'Random forest', 'Fallback: same as the day before'."""
    if forecast.status == "unavailable":
        return "No forecast"
    if forecast.status == "fallback":
        return "Fallback: same as the day before"
    name = str(forecast.model_type).replace("_", " ").capitalize()
    return f"{name} v{forecast.model_version}" if forecast.model_version is not None else name
