"""Demo data for the dashboard: an invented, repeatable table. It is NOT weather data.

Used only when the demo mode is chosen, or when there is neither Hopsworks nor saved data (for
example in a fresh clone). The moment is a fixed date in the past, so a demo screen can never look
like today's weather. Nothing here is saved or uploaded.
"""
import numpy as np
import pandas as pd

from src.features.engineer import add_features

DEMO_NOW = pd.Timestamp("2025-01-15T09:30", tz="UTC")
DEMO_HOURS = 96


def demo_features(hours=DEMO_HOURS, now=DEMO_NOW):
    """Rows shaped like weather_features, made from daily cycles and a fixed random seed,
    passed through the project's own feature code."""
    rng = np.random.default_rng(7)
    index = pd.date_range(end=now.floor("h"), periods=hours, freq="h", name="timestamp")
    warm = np.cos(2 * np.pi * (index.hour - 9) / 24)      # warmest at 14:00 in Pakistan
    wet = (np.arange(hours) >= hours - 9) & (np.arange(hours) < hours - 5)
    raw = pd.DataFrame({
        "temp": 14 + 6 * warm + rng.normal(0, 0.4, hours),
        "humidity": np.clip(68 - 20 * warm + rng.normal(0, 2, hours), 0, 100),
        "wind_speed": np.clip(2 + 0.8 * warm + rng.normal(0, 0.3, hours), 0, None),
        "wind_dir": (300 + 30 * warm + rng.normal(0, 8, hours)) % 360,
        "precip": np.where(wet, 0.8, 0.0),
        "uv_index": np.clip(4 * warm, 0, None),
        "aqi": 170 - 25 * warm + rng.normal(0, 4, hours),
    }, index=index)
    for column in list(raw.columns):
        raw[f"{column}_imputed"] = False
    return add_features(raw)
