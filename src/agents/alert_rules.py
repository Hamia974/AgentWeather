"""Fixed hazard rules and fallback message templates for the Alert Agent.

The rules decide WHETHER there is a hazard and how severe it is. The language model
never decides that; it only helps with the wording. All thresholds are in this one file.
Levels: 1 = advisory, 2 = warning, 3 = severe.
Thresholds are our own choices, guided by common categories (US EPA AQI, WHO UV index,
Beaufort wind scale, standard rain-rate classes). Adjust them here if needed.
"""
import pandas as pd

LEVEL_NAMES = {1: "advisory", 2: "warning", 3: "severe"}
LOCAL_TZ = "Asia/Karachi"

# id, metric, mode, (level1, level2, level3) thresholds (None = no such level), family, label
SINGLE_RULES = [
    {"id": "aqi", "metric": "aqi", "mode": "max", "levels": (101, 151, 201), "family": "aqi", "label": "Air quality"},
    {"id": "heat", "metric": "temp", "mode": "max", "levels": (38, 42, 46), "family": "heat", "label": "Heat"},
    {"id": "cold", "metric": "temp", "mode": "min", "levels": (5, 2, 0), "family": "cold", "label": "Cold"},
    {"id": "uv", "metric": "uv_index", "mode": "max", "levels": (6, 8, 11), "family": "uv", "label": "UV radiation"},
    {"id": "wind", "metric": "wind_speed", "mode": "max", "levels": (10, 14, 17), "family": "wind", "label": "Strong wind"},
    {"id": "heavy_rain", "metric": "precip", "mode": "max", "levels": (2.5, 7.6, 15), "family": "rain", "label": "Heavy rain"},
    {"id": "rain_likely", "metric": "rain_prob", "mode": "max", "levels": (0.5, 0.7, None), "family": "rain", "label": "Rain likely"},
]


def fog_level(temp, humidity):
    if humidity >= 95 and temp <= 10:
        return 2
    if humidity >= 90 and temp <= 15:
        return 1
    return 0


def humid_heat_level(temp, humidity):
    if temp >= 38 and humidity >= 70:
        return 2
    if temp >= 35 and humidity >= 60:
        return 1
    return 0


COMPOUND_RULES = [
    {"id": "fog", "family": "fog", "label": "Fog risk", "fn": fog_level, "levels": ("90% humidity at 15 °C or below", "95% humidity at 10 °C or below", None)},
    {"id": "humid_heat", "family": "humid_heat", "label": "Hot and humid", "fn": humid_heat_level, "levels": ("35 °C with 60% humidity", "38 °C with 70% humidity", None)},
]

AQI_CATEGORIES = [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"),
                  (200, "Unhealthy"), (300, "Very unhealthy"), (10_000, "Hazardous")]
COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]


def aqi_category(value):
    return next(name for limit, name in AQI_CATEGORIES if value <= limit)


def compass(degrees):
    return COMPASS[int(((degrees % 360) + 22.5) // 45) % 8]


def format_value(metric, value):
    """Readable text for a forecast value."""
    return {
        "aqi": lambda v: f"AQI {v:.0f}",
        "temp": lambda v: f"{v:.1f} °C",
        "uv_index": lambda v: f"UV index {v:.1f}",
        "wind_speed": lambda v: f"{v:.1f} m/s",
        "precip": lambda v: f"{v:.1f} mm/h of rain",
        "rain_prob": lambda v: f"{v * 100:.0f}% chance of rain",
    }[metric](value)


def local_time(ts):
    return pd.Timestamp(ts).tz_convert(LOCAL_TZ).strftime("%a %H:%M")


def level_of(value, levels, mode):
    """Highest level whose threshold is reached (0 = no hazard)."""
    best = 0
    for level, threshold in enumerate(levels, start=1):
        if threshold is None:
            continue
        if (mode == "max" and value >= threshold) or (mode == "min" and value <= threshold):
            best = level
    return best


def _hazard(rule, level, value_text, threshold_text, when, metric, value, context=""):
    when_text = local_time(when)
    hazard = {
        "rule_id": rule["id"], "family": rule["family"], "metric": metric, "label": rule["label"],
        "level": level, "level_name": LEVEL_NAMES[level], "value": float(value),
        "value_text": value_text, "threshold_text": threshold_text,
        "when": pd.Timestamp(when), "when_text": when_text, "direction_text": context,
    }
    hazard["fact"] = (f"{rule['label']} {LEVEL_NAMES[level]}: expected {value_text} around {when_text} "
                      f"Pakistan time (threshold: {threshold_text}).{(' ' + context) if context else ''}")
    return hazard


def evaluate_rules(curve):
    """curve: forecast rows (target_time, metric, forecast_value) for the next 24 hours.
    Returns one hazard per triggered rule, using the worst hour of the period."""
    wide = curve.pivot_table(index="target_time", columns="metric", values="forecast_value").sort_index()
    hazards = []

    for rule in SINGLE_RULES:
        if rule["metric"] not in wide:
            continue
        series = wide[rule["metric"]].dropna()
        if series.empty:
            continue
        worst_time = series.idxmax() if rule["mode"] == "max" else series.idxmin()
        worst = float(series[worst_time])
        level = level_of(worst, rule["levels"], rule["mode"])
        if level == 0:
            continue
        context = ""
        if rule["id"] == "wind" and "wind_dir" in wide and pd.notna(wide.loc[worst_time, "wind_dir"]):
            context = f"Wind from the {compass(wide.loc[worst_time, 'wind_dir'])}."
        threshold = rule["levels"][level - 1]
        threshold_text = format_value(rule["metric"], threshold)
        hazards.append(_hazard(rule, level, format_value(rule["metric"], worst), threshold_text,
                               worst_time, rule["metric"], worst, context))

    if {"temp", "humidity"} <= set(wide.columns):
        pairs = wide[["temp", "humidity"]].dropna()
        for rule in COMPOUND_RULES:
            levels = pairs.apply(lambda r: rule["fn"](r["temp"], r["humidity"]), axis=1)
            if levels.max() == 0:
                continue
            when = levels.idxmax()
            level = int(levels[when])
            t, h = pairs.loc[when, "temp"], pairs.loc[when, "humidity"]
            value_text = f"{h:.0f}% humidity at {t:.0f} °C" if rule["id"] == "fog" else f"{t:.0f} °C with {h:.0f}% humidity"
            hazards.append(_hazard(rule, level, value_text, rule["levels"][level - 1], when,
                                   "humidity" if rule["id"] == "fog" else "temp",
                                   h if rule["id"] == "fog" else t))
    return sorted(hazards, key=lambda h: (-h["level"], h["rule_id"]))


# ---------- fallback messages (used when the language model fails or is rejected) ----------
TEMPLATES = {
    "aqi": {
        "general": "Air quality is forecast to reach {value_text} around {when_text}. Reduce time outdoors, avoid exercising near traffic, and wear a well-fitted N95 mask if you must go out.",
        "sensitive": "Children, older adults, pregnant women and people with asthma or heart or lung conditions should stay indoors with windows closed, keep medication handy, and seek medical advice if symptoms worsen.",
        "workers": "Outdoor workers should shorten heavy outdoor tasks, take regular breaks in cleaner indoor air, and wear an N95 mask on site.",
    },
    "heat": {
        "general": "Hot weather is forecast, reaching {value_text} around {when_text}. Drink water often, avoid the midday sun, and never leave children or pets in parked cars.",
        "sensitive": "Older adults, infants, pregnant women and people with chronic illness should stay in cool places, drink fluids regularly, and watch for dizziness or confusion.",
        "workers": "Outdoor workers should work in the cooler hours, take frequent shaded rest breaks, drink water regularly, and stop and seek help at signs of heat illness.",
    },
    "cold": {
        "general": "Cold weather is forecast, dropping to {value_text} around {when_text}. Dress in warm layers, limit time outside at night, and never run gas or charcoal heaters in closed rooms.",
        "sensitive": "Older adults, infants and people with heart or breathing conditions should keep rooms warm and avoid cold exposure. Check on elderly neighbours.",
        "workers": "Outdoor workers should wear insulated layers, gloves and a head covering, and take warm-up breaks.",
    },
    "uv": {
        "general": "UV radiation is forecast to reach {value_text} around {when_text}. Use sunscreen, a hat and sunglasses, and seek shade near midday.",
        "sensitive": "Children and people with fair or sensitive skin should limit direct sun and cover up.",
        "workers": "Outdoor workers should wear long sleeves, a wide-brimmed hat and sunscreen on exposed skin, and rest in the shade.",
    },
    "wind": {
        "general": "Strong winds are forecast, up to {value_text} around {when_text}. {direction_text} Secure loose objects and take care when driving, especially motorbikes and high-sided vehicles.",
        "sensitive": "Wind may blow dust and debris: people with asthma or allergies should limit time outside and keep windows closed.",
        "workers": "Outdoor workers should avoid working at height or near unsecured structures, and secure tools and materials.",
    },
    "rain": {
        "general": "Rain is expected: {value_text} around {when_text}. Carry an umbrella, drive carefully and avoid flooded roads and underpasses.",
        "sensitive": "Older adults and people with limited mobility should avoid slippery surfaces and plan trips ahead.",
        "workers": "Outdoor workers should protect electrical equipment, avoid working on wet ground or roofs, and plan for delays.",
    },
    "fog": {
        "general": "Fog or low visibility is possible around {when_text} ({value_text}). Drive slowly with low-beam lights and keep a larger distance from other vehicles.",
        "sensitive": "People with asthma or other breathing conditions should limit time outdoors in cold, foggy air.",
        "workers": "Outdoor workers, especially drivers and road crews, should wear high-visibility clothing and reduce speed.",
    },
    "humid_heat": {
        "general": "Hot and humid conditions are forecast around {when_text} ({value_text}), which makes it feel hotter. Drink water, rest in the shade or in cool rooms, and avoid hard exercise outdoors.",
        "sensitive": "Older adults, infants, pregnant women and people with chronic illness should stay in cool places and drink fluids regularly.",
        "workers": "Outdoor workers should take frequent shaded breaks, drink water regularly, and stop and seek help at signs of heat illness.",
    },
}
LEVEL_PREFIX = {1: "Advisory: ", 2: "Warning: ", 3: "Severe warning: "}


def render_template(hazard):
    """Deterministic messages for the three audiences."""
    fields = {k: hazard[k] for k in ("value_text", "when_text", "direction_text")}
    texts = {audience: " ".join(text.format(**fields).split()) for audience, text in TEMPLATES[hazard["family"]].items()}
    texts["general"] = LEVEL_PREFIX[hazard["level"]] + texts["general"]
    return texts