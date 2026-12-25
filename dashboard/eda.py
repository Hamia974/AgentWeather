"""The exploratory data analysis of Day 6, for the Data analysis page. No Streamlit here.

The figures and numbers are the saved results of src/eda/run_eda.py (docs/eda/*.png, docs/eda_summary.md). Nothing is
recomputed: the analysis covers the 4,336 hours available on 3 December 2026 (6 June to 3 December 2026) and was not
re-run after the two-year backfill. The page must say so; dataset_facts() reads the period from the summary itself.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EDA_DIR = ROOT / "docs" / "eda"
SUMMARY = ROOT / "docs" / "eda_summary.md"


@dataclass(frozen=True)
class Figure:
    file: str
    title: str
    shows: str      # what is drawn
    learn: str      # what to take away from it


OVERVIEW = "Four panels: the hourly values with a 7-day average, how often each value occurs, the average for each hour of " \
           "the day (Pakistan time; the band holds the middle half of the hours), and the spread in each month."
AUTOCORR = "Left: how similar the series is to itself 1 to 72 hours earlier (1 = identical; the red line marks 24 hours). " \
           "Right: every hour against the same hour one day earlier; the title gives the correlation."

TOPICS = {
    "Air quality": [
        Figure("eda_aqi_overview.png", "Air quality index (US AQI)", OVERVIEW,
               "AQI was high almost all the time and rose sharply from November into December. It peaks in the early evening "
               "(around 18:00) and is flat at night. The distribution has a long tail of very polluted hours."),
        Figure("eda_aqi_categories.png", "How often each AQI health category occurred",
               "The share of hours in each US EPA category, from Good to Hazardous.",
               "More than two thirds of the hours were Unhealthy or worse (AQI above 150) and almost none were Good. This is "
               "why air-quality alerts are the most common alert."),
        Figure("eda_aqi_autocorr.png", "Air quality: how much it repeats", AUTOCORR,
               "AQI is persistent (correlation 0.68 with the day before) but less regular than temperature. Repeating yesterday's value is a reasonable first guess, "
               "which is why every model is compared against that rule."),
    ],
    "Temperature and humidity": [
        Figure("eda_temp_overview.png", "Temperature", OVERVIEW,
               "A strong daily cycle (warmest around 14:00, coolest around 06:00) on top of a steady fall from summer into "
               "early winter."),
        Figure("eda_temp_autocorr.png", "Temperature: how much it repeats", AUTOCORR,
               "Temperature now is very close to temperature at the same hour yesterday (correlation 0.95). The simple rule is hard to beat, "
               "so the models' gain over it is small (about 5%)."),
        Figure("eda_humidity_overview.png", "Humidity", OVERVIEW,
               "Humidity mirrors temperature: highest around dawn, lowest in the afternoon. It was lowest in June, before "
               "the monsoon."),
        Figure("eda_humidity_autocorr.png", "Humidity: how much it repeats", AUTOCORR,
               "Humidity also follows a daily rhythm (correlation 0.88 with the day before), so the time of day and yesterday's value both help the forecast."),
    ],
    "Rain": [
        Figure("eda_precip_overview.png", "Rain",
               "Daily rain totals, the size of rainy hours (log scale), the share of hours with rain at each hour of the "
               "day, and the total for each month.",
               "Rain is rare and falls mainly in the monsoon (July and August). Only 7.4% of hours had more than 0.1 mm, "
               "so the chance-of-rain model learns from few rainy examples."),
        Figure("eda_precip_autocorr.png", "Rain: how much it repeats", AUTOCORR,
               "Rain an hour ago says something about rain now, but rain a day ago says little (correlation 0.11). Yesterday's value is a weak "
               "forecast for rain."),
    ],
    "Sun and wind": [
        Figure("eda_uv_index_overview.png", "UV index", OVERVIEW,
               "UV is zero at night and peaks at midday; the midday peak gets lower from June to December."),
        Figure("eda_uv_index_autocorr.png", "UV index: how much it repeats", AUTOCORR,
               "UV repeats almost exactly every 24 hours (correlation 0.97), so yesterday's value is already a very good forecast."),
        Figure("eda_wind_speed_overview.png", "Wind speed", OVERVIEW,
               "Winds were mostly light (around 1 to 2 m/s), with almost no daily cycle, and calmer in December."),
        Figure("eda_wind_speed_autocorr.png", "Wind speed: how much it repeats", AUTOCORR,
               "Wind speed changes quickly (correlation 0.29 with the day before), so yesterday's value is a poor guess; it is one "
               "of the outputs where the models gain most."),
        Figure("eda_wind_dir_overview.png", "Wind direction",
               "A wind rose (how often the wind came from each direction) and the typical direction at each hour of the day.",
               "Wind came most often from the east and south-east. Direction is circular (359° is next to 1°), so it is "
               "turned into two parts (sine and cosine) for the models."),
        Figure("eda_wind_dir_autocorr.png", "Wind direction (north–south part): how much it repeats", AUTOCORR,
               "Shown for the north–south part of the direction (its cosine). It is only loosely tied to the day before "
               "(correlation 0.41)."),
    ],
    "Relationships": [
        Figure("eda_correlation.png", "How the metrics move together",
               "The correlation between every pair of metrics: +1 rise together, −1 one rises as the other falls, 0 no "
               "straight-line link.",
               "Temperature and humidity move in opposite directions, and UV rises with temperature. AQI has only weak "
               "straight-line links to the weather, so its own recent values matter most for its forecast."),
    ],
}


def all_figures():
    return [f for figures in TOPICS.values() for f in figures]


def figure_path(figure, folder=None):
    return Path(folder or EDA_DIR) / figure.file


def missing_figures(folder=None):
    """Figures named on the page that are not in the repository."""
    return [f.file for f in all_figures() if not figure_path(f, folder).exists()]


def unlisted_figures(folder=None):
    """Saved EDA figures that the page does not show (so a new one is not forgotten)."""
    named = {f.file for f in all_figures()}
    return sorted(p.name for p in Path(folder or EDA_DIR).glob("*.png") if p.name not in named)


def dataset_facts(path=None):
    """{'rows': 4336, 'start': Timestamp, 'end': Timestamp} from the summary's 'Data:' line, or None."""
    path = Path(path or SUMMARY)
    if not path.exists():
        return None
    found = re.search(r"Data: (\d+) hourly rows, (\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2})", path.read_text(encoding="utf-8"))
    if not found:
        return None
    return {"rows": int(found[1]), "start": pd.Timestamp(found[2]), "end": pd.Timestamp(found[3])}


def statistics(path=None):
    """The first table of the summary (statistics and the simple-rule scores) as a DataFrame; empty when missing."""
    path = Path(path or SUMMARY)
    if not path.exists():
        return pd.DataFrame()
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    start = next((i for i, line in enumerate(lines) if line.startswith("| Metric")), None)
    if start is None:
        return pd.DataFrame()
    block = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        block.append([cell.strip() for cell in line.strip("|").split("|")])
    header, body = block[0], [row for row in block[2:] if len(row) == len(block[0])]
    return pd.DataFrame(body, columns=header)


def findings(path=None):
    """The 'Quick findings' bullets of the summary, as text."""
    path = Path(path or SUMMARY)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    part = text.split("## Quick findings", 1)
    if len(part) < 2:
        return []
    return [line[2:].strip() for line in part[1].splitlines() if line.startswith("- ")]


def disclosure(facts):
    """The limits of this analysis, in words. Always shown above the figures."""
    period = (f"the {facts['rows']:,} hourly rows available when it was made, {facts['start']:%d %B %Y} to "
              f"{facts['end']:%d %B %Y}" if facts else "the data available when it was made (the period is not recorded)")
    return (f"This analysis was made once, on Day 6 of the project, from {period}: about six months, from summer into early "
            "winter. These hours came mostly from the first backfill (Open-Meteo weather and CAMS air-quality model "
            "estimates), not from live station readings. It was not re-run after the two-year backfill, so it does not "
            "describe two full years or a whole winter, and December has only its first few days. Months and hours of "
            "the day are in Pakistan time.")
