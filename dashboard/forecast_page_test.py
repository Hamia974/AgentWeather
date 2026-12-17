"""Day 26 offline checks for the Forecast page: the calculations in explore.py, the comparison chart, the text,
and the real page run by Streamlit's test tool. No Hopsworks, no browser; works without data/ and models/.
Run: python -m dashboard.forecast_page_test
"""
import html as markup
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from dashboard import charts, data, explore, theme
from dashboard import components as ui
from dashboard import formatting as fmt
from dashboard.test_doubles import MODELS, NEWEST, TABLE, Registry, quiet, view_of
from src.forecast.inference import InferenceEngine, stored_evaluation
from src.training.champions import METRICS
from src.utils import config

config.HOPSWORKS_API_KEY = ""              # the page is also run in live mode: it must never log in from a test
HOUR, DAY = pd.Timedelta(hours=1), pd.Timedelta(hours=24)
PAST = TABLE.index[-30]                       # a moment with 29 real hours after it
COLORS = theme.palette("light")


def close(a, b):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=1e-9, equal_nan=True)


# 1. one metric by hour: the forecast, the day before, and what came afterwards, each at the right hour
v = view_of(as_of=PAST)
for metric in METRICS:
    t = explore.hours(v, metric)
    assert len(t) == 24 and t.index[0] == PAST + HOUR and t.index[-1] == PAST + DAY, metric
    assert close(t["forecast"], data.forecast_table(v.result)[metric])
    if metric != "rain_prob":
        assert close(t["day_before"], TABLE[metric].reindex(t.index - DAY)) and close(t["afterwards"], TABLE[metric].reindex(t.index))
assert explore.hours(v, "rain_prob")[["day_before", "afterwards"]].isna().all().all()       # it cannot be observed
assert close(explore.hours(v, "temp")["change"], 0.1)                                       # the test model adds 0.1
assert [len(explore.hours(v, "temp", h)) for h in (6, 12, 24)] == [6, 12, 24]
assert explore.difference("wind_dir", 10, 350) == 20 and explore.difference("wind_dir", 350, 10) == -20
assert explore.difference("temp", 10, 12) == -2
assert round(explore.prevailing([350, 10])) % 360 == 0 and explore.prevailing([0, 180]) is None and explore.prevailing([]) is None
print("[ok] hourly table")

# 2. what happened afterwards is kept apart from what was known at the time
assert v.observed.index.max() == PAST and v.outcome.index.min() == PAST + HOUR and v.outcome.index.max() == PAST + DAY
assert set(data.chart_rows(v, "temp")["kind"]) == {"Observed", "Forecast"}
assert (data.chart_rows(v, "temp").query("kind == 'Observed'")["time"] <= PAST).all()
assert view_of().outcome.empty and "Nothing was observed afterwards yet" in explore.outcome_sentence(view_of(), "temp")
for other in (view_of(mode="demo"), view_of(mode="live", now=NEWEST)):                        # only a replay has an outcome
    assert other.outcome.empty and explore.outcome_sentence(other, "temp") is None
error = (TABLE["temp"].reindex(v.outcome.index).to_numpy() - explore.hours(v, "temp")["forecast"].to_numpy())
assert f"on average {abs(error).mean():.1f} °C off" in explore.outcome_sentence(v, "temp")
assert "24 hours compared" in explore.outcome_sentence(v, "temp")
wet = int((TABLE["precip"].reindex(v.outcome.index) > 0.1).sum())
assert explore.outcome_sentence(v, "rain_prob") == f"Afterwards, it rained in {wet} of 24 observed hours."
hidden = TABLE.copy()
hidden.loc[hidden.index > PAST, "temp_imputed"] = True                                       # filled in, so not observed
assert "Nothing was observed afterwards yet" in explore.outcome_sentence(view_of(hidden, as_of=PAST), "temp")
print("[ok] replay outcome")

# 3. AQI sources: a station reading is never compared with a CAMS estimate
s = TABLE.copy()
s["aqicn_aqi"] = 319.0                                                                       # an old reading, filled in
s.loc[s.index > PAST + 12 * HOUR, "aqicn_aqi"] = s["aqi"]                                    # the station works again
v = view_of(s, as_of=PAST)
assert explore.aqi_sources(v, 24) == {"station": 0, "model": 24} and explore.aqi_sources(view_of(), 24) == {}
assert explore.hours(v, "aqi")["comparable"].tolist() == [True] * 12 + [False] * 12
text = explore.outcome_sentence(v, "aqi")
assert "12 hours compared" in text and "12 hours are left out because the air-quality source changed" in text
assert "24 hours compared" in explore.outcome_sentence(v, "temp")                             # other metrics are not affected
assert "24 hours compared" in explore.change_sentence(v, "aqi")                               # forecast and day before: same source
s["aqicn_aqi"] = np.where(s.index > PAST, s["aqi"], 319.0)
assert "cannot be checked fairly" in explore.outcome_sentence(view_of(s, as_of=PAST), "aqi")
mixed = view_of(s, as_of=PAST + 3 * HOUR)
assert explore.aqi_sources(mixed, 24) == {"station": 3, "model": 21}
print("[ok] air-quality sources")

# 4. key figures and sentences follow the chosen period
v = view_of()
table = data.forecast_table(v.result)
first, high, low = explore.figures(v, "temp", 6)
assert first[0] == "Next hour" and first[1] == fmt.with_unit("temp", table["temp"].iloc[0])
assert high[1] == fmt.with_unit("temp", table["temp"].iloc[:6].max()) and high[2] == fmt.hour(table["temp"].iloc[:6].idxmax())
assert low[1] == fmt.with_unit("temp", table["temp"].iloc[:6].min())
assert explore.figures(v, "precip")[2][1] == f"{table['precip'].sum():.1f} mm" and "24 hours" in explore.figures(v, "precip")[2][2]
assert explore.figures(v, "rain_prob")[2][1].endswith("of 24") and explore.figures(v, "wind_dir")[1][0] == "Mostly from"
assert "0.1 °C warmer" in explore.change_sentence(v, "temp") and "6 hours compared" in explore.change_sentence(v, "temp", 6)
assert "cannot be observed" in explore.change_sentence(v, "rain_prob") and "about the same" in explore.change_sentence(v, "humidity")
assert [fmt.rain_word(c) for c in (0, 0.19, 0.2, 0.5, 0.7, 1, np.nan)] == [
    "unlikely", "unlikely", "possible", "likely", "very likely", "very likely", None]
assert fmt.rain_word(table["rain_prob"].max()) in explore.rain_summary(v) and "mm over 24 hours" in explore.rain_summary(v)
found = explore.level_hours(v, "aqi", 12)
assert sum(count for _, count, _ in found) == 12 and all(advice == fmt.AQI_ADVICE[name] for name, _, advice in found)
assert explore.level_hours(v, "temp") == [] and {n for n, _, _ in explore.level_hours(v, "uv_index")} <= set(fmt.UV_ADVICE)
for metric, name in (("aqi", fmt.aqi_level), ("uv_index", fmt.uv_level)):                     # the scale and the names agree
    assert all(name(start) == level and (start == 0 or name(start - 1) != level) for start, level, _ in fmt.levels(metric))
rows = explore.one_hour(v, table.index[5])
assert [r[0] for r in rows] == list(fmt.METRICS) and rows[1][1] == table["temp"].iloc[5] and not any(r[3] for r in rows)
assert explore.hour_options(v) == list(table.index) and explore.one_hour(v, NEWEST) == []
assert set(fmt.DESCRIPTIONS) == set(METRICS) and "0.1 mm" in fmt.DESCRIPTIONS["rain_prob"]
assert fmt.amount("rain_prob", 0.126) == "13 percentage points" and fmt.amount("wind_dir", -53.8) == "54°"
assert fmt.amount("temp", -1.05) in ("1.1 °C", "1.0 °C") and fmt.amount("aqi", None) == fmt.NO_VALUE
assert fmt.day("2026-07-09") == "9 Jul 2026" and fmt.day("2026-12-04 12:59 UTC") == "4 Dec 2026" and fmt.day(None) == fmt.NO_VALUE
print("[ok] figures, sentences and categories")

# 5. missing values, fallbacks and old data
gap = TABLE.copy()
gap.loc[gap.index[-5], ["temp", "temp_roll_3h"]] = np.nan                                     # no model, no 'same as the day before'
v = view_of(gap)
t = explore.hours(v, "temp")
assert t["forecast"].isna().sum() == 1 and "Highest" in [f[0] for f in explore.figures(v, "temp")]
assert fmt.NO_VALUE in explore.values_table(v, "temp")["Forecast"].tolist()
assert explore.model_facts(v, "temp")["hours"] == 23 and "23 hours compared" in explore.change_sentence(v, "temp")
v = view_of(engine=quiet(InferenceEngine, Registry(temp=None)))
facts = explore.model_facts(v, "temp")
assert facts["from_model"] == 0 and facts["hours"] == 24 and facts["mae"] is None and facts["model_type"] is None
assert "repeats the day before" in explore.change_sentence(v, "temp") and set(explore.values_table(v, "temp")["Made by"]) == {"Fallback"}
intro, panel = ui.metric_intro(v, "temp", facts), ui.model_panel("temp", v.result.metrics["temp"], facts)
assert "Fallback, not a model forecast" in intro and "Model forecast" not in intro
assert "no model is installed" in panel and "Not recorded" in panel and "%" not in panel       # no invented numbers
assert ">Fallback</span>" in ui.hour_cards(explore.one_hour(v, explore.hour_options(v)[0]))
some = TABLE.copy()
some.loc[some.index[-5], "temp_roll_3h"] = np.inf
v = view_of(some)
facts = explore.model_facts(v, "aqi")
assert facts["from_model"] == 23 and "Model for 23 of 24 hours, fallback for the rest" in ui.metric_intro(v, "aqi", facts)
v = view_of(mode="live", now=NEWEST + 4 * DAY)
for metric in METRICS:
    facts = explore.model_facts(v, metric)
    assert explore.figures(v, metric) == [] and explore.hours(v, metric).empty and facts["hours"] == 0
    assert explore.comparison_rows(v, metric).empty and explore.values_table(v, metric).empty and explore.level_hours(v, metric) == []
    assert "No forecast shown" in ui.metric_intro(v, metric, facts)
assert "Data is old" in ui.status_line(v) and "No forecast is shown" in ui.status_line(v) and explore.hour_options(v) == []
assert explore.outcome_sentence(v, "temp") is None and v.period(72)[0] == NEWEST - 3 * DAY
assert len(data.chart_rows(v, "temp", past=72)) == 72
empty = view_of(TABLE.iloc[:0], mode="live", now=NEWEST)
assert "No observation" in ui.status_line(empty) and explore.aqi_sources(empty, 24) == {}
print("[ok] missing values, fallbacks, old data")

# 6. model facts come from the model file and nowhere else
info = {"trained_at": "2026-12-04 12:59 UTC", "train_range": "2024-12-05 to 2026-07-09", "val_range": "2026-07-10 to 2026-12-03",
        "naive_rmse": 2.0, "val_scores": {"rmse": 1.5, "mae": 1.1, "r2": 0.9}}
assert stored_evaluation(info) == {"train_range": info["train_range"], "val_range": info["val_range"], "rmse": 1.5, "mae": 1.1,
                                   "naive_rmse": 2.0}
assert stored_evaluation({}) == {} and stored_evaluation({"val_scores": {"rmse": float("nan")}}) == {}
scored = quiet(InferenceEngine, Registry(temp=(1, {**MODELS["temp"][1], "info": info})))
v = view_of(engine=scored)
json.dumps(v.result.to_dict(), allow_nan=False)
facts = explore.model_facts(v, "temp")
assert facts["mae"] == 1.1 and abs(facts["better_by"] - 25) < 1e-9
panel = ui.model_panel("temp", v.result.metrics["temp"], facts)
assert all(text in panel for text in ("1.1 °C", "25% smaller error", "5 Dec 2024 to 9 Jul 2026", "10 Jul 2026 to 3 Dec 2026", "v1"))
worse = {**facts, "better_by": -10.0}
assert "10% larger error" in ui.model_panel("temp", v.result.metrics["temp"], worse)
assert "Not recorded" in ui.model_panel("aqi", v.result.metrics["aqi"], explore.model_facts(v, "aqi"))
titles = lambda view: [n.title for n in view.notices]
assert "The models already know this period" in titles(v)                                     # June 2026: training
later = TABLE.set_axis(TABLE.index + pd.Timedelta(days=90))
assert "The models were tested on this period" in titles(view_of(later, engine=scored))       # September: validation
assert not [t for t in titles(view_of(TABLE.set_axis(TABLE.index + pd.Timedelta(days=190)), engine=scored)) if "period" in t]
print("[ok] model facts")

# 7. charts: categories, weekday labels, and one readout for all lines
v = view_of(as_of=PAST)
for metric in METRICS:
    rows = data.chart_rows(v, metric, 72, 12)
    spec = charts.hourly_chart(rows, metric, v.now, v.period(72, 12), COLORS, charts.TALL, show_levels=True).to_dict()
    assert spec["height"] == charts.TALL and spec["layer"][0]["encoding"]["x"]["axis"]["format"] == "%a %H:%M"
    if metric != "rain_prob":
        assert (rows["kind"] == "Observed").sum() == 72
    assert (rows["kind"] == "Forecast").sum() == 12
    if metric == "rain_prob":
        continue
    rows = explore.comparison_rows(v, metric)
    assert rows["kind"].value_counts().to_dict() == {"Observed the day before": 24, "Forecast": 24, "Observed afterwards": 24}
    spec = charts.comparison_chart(rows, metric, (v.now, v.now + DAY), COLORS).to_dict()
    assert spec["layer"][0]["encoding"]["color"]["scale"] == {
        "domain": list(charts.COMPARED), "range": [COLORS["observed"], COLORS["forecast"], COLORS["afterwards"]]}
    assert [t["title"] for t in spec["layer"][-1]["encoding"]["tooltip"]] == ["Pakistan time", *charts.COMPARED]
aqi = str(charts.hourly_chart(data.chart_rows(v, "aqi"), "aqi", v.now, v.period(), COLORS, show_levels=True).to_dict())
assert "Unhealthy from 151" in aqi and "Hazardous from 301" not in aqi                        # only the visible range
assert "from 151" not in str(charts.hourly_chart(data.chart_rows(v, "aqi"), "aqi", v.now, v.period(), COLORS).to_dict())
now_only = view_of()
assert set(explore.comparison_rows(now_only, "temp")["kind"]) == {"Observed the day before", "Forecast"}
legend = ui.chart_legend(COLORS, {"Forecast", "Observed afterwards"}, False)
assert "Observed afterwards" in legend and "Observed the day before" not in legend
print("[ok] charts")

# 8. the real page: every metric, periods, and the hour slider
from streamlit.testing.v1 import AppTest  # noqa: E402

os.environ["AGENTWEATHER_DASHBOARD_MODE"] = "demo"
app = quiet(AppTest.from_file(str(Path("dashboard/app.py").resolve()), default_timeout=120).run)


def html():
    assert not app.exception, [e.value for e in app.exception]
    return markup.unescape("".join(str(h.proto.body) for h in app.get("html")))


assert "Example conditions" in html()                                                          # the Overview is still the first page
quiet(app.button_group(key="page").set_value("Forecast").run)
assert "Demo data" in html() and "invented" in html() and "How polluted the air is" in html() and "What this means for you" in html()
for metric in METRICS:
    quiet(app.button_group(key="metric").set_value(metric).run)
    assert fmt.DESCRIPTIONS[metric] in html(), metric
    assert "One hour in detail" in html(), metric
    pair = 2 if metric in ("precip", "rain_prob", "wind_speed", "wind_dir") else 1
    assert len(app.get("vega_lite_chart")) == pair + (metric != "rain_prob"), metric
quiet(app.button_group(key="ahead").set_value(6).run)
quiet(app.button_group(key="past").set_value(0).run)
assert "Average direction over 6 hours" in html()
os.environ["AGENTWEATHER_DASHBOARD_MODE"] = "live"                                              # no key: saved data or the demo
app = quiet(AppTest.from_file(str(Path("dashboard/app.py").resolve()), default_timeout=120).run)
quiet(app.button_group(key="page").set_value("Forecast").run)
if data.CACHE_PATH.exists():                                                                    # old data: no forecast is shown
    assert "No forecast shown" in html() and "One hour in detail" not in html() and "The data is old" in html()
else:
    assert "No real data is available" in html()
print("[ok] the page")

print("All forecast page checks passed.")
