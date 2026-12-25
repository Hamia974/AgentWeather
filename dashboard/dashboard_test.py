"""Day 25 offline checks for the dashboard: data preparation, formatting, notices, charts, and the
whole page run by Streamlit's own test tool. No Hopsworks, no browser; works without data/ and models/.
Run: python -m dashboard.dashboard_test
"""
import ast
import os
import re
import tempfile
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from dashboard import charts, data, demo, theme
from dashboard import components as ui
from dashboard import formatting as fmt
from dashboard.test_doubles import ENGINE, MODELS, NEWEST, TABLE, Registry, quiet, unavailable, view_of
from src.agents.alert_rules import AQI_CATEGORIES
from src.forecast.inference import InferenceEngine
from src.training.champions import METRICS

COLORS = theme.palette("light")


def titles(view):
    return [n.title for n in view.notices]


def page(view):
    return "".join([ui.header(view), ui.notices(view), ui.section(*ui.conditions_title(view)), ui.current_conditions(view),
                    ui.data_status(view), ui.section(*ui.hours_title(view)), *[ui.chart_title(view, m) for m in METRICS]])


# 1. formatting: units, rounding, and a gap is never shown as a number
assert fmt.with_unit("temp", 15) == "15.0 °C" and fmt.with_unit("rain_prob", 0.456) == "46%"
assert fmt.with_unit("wind_dir", 277) == "277° (west)" and fmt.with_unit("wind_dir", 359.8) == "0° (north)"
assert fmt.with_unit("uv_index", 3) == "3.0" and fmt.with_unit("aqi", 93.6) == "94 US AQI"
assert fmt.number("temp", -0.04) == "0.0" and fmt.number("temp", -3.2) == "-3.2"
for bad in (None, np.nan, np.inf, -np.inf, "n/a", pd.NA):
    assert not fmt.is_number(bad) and fmt.display_value("temp", bad) is None, bad
    assert all(fmt.with_unit(m, bad) == fmt.NO_VALUE for m in METRICS)
    assert fmt.aqi_level(bad) is None and fmt.uv_level(bad) is None
assert set(fmt.METRICS) == set(METRICS)
assert [fmt.aqi_level(v) for v in (50, 51, 150, 151, 300, 301, 900)] == [
    "Good", "Moderate", "Unhealthy for sensitive groups", "Unhealthy", "Very unhealthy", "Hazardous", "Hazardous"]
assert set(fmt.AQI_ADVICE) == set(theme.AQI_COLORS) == {name for _, name in AQI_CATEGORIES}
assert [fmt.uv_level(v) for v in (0, 2.9, 3, 6, 8, 11)] == ["Low", "Low", "Moderate", "High", "Very high", "Extreme"]
assert [fmt.duration(h) for h in (0.5, 1 / 60, 1, 6, 47, 105.2, None)] == [
    "30 minutes", "1 minute", "1 hour", "6 hours", "47 hours", "4 days", fmt.NO_VALUE]
assert fmt.clock(pd.Timestamp("2026-12-13T20:00Z")) == "Mon 14 Dec 2026, 01:00" and fmt.clock(None) == fmt.NO_VALUE
assert fmt.titles(["temp", "uv_index", "aqi"]) == "temperature, UV index and air quality index"
print("[ok] formatting")

# 2. normal data: the same numbers as the inference layer, nothing calculated again
v = view_of()
assert v.source == "saved" and v.now == NEWEST and v.result.status == "ok" and not v.is_stale and v.observed_hours == 24
table = data.forecast_table(v.result)
assert len(table) == 24 and (table.index > v.now).all()
assert table["temp"].iloc[-1] == v.result.metrics["temp"].value == TABLE["temp"].iloc[-1] + 0.1
rows = data.chart_rows(v, "temp")
assert rows["kind"].value_counts().to_dict() == {"Observed": 24, "Forecast": 24}
assert (rows.loc[rows["kind"] == "Observed", "time"] <= v.now).all() and (rows.loc[rows["kind"] == "Forecast", "time"] > v.now).all()
rain = data.chart_rows(v, "rain_prob")
assert set(rain["kind"]) == {"Forecast"} and np.allclose(rain["value"], table["rain_prob"] * 100)     # shown in %
low, high, when = data.forecast_range(v, "temp")
assert low == table["temp"].min() and high == table["temp"].max() and table["temp"][when] == high
hours = data.hourly_table(v)
assert len(hours) == 48 and list(hours["Type"].unique()) == ["Observed", "Forecast"]
assert list(hours.columns[2:]) == ["Air quality index (US AQI)", "Temperature (°C)", "Humidity (%)", "Precipitation (mm/h)",
                                   "Chance of rain (%)", "UV index", "Wind speed (m/s)", "Wind direction (°)"]
assert (hours.loc[hours["Type"] == "Observed", "Chance of rain (%)"] == fmt.NO_VALUE).all()           # never observed
html = page(v)
assert "Random forest v2" in html and "8 of 8 in use" in html and "The next 24 hours" in html
assert fmt.number("temp", TABLE["temp"].iloc[-1]) in html
print("[ok] current values, forecast table, chart rows")

# 3. imputed, missing and invalid values are gaps in the observations
t = TABLE.copy()
t.loc[t.index[-1], "temp_imputed"] = True
t["humidity"] = t["humidity"].astype(object)
t.loc[t.index[-1], "humidity"] = "n/a"
t.loc[t.index[-1], "aqi"] = np.inf
v = view_of(t)
assert v.newest["temp"] != v.newest["temp"] and pd.isna(v.newest["humidity"]) and pd.isna(v.newest["aqi"])
assert v.newest["wind_speed"] == TABLE["wind_speed"].iloc[-1]
html = page(v)
assert "no recent air-quality observation" in html and "nan" not in html.lower().replace("unan", "") and "inf<" not in html
assert "Not observed then: air quality index, temperature and humidity" in html
assert v.result.status == "degraded" and data.chart_rows(v, "temp")["value"].notna().sum() == 47
flags = t.copy()
flags[[c for c in flags if c.endswith("_imputed")]] = "True"                # flags read from a file as text
v = view_of(flags)
assert v.newest is None and v.observed_hours == 0 and "No observations" in titles(v)
assert "Nothing was observed recently" in page(v)
gap = view_of(TABLE.drop(TABLE.index[-6:-3]))
assert gap.observed_hours == 21 and len(gap.observed) == 96                  # a missing hour is a hole, not a straight line
assert data.chart_rows(gap, "temp").query("kind == 'Observed'")["value"].isna().sum() == 3
print("[ok] imputed, missing and invalid values")

# 4. old data: a visible warning, no forecast, and nothing is called current
late = NEWEST + pd.Timedelta(days=4, hours=9)
v = view_of(mode="live", now=late)
assert v.result.status == "stale_data" and v.is_stale and v.badge == "Live, data is old"
assert v.notices[0].level == "error" and v.notices[0].title == "The data is old" and "4 days ago" in v.notices[0].text
assert "The forecast is hidden" in titles(v) and data.forecast_table(v.result).empty
assert all(data.forecast_range(v, m) is None for m in METRICS)
assert set(data.chart_rows(v, "temp")["kind"]) == {"Observed"} and len(data.chart_rows(v, "temp")) == 24
assert v.period() == (NEWEST - pd.Timedelta(hours=24), NEWEST)
html = page(v)
assert "Last known conditions" in html and "Current conditions" not in html and "The next 24 hours" not in html
assert "Random forest" not in html and "8 of 8 ready" in html and "No forecast available" in html and "var(--aw-error)" in html
fresh = view_of(mode="live", now=NEWEST + pd.Timedelta(minutes=20))
assert fresh.badge == "Live" and fresh.notices == [] and "Current conditions" in page(fresh) and "Observed 20 minutes ago" in page(fresh)
patchy = view_of(TABLE.drop(TABLE.index[-15:-2]))
assert patchy.result.status == "low_coverage" and "The forecast is hidden" in titles(patchy) and data.forecast_table(patchy.result).empty
print("[ok] stale and patchy data")

# 5. fallback forecasts are named, marked in the charts and starred in the table
v = view_of(engine=quiet(InferenceEngine, Registry(temp=None, uv_index=None)))
notes = [n for n in v.notices if n.title == "Simplified forecast"]
assert len(notes) == 1 and "temperature and UV index" in notes[0].text and "no model is installed" in notes[0].text
assert "Fallback: same as the day before" in ui.chart_title(v, "temp") and "Random forest" in ui.chart_title(v, "aqi")
assert "6 of 8 in use" in ui.data_status(v)
rows = data.chart_rows(v, "temp")
assert rows.query("kind == 'Forecast'")["fallback"].all() and not rows.query("kind == 'Observed'")["fallback"].any()
starred = data.hourly_table(v).query("Type == 'Forecast'")
assert starred["Temperature (°C)"].str.endswith("*").all() and not starred["Humidity (%)"].str.endswith("*").any()
v = view_of(engine=quiet(InferenceEngine, Registry(**{m: None for m in METRICS})))
assert "for all metrics" in next(n.text for n in v.notices if n.title == "Simplified forecast")
t = TABLE.copy()
t.loc[t.index[-5], "temp_roll_3h"] = np.nan                                  # only an earlier hour is affected
assert "Simplified forecast for some hours" in titles(view_of(t))
codes = set(re.findall(r'reason\[?:?\]?(?:\.loc\[ok\])? = "(\w+)"', Path("src/forecast/forecast.py").read_text(encoding="utf-8")))
assert codes and codes <= set(fmt.REASONS), codes - set(fmt.REASONS)          # every reason has plain words
issues = set(re.findall(r'issue\("(\w+)"', Path("src/forecast/inference.py").read_text(encoding="utf-8")))
assert issues == set(fmt.ISSUES)
print("[ok] fallback forecasts")

# 6. sources: live -> saved -> demo, and the page always says what it shows
down = dict(live_features=unavailable(), live_engine=lambda: ENGINE, saved_engine=lambda: ENGINE)
v = quiet(data.build_view, "live", data.Sources(saved_features=lambda: TABLE, **down), now=late)
assert v.source == "saved" and v.badge == "Saved data" and "Live data is not available" in titles(v) and v.is_stale
v = quiet(data.build_view, "live", data.Sources(saved_features=unavailable("there is no saved data"), **down), now=late)
assert v.source == "demo" and v.badge == "Demo data" and {"Demo data", "No real data is available"} <= set(titles(v))
assert "Hopsworks could not be reached and there is no saved data" in "".join(n.text for n in v.notices)
v = quiet(data.build_view, "live", data.Sources(live_features=lambda: TABLE, live_engine=unavailable("models"), saved_engine=lambda: ENGINE,
                                                saved_features=lambda: TABLE), now=late)
assert v.source == "saved"
v = view_of(mode="demo")
assert v.source == "demo" and v.now == demo.DEMO_NOW and v.now < pd.Timestamp("2026-01-01", tz="UTC")   # cannot look like today
html = page(v)
assert "invented" in html and "Example conditions" in html and "Current conditions" not in html and "Observed Wed" not in html
pd.testing.assert_frame_equal(demo.demo_features(), demo.demo_features())
past = TABLE.index[150]
v = view_of(as_of=past)
assert v.now == past and v.result.origin_time == past and v.observed.index.max() == past              # no look into the future
assert v.notices[0].title == "Replay of saved data" and fmt.clock(past) in v.notices[0].text
before = view_of(engine=quiet(InferenceEngine, Registry(aqi=(2, {**MODELS["aqi"][1], "info": {"trained_at": "2026-12-04 12:59 UTC"}}))))
assert "The models already know this period" in titles(before) and "The models already know this period" not in titles(v)
empty = view_of(TABLE.iloc[:0], mode="live", now=late)
assert empty.result.status == "unavailable" and empty.newest is None and "No forecast" in titles(empty) and page(empty)
try:
    data.build_view("other")
    raise SystemExit("an unknown mode must be refused")
except ValueError:
    pass
with tempfile.TemporaryDirectory() as tmp:
    for name, text in (("none.csv", None), ("empty.csv", ""), ("header.csv", "timestamp,temp\n")):
        path = Path(tmp) / name
        if text is not None:
            path.write_text(text, encoding="utf-8")
        try:
            quiet(data.saved_features, path)
            raise SystemExit(f"{name} must be refused")
        except data.SourceUnavailable as error:
            assert tmp not in str(error)                                      # no local paths on the screen
    assert data.default_mode(Path(tmp) / "none.csv") == "demo" and data.default_mode(Path(tmp) / "empty.csv") == "replay"
    os.environ["AGENTWEATHER_DASHBOARD_MODE"] = "live"
    assert data.default_mode(Path(tmp) / "none.csv") == "live"
    del os.environ["AGENTWEATHER_DASHBOARD_MODE"]
import src.utils.config as config  # noqa: E402

config.HOPSWORKS_API_KEY = ""
try:
    data.live_features()                                                       # must not ask for a key in the terminal
    raise SystemExit("live data needs a key")
except data.SourceUnavailable as error:
    assert "API key" in str(error)

release = threading.Event()                                                     # a connection that hangs
assert data.with_deadline("quick", lambda: 5, 5) == 5
for expected in ("did not answer in time", "has not answered yet"):             # the second call starts nothing
    try:
        data.with_deadline("slow", release.wait, 0.1)
        raise SystemExit("a hanging read must be given up")
    except data.SourceUnavailable as error:
        assert expected in str(error)
release.set()
data._waiting["slow"].join(5)
assert data.with_deadline("slow", lambda: "back", 5) == "back"                  # works again afterwards
try:
    data.with_deadline("broken", lambda: 1 / 0, 5)
    raise SystemExit("the error must be passed on")
except ZeroDivisionError:
    pass
print("[ok] live, saved, replay and demo sources")

# 7. charts: every metric, shared time axis, Lahore time, sensible limits
assert charts.y_domain("precip", [0, 0]) == [0, 2.0] and charts.y_domain("precip", [10]) == [0, 11.0]
assert charts.y_domain("rain_prob", [5]) == [0, 100] and charts.y_domain("temp", []) == [0, 1]
assert charts.y_domain("aqi", [0, 5])[0] == 0 and charts.y_domain("temp", [-3, 4])[0] < -3
v = view_of(engine=quiet(InferenceEngine, Registry(temp=None)))
for metric in METRICS:
    spec = charts.hourly_chart(data.chart_rows(v, metric), metric, v.now, v.period(), COLORS).to_dict()
    marks = [layer["mark"]["type"] for layer in spec["layer"]]
    assert marks[0] == {"precip": "bar", "wind_dir": "circle"}.get(metric, "line")
    axis = spec["layer"][0]["encoding"]["x"]["scale"]
    assert axis["type"] == "utc" and axis["domain"] == ["2026-06-09T14:00:00Z", "2026-06-11T14:00:00Z"]   # 09:00 UTC = 14:00 in Lahore
    assert spec["layer"][0]["encoding"]["color"]["scale"] == {"domain": ["Observed", "Forecast"],
                                                              "range": [COLORS["observed"], COLORS["forecast"]]}
    assert (COLORS["fallback"] in str(spec["layer"])) == (metric == "temp")
    assert "Forecast from here" in str(spec["datasets"])
    hover = spec["layer"][-1]
    assert hover["mark"]["strokeWidth"] >= 10 and [t["field"] for t in hover["encoding"]["tooltip"]] == ["text", "hour", "source"]
old = view_of(mode="live", now=late)
assert "Forecast from here" not in str(charts.hourly_chart(data.chart_rows(old, "aqi"), "aqi", old.now, old.period(), COLORS).to_dict())
assert [round(ui.aqi_marker(a), 1) for a in (-5, 0, 50, 100, 250, 500, 900)] == [0, 0, 16.7, 33.3, 75, 100, 100]
assert set(theme.PALETTES["light"]) == set(theme.PALETTES["dark"]) and theme.palette(None) == theme.PALETTES["light"]
assert "<script>" not in ui.card("<script>", "<script>", "<script>", "<script>", "<script>")
print("[ok] charts and components")

# 8. the dashboard has no forecasting, training, writing or model-loading code of its own
used, imported = set(), set()
for path in Path("dashboard").glob("*.py"):
    if path.name.endswith("_test.py") or path.name == "test_doubles.py":
        continue
    tree = ast.parse(path.read_text(encoding="utf-8"))
    used |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    imported |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    if path.name not in ("app.py", "overview.py", "forecast_page.py", "monitor_page.py", "past_page.py", "eda_page.py"):
        assert "streamlit" not in {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}, path
assert not used & {"insert_rows", "write_features", "write_raw", "write_ledger", "register", "fit", "joblib", "make_forecast",
                   "future_curve", "to_csv", "load_features_incremental", "load_features_any",
                   # Day 27: the Monitoring page only reads what the agents recorded
                   "write_fg", "save_alerts", "save_report", "save_drift_log", "notify_team", "set_github_output", "flush",
                   "run_graph", "run_drift_checks", "run_alert_agent", "run_report_agent", "run_retraining", "call_llm"}, used
assert {m for m in imported if m and m.startswith("src.forecast")} == {"src.forecast.forecast", "src.forecast.inference"}
assert {m for m in imported if m and m.startswith(("src.agents", "src.training.retrain", "src.workflow"))} <= {
    "src.agents.alert_rules", "src.agents.drift_agent", "src.agents.storage"}, imported
storage = [a.name for path in Path("dashboard").glob("*.py") for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
           if isinstance(n, ast.ImportFrom) and n.module == "src.agents.storage" for a in n.names]
assert set(storage) <= {"read_fg_if_exists"}, storage                          # reads only; a missing table is not created
# the invented test values (test_doubles.py) can never reach a page: only tests import them
for path in Path("dashboard").glob("*.py"):
    if not (path.name.endswith("_test.py") or path.name == "test_doubles.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        assert "dashboard.test_doubles" not in modules and "test_doubles" not in names, path
print("[ok] separation")

# 9. the real page, run by Streamlit's test tool. Without data/ and models/ (GitHub) it must still work.
from streamlit.testing.v1 import AppTest  # noqa: E402


def run_app(mode):
    os.environ["AGENTWEATHER_DASHBOARD_MODE"] = mode
    app = quiet(AppTest.from_file(str(Path("dashboard/app.py").resolve()), default_timeout=120).run)
    assert not app.exception, [e.value for e in app.exception]
    return app, "".join(str(h.proto.body) for h in app.get("html"))


app, html = run_app("demo")
assert "Demo data" in html and "invented" in html and len(app.get("vega_lite_chart")) == 8 and len(app.dataframe) == 2
app, html = run_app("live")                                                     # no key and no network in the tests
assert "Current conditions" not in html and ("Live data is not available" in html or "No real data is available" in html)
app, html = run_app("replay")
assert ("Replay of saved data" in html) == data.CACHE_PATH.exists() and len(app.get("vega_lite_chart")) == 8
if data.CACHE_PATH.exists():
    day = app.date_input[0]
    quiet(day.set_value(day.value - pd.Timedelta(days=3)).run)
    assert not app.exception and len(app.get("vega_lite_chart")) >= 1
print("[ok] the page runs in all three modes")

print("All dashboard checks passed.")
