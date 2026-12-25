"""Offline checks for the Past forecasts page: the ledger checks, runs and coverage, the historical labels, the separation
from the live forecast, failed reads, and the page itself (Streamlit's test tool). No Hopsworks: a fake ledger only.
Run: python -m dashboard.past_page_test
"""
import ast
import os

os.environ["HOPSWORKS_API_KEY"] = ""     # never reach Hopsworks from this test, even with a local .env

import html as markup  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import src.utils.config as config  # noqa: E402
from dashboard import data, history, monitor  # noqa: E402
from dashboard.test_doubles import NEWEST, fake_ledger, ledger_rows, quiet, view_of  # noqa: E402
from src.training.champions import METRICS  # noqa: E402

config.HOPSWORKS_API_KEY = ""
UTC = "UTC"


def at(text):
    return pd.Timestamp(text, tz=UTC)


# 1. the real shape: two runs, nothing rejected
checked = history.check_ledger(fake_ledger())
assert not checked.rejected and not checked.missing_columns and len(checked.rows) == 24 * 8
boot, live = history.runs(checked.rows)
assert boot.run_id.startswith("bootstrap") and boot.bootstrap and boot.retro and boot.origins == 23
assert boot.covered == 23 and not boot.complete and boot.window_missing == [at("2026-12-04 07:00")]
assert boot.first_target == at("2026-12-04 08:00") and boot.last_target == at("2026-12-05 06:00")
assert boot.models == {"ridge": 184} and boot.versions == [1] and boot.fallback == 0 and boot.from_models == 184
assert live.origins == 1 and live.covered == 1 and live.fallback == 8 and live.from_models == 0 and not live.retro
assert len(live.window_missing) == 23 and live.versions == [0]
print("[ok] runs and coverage")

# 2. every kind of bad row is left out and counted; nothing is repaired
bad = fake_ledger()
bad.loc[0, "target_time"] = bad.loc[0, "origin_time"] + pd.Timedelta(hours=23)   # not 24 h ahead
bad.loc[1, "horizon_hours"] = 6
bad.loc[2, "metric"] = "pressure"                                                # not a forecast output
bad.loc[3, "forecast_value"] = np.nan
bad.loc[4, "forecast_value"] = np.inf
bad.loc[5, "forecast_value"] = 140.0 if bad.loc[5, "metric"] == "humidity" else -50.0
bad.loc[6, "created_at"] = bad.loc[6, "origin_time"] - pd.Timedelta(hours=1)     # saved before its data existed
bad.loc[7, "origin_time"] = pd.NaT
repeat = bad.iloc[[20]].assign(forecast_value=999.0 if bad.iloc[20]["metric"] == "aqi" else 1.0)
bad = pd.concat([bad, repeat], ignore_index=True)                                # two values, one (run, hour, metric)
checked = history.check_ledger(bad)
assert checked.rejected == {"bad_horizon": 2, "unknown_metric": 1, "invalid_value": 2, "out_of_range": 1,
                            "bad_time": 2, "repeated": 2}, checked.rejected
assert len(checked.rows) == len(bad) - 10
assert set(checked.rows["forecast_value"].round(6)) <= set(fake_ledger()["forecast_value"].round(6))   # no new value
assert "not shown" in history.rejected_text(checked) and "saved before its data existed" in history.rejected_text(checked)
assert history.check_ledger(fake_ledger().drop(columns=["created_at"])).missing_columns == ["created_at"]
print("[ok] invalid records are left out")

# 3. missing hours and metrics stay missing: never filled in, never counted as complete
holey = fake_ledger()
holey = holey[~((holey["origin_time"] == at("2026-12-03 20:00")) & (holey["metric"] == "temp"))]
rows = history.check_ledger(holey).rows
run = history.runs(rows)[0]
table = history.run_table(rows, run.run_id)
target = at("2026-12-04 20:00")
assert run.covered == 22 and target in run.window_missing and target in run.partial_hours
assert np.isnan(table.loc[target, "temp"]) and not np.isnan(table.loc[target, "aqi"]) and len(table) == 23
assert history.hour_table(table).loc[lambda t: t["Target hour (Pakistan)"].str.contains("5 Dec 2026, 01:00"),
                                     "Temperature (°C)"].iloc[0] == "–"
assert target not in set(history.chart_rows(table, "temp")["time"]) and len(history.chart_rows(table, "temp")) == 22
assert "Only 22 of the 24 hours after the newest input hour" in history.missing_text(run) and "Nothing is filled in" in history.missing_text(run)
full = pd.DataFrame(ledger_rows("full", pd.date_range("2026-12-01", periods=24, freq="h", tz=UTC), at("2026-12-02 00:30")))
complete = history.runs(history.check_ledger(full).rows)[0]
assert complete.complete and complete.covered == 24 and history.missing_text(complete) == "" and not complete.retro
assert history.runs(history.check_ledger(pd.concat([fake_ledger(), full])).rows)[0].run_id == "full"   # fullest first
print("[ok] missing hours and metrics")

# 4. the words: historical; input data hours, computation time and target hours named apart; a late run is a
#    retrospective reconstruction, never an operational forecast; never 'current'
title, text = history.warning_parts(boot)
assert title == ("Retrospective historical forecast reconstruction — computed on Sun 6 Dec 2026, 10:35 (Pakistan time) "
                 "from input data up to Fri 4 Dec 2026, 11:00"), title
assert text == "These values do not represent current weather, and they were not available at the time of that data."
assert history.kind(boot) == history.RETRO_TITLE and history.kind(live) == "Historical forecast"
title, text = history.warning_parts(live)                                            # computed when its data was new
assert title == "Historical forecast — generated on Sun 6 Dec 2026, 10:44 (Pakistan time)" and text == (
    "These values do not represent current weather.")
made = history.how_made(boot)
for words in ("retrospective reconstruction, not an operational forecast", "input data hours are Thu 3 Dec 2026, 13:00 to "
              "Fri 4 Dec 2026, 11:00 (23 hours)", "computed and saved on Sun 6 Dec 2026, 10:35, 48 hours after the newest "
              "input hour", "saved models (Ridge regression, version 1)", "one-off run", "covers 23 of the 24 hours",
              "a missing hour stays missing", "reproduce historical forecasts", "not show that a forecast was available at "
              "the time", "real time"):
    assert words in made, words
made = history.how_made(live)
assert "when that data was new" in made and "covers 1 of the 24 hours" in made and "Every value is a fallback" in made
assert "reconstruction" not in made
assert history.made_by(boot) == "Ridge regression, version 1" and history.made_by(live).startswith("Fallback")
assert history.run_label(boot) == "Computed Sun 6 Dec 2026, 10:35 · 23 of 24 hours · models · retrospective reconstruction"
assert "fallback only" in history.run_label(live) and "reconstruction" not in history.run_label(live)
assert "Missing target hours: Fri 4 Dec 2026, 12:00. Its input data hour, Thu 3 Dec 2026, 12:00, is not in this run" in \
    history.missing_text(boot)
table = history.run_table(checked.rows, boot.run_id)
assert list(table.columns[:1]) == ["origin_time"] and all(f"{m}_fallback" in table.columns for m in METRICS)
assert history.chart_rows(table, "rain_prob")["value"].max() <= 100 and set(history.chart_rows(table, "aqi")["kind"]) == {"Forecast"}
print("[ok] labels and words")

# 5. reading: a missing table, a refused key, a slow service, no key; the error text is never passed on
assert list(history.read_ledger(lambda: None, 5).columns) == history.REQUIRED
for error, words in ((RuntimeError("401 Unauthorized at https://host/p/123"), "did not accept the API key"),
                     (TimeoutError("deadline"), "did not answer in time"), (OSError("no route"), "could not be reached")):
    try:
        quiet(history.read_ledger, lambda e=error: (_ for _ in ()).throw(e), 5)
        raise SystemExit("a failed read must raise SourceUnavailable")
    except data.SourceUnavailable as raised:
        assert words in str(raised) and "host" not in str(raised) and "123" not in str(raised)
try:
    history.read_ledger()                                                       # no key: no Hopsworks client at all
    raise SystemExit("no key must raise SourceUnavailable")
except data.SourceUnavailable as raised:
    assert "no Hopsworks API key" in str(raised)
print("[ok] reading the ledger")

# 6. separation: the live forecast and its 3-hour rule are untouched; this page never forecasts or writes
stale = view_of(mode="live", now=NEWEST + pd.Timedelta(days=3))
assert stale.result.status == "stale_data" and data.forecast_table(stale.result).empty
assert "The forecast is hidden" in [n.title for n in stale.notices]
assert data.MAX_AGE_HOURS == 3
for name in ("history.py", "past_page.py"):
    tree = ast.parse(Path("dashboard", name).read_text(encoding="utf-8"))
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not used & {"predict", "load_engine", "make_forecast", "future_curve", "build_view", "insert", "write_ledger",
                       "get_or_create_feature_group", "get_ledger_fg"}, (name, used)
print("[ok] separation from the live forecast")

# 7. the page itself, with the fake ledger (Streamlit's test tool)
from streamlit.testing.v1 import AppTest  # noqa: E402


def past_script():
    from types import SimpleNamespace

    import streamlit as st

    from dashboard import past_page, theme
    from dashboard.test_doubles import ledger_loader

    past_page.render(SimpleNamespace(mode=st.session_state.get("test_mode", "live")), theme.palette("light"),
                     ledger_loader(st.session_state.get("test_case", "good")))


def shown(app):
    parts = [str(h.proto.body) for h in app.get("html")] + [c.value for c in app.caption] + [m.value for m in app.markdown]
    return markup.unescape(re.sub(r"<[^>]+>", "", " ".join(parts)))


def run_page(case="good", mode="live"):
    app = AppTest.from_function(past_script, default_timeout=60)
    app.session_state["test_case"], app.session_state["test_mode"] = case, mode
    quiet(app.run)
    assert not app.exception, [e.value for e in app.exception]
    return app, shown(app)


app, text = run_page()
assert ("Retrospective historical forecast reconstruction — computed on Sun 6 Dec 2026, 10:35 (Pakistan time) from input "
        "data up to Fri 4 Dec 2026, 11:00. These values do not represent current weather") in text
assert all(t in text for t in ("Input data hours", "Computed and saved", "Target hours", "48 hours after the newest input hour"))
assert "Retrospective reconstruction" in text and "not an operational forecast" in text
assert "Incomplete: 23 of 24 hours" in text and "Fri 4 Dec 2026, 12:00" in text            # the missing hour, Pakistan time
assert len(app.get("vega_lite_chart")) == 8 and len(app.selectbox) == 1 and len(app.selectbox[0].options) == 2
assert len(app.dataframe) == 1 and len(app.dataframe[0].value) == 23
assert "Current conditions" not in text and "Live" not in text.replace("Live (Hopsworks)", "")
lime = monitor.lime_origin()
assert lime is None or "An explanation (LIME)" in text                               # the real LIME hour is in the fake run
quiet(app.selectbox[0].select("TEST-ONLY-fallback-run").run)                      # the other run
text = shown(app)
assert not app.exception and "Historical forecast — generated on Sun 6 Dec 2026, 10:44 (Pakistan time). These values do " \
    "not represent current weather." in text and "Every value is a fallback" in text
assert "Incomplete: 1 of 24 hours" in text and len(app.dataframe[0].value) == 1

app, text = run_page("broken")
assert "cannot be read now" in text and "did not answer in time" in text and not app.get("vega_lite_chart")
app, text = run_page("empty")
assert "No saved forecast to show" in text and "No forecast is made up" in text and not app.get("vega_lite_chart")
app, text = run_page("invalid")
assert "No saved forecast to show" in text and "192 saved rows are not shown" in text

app, text = run_page(mode="demo")                                                    # no network unless asked
assert "kept in Hopsworks" in text and not app.get("vega_lite_chart") and len(app.button) == 1
quiet(app.button[0].click().run)
assert not app.exception and len(app.get("vega_lite_chart")) == 8
print("[ok] the page")

# 8. the whole app: the page is listed and works without data/, models/ or a key (a fresh clone, CI, a deployment)
os.environ["AGENTWEATHER_DASHBOARD_MODE"] = "demo"
app = quiet(AppTest.from_file(str(Path("dashboard/app.py").resolve()), default_timeout=180).run)
quiet(app.button_group(key="page").set_value("Past forecasts").run)
assert not app.exception and "kept in Hopsworks" in shown(app)
quiet(app.button(key="past_read").click().run)
assert not app.exception and "no Hopsworks API key is configured" in shown(app) and not app.get("vega_lite_chart")
print("[ok] the page in the app")

print("All past forecast checks passed.")
