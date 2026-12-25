"""AgentWeather dashboard: the entry point.

Run from the repository root:  streamlit run dashboard/app.py
Read only: it never writes to Hopsworks, trains or registers models.

This file holds only the page frame: settings, the sidebar, cached loading, and the choice of page.
A new page is one module with render(view, colors) and one line in PAGES.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # streamlit puts dashboard/ on the path, not the repository root
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from dashboard.hosting import apply_secrets  # noqa: E402

# Before anything reads the settings: copy the hosting platform's secrets (Streamlit Community Cloud) into the
# environment. A local .env still works and wins; without a secrets file st.secrets raises, which counts as empty.
# Only the dashboard's own settings are copied (dashboard/hosting.py).
apply_secrets(st.secrets)

import pandas as pd  # noqa: E402

from dashboard import components as ui  # noqa: E402
from dashboard import data, eda_page, forecast_page, history, monitor_page, overview, past_page, records, theme  # noqa: E402
from dashboard.formatting import local  # noqa: E402
from src.agents.alert_rules import LOCAL_TZ  # noqa: E402

PAGES = {"Overview": overview.render, "Forecast": forecast_page.render,
         "Past forecasts": lambda view, colors: past_page.render(view, colors, ledger_records),
         "Data analysis": eda_page.render,
         "Monitoring": lambda view, colors: monitor_page.render(view, colors, view_records(view))}


# A failed live read raises, and Streamlit does not cache exceptions: the next visit tries again.
@st.cache_data(ttl="15m", show_spinner="Reading the latest data from Hopsworks (up to a minute the first time)...")
def live_features():
    return data.live_features()


@st.cache_resource(ttl="6h", show_spinner="Loading the models from Hopsworks...")
def live_engine():
    return data.live_engine()


@st.cache_data(show_spinner="Reading the saved data...")
def _saved_features(modified):  # `modified` is part of the cache key: a new file is read again
    return data.saved_features()


def saved_features():
    return _saved_features(data.CACHE_PATH.stat().st_mtime if data.CACHE_PATH.exists() else 0)


@st.cache_resource(show_spinner="Loading the models...")
def saved_engine():
    return data.saved_engine()


# The saved forecasts change only when the forecast job writes (stopped since 13 Dec 2026): an hour is fresh enough.
@st.cache_data(ttl="1h", show_spinner="Reading the saved forecasts from Hopsworks (read only)...")
def ledger_records():
    return history.read_ledger()


@st.cache_data(ttl="15m", show_spinner="Reading the agent records from Hopsworks...")
def live_records():
    return records.read_hopsworks_safely()


@st.cache_data(show_spinner="Reading the saved records...")
def _saved_records(modified):  # `modified`: a new log line makes a new cache entry
    return records.read_local()


def saved_records():
    files = list(records.LOG_DIR.glob("*.jsonl")) + list(records.HOURLY_DIR.glob("*/summary.json"))
    return _saved_records(max((f.stat().st_mtime for f in files), default=0))


def view_records(view):
    return records.for_view(view, local=saved_records, remote=live_records)


SOURCES = data.Sources(live_features, live_engine, saved_features, saved_engine)


def pick_moment():
    """Replay controls: a day and an hour in Pakistan time, inside the saved data. None = the newest hour."""
    try:
        hours = saved_features().index
    except data.SourceUnavailable:
        return None
    first, last = local(hours.min()), local(hours.max())
    day = st.date_input("Day", last.date(), min_value=(first + pd.Timedelta(days=2)).date(), max_value=last.date(),
                        help="The page shows what the system would have shown at that moment.")
    latest = last.hour if day == last.date() else 23
    hour = st.selectbox("Hour (Pakistan time)", range(latest, -1, -1), format_func=lambda h: f"{h:02d}:00",
                        key=f"hour_{latest}")
    return pd.Timestamp(day).tz_localize(LOCAL_TZ) + pd.Timedelta(hours=hour)


CAPTIONS = {"replay": "Recorded data from this computer, at a past moment you choose",
            "live": "The latest data and models, read only", "demo": "Invented numbers, for trying the page"}


def sidebar():
    """Returns (mode, moment to replay)."""
    with st.sidebar:
        modes = data.available_modes()
        mode = st.radio("Data", modes, index=modes.index(data.default_mode()), format_func=data.MODES.get,
                        captions=[CAPTIONS[m] for m in modes])
        moment = pick_moment() if mode == "replay" else None
        if mode == "live" and st.button("Refresh", width="stretch"):
            live_features.clear()
            live_engine.clear()
            live_records.clear()
            ledger_records.clear()
    return mode, moment


def main():
    st.set_page_config(page_title="AgentWeather Lahore", page_icon=":material/partly_cloudy_day:", layout="wide")
    colors = theme.palette(st.context.theme.type)
    st.html(theme.css(colors))
    mode, moment = sidebar()
    view = data.build_view(mode, SOURCES, as_of=moment)
    st.html(ui.header(view))
    # in the page and not in the sidebar, which is closed on a phone
    page = st.segmented_control("Page", list(PAGES), default="Overview", required=True, key="page",
                                label_visibility="collapsed")
    if view.notices:
        st.html(ui.notices(view))
    PAGES[page](view, colors)


main()
