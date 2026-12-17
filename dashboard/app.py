"""AgentWeather dashboard: the entry point.

Run from the repository root:  streamlit run dashboard/app.py
Read only: it never writes to Hopsworks, trains or registers models.

This file holds only the page frame: settings, the sidebar, cached loading, and the choice of page.
A new page (Days 26 and 27) is one module with render(view, colors) and one line in PAGES.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # streamlit puts dashboard/ on the path, not the repository root
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard import components as ui  # noqa: E402
from dashboard import data, overview, theme  # noqa: E402
from dashboard.formatting import local  # noqa: E402
from src.agents.alert_rules import LOCAL_TZ  # noqa: E402

PAGES = {"Overview": overview.render}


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


def sidebar():
    """Returns (page, mode, moment to replay)."""
    with st.sidebar:
        page = st.radio("Page", list(PAGES)) if len(PAGES) > 1 else next(iter(PAGES))
        modes = list(data.MODES)
        mode = st.radio("Data", modes, index=modes.index(data.default_mode()), format_func=data.MODES.get,
                        captions=["Recorded data from this computer, at a past moment you choose",
                                  "The latest data and models, read only", "Invented numbers, for trying the page"])
        moment = pick_moment() if mode == "replay" else None
        if mode == "live" and st.button("Refresh", width="stretch"):
            live_features.clear()
            live_engine.clear()
    return page, mode, moment


def main():
    st.set_page_config(page_title="AgentWeather Lahore", page_icon=":material/partly_cloudy_day:", layout="wide")
    colors = theme.palette(st.context.theme.type)
    st.html(theme.css(colors))
    page, mode, moment = sidebar()
    view = data.build_view(mode, SOURCES, as_of=moment)
    st.html(ui.header(view))
    if view.notices:
        st.html(ui.notices(view))
    PAGES[page](view, colors)


main()
