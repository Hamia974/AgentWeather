"""The Forecast page (Day 26): explore one metric in detail.

Choose a metric and a period -> key figures, a large chart, a comparison with the day before (in a replay also with
what was observed afterwards), the hourly numbers, the AQI or UV categories, all metrics at one hour, and the model.
The calculations are in explore.py, the drawing in charts.py and components.py.
"""
import pandas as pd
import streamlit as st

from dashboard import charts, explore
from dashboard import components as ui
from dashboard import formatting as fmt
from dashboard.data import CONTEXT_HOURS, HISTORY_HOURS, HORIZON_HOURS, chart_rows

AHEAD = [6, 12, HORIZON_HOURS]
PAST = [0, HISTORY_HOURS, CONTEXT_HOURS - HISTORY_HOURS]
# shown below the main chart, because the two are easier to understand together
COMPANION = {"precip": "rain_prob", "rain_prob": "precip", "wind_speed": "wind_dir", "wind_dir": "wind_speed"}


def render(view, colors):
    st.html(ui.status_line(view))
    metric = st.pills("Metric", list(fmt.METRICS), default="aqi", required=True, key="metric",
                      format_func=lambda m: fmt.METRICS[m][0])
    ahead, past = _period(view)
    facts = explore.model_facts(view, metric, ahead)

    st.html(ui.metric_intro(view, metric, facts))
    figures = explore.figures(view, metric, ahead)
    if figures:
        with st.container(key="figures"):
            st.html(ui.figure_cards(figures))
    if view.result.usable and facts["from_model"] < facts["hours"]:
        st.html(ui.note(fmt.FALLBACK_HELP))
    _charts(view, metric, ahead, past, colors)
    _categories(view, metric, ahead)
    if view.result.usable:
        _one_hour(view)
    st.html(ui.section("The model behind this forecast" if view.result.usable else "The model for this metric",
                       f"{fmt.METRICS[metric][0]}, 24 hours ahead"))
    st.html(ui.model_panel(metric, view.result.metrics[metric], facts))
    if facts["mae"] is not None:
        st.caption("The errors were measured once, when the model was made, on past data from Open-Meteo and CAMS. They are "
                   "not a promise for today, and errors against live station readings can be larger.")
    st.caption(ui.source_note(view))


def _period(view):
    """The one row of controls; everything below follows it. Returns (hours ahead, observed hours)."""
    left, right = st.columns(2)
    with left:
        ahead = st.segmented_control("Forecast", AHEAD, default=HORIZON_HOURS, required=True, key="ahead",
                                     format_func=lambda h: f"Next {h} h", disabled=not view.result.usable)
    with right:
        past = st.segmented_control("Observed hours in the chart", PAST, default=HISTORY_HOURS, required=True, key="past",
                                    format_func=lambda h: f"Last {h} h" if h else "None")
    return ahead, past if past or view.result.usable else HISTORY_HOURS  # without a forecast, history is all there is


def _charts(view, metric, ahead, past, colors):
    timeline, comparison, numbers = st.tabs(["Timeline", "Compare with the day before", "Hourly values"])
    with timeline:
        rows = {m: chart_rows(view, m, past, ahead) for m in (metric, COMPANION.get(metric)) if m}
        st.html(ui.chart_legend(colors, {k for r in rows.values() for k in r["kind"]},
                                any(r["fallback"].any() for r in rows.values())))
        if metric in ("precip", "rain_prob") and view.result.usable:
            st.html(ui.note(explore.rain_summary(view, ahead)))
        for m, r in rows.items():
            with st.container(border=True, key=f"card_main_{m}"):
                st.html(ui.chart_title(view, m))
                if r["value"].notna().any():
                    st.altair_chart(charts.hourly_chart(r, m, view.now, view.period(past, ahead), colors,
                                                        charts.TALL if m == metric else charts.HEIGHT, show_levels=True),
                                    width="stretch", theme=None, key=f"main_{m}")
                else:
                    st.caption("There is nothing to show for these hours.")
        sources = explore.aqi_sources(view, past) if metric == "aqi" else {}
        if sources.get("station") and sources.get("model"):
            st.html(ui.note("Be careful with jumps: the observed hours come from two sources that can differ a lot at the same "
                            f"hour (AQICN station: {sources['station']} h, CAMS model estimate: {sources['model']} h)."))
    with comparison:
        _comparison(view, metric, ahead, colors)
    with numbers:
        table = explore.values_table(view, metric, ahead)
        if table.empty:
            st.caption("No forecast is shown, so there are no hourly values.")
        else:
            st.dataframe(table, hide_index=True, width="stretch", height=460)


def _comparison(view, metric, ahead, colors):
    if not view.result.usable:
        st.caption("No forecast is shown, so there is nothing to compare.")
        return
    st.html(ui.note(explore.change_sentence(view, metric, ahead)))
    outcome = explore.outcome_sentence(view, metric, ahead)
    if outcome:
        st.html(ui.note(outcome))
        st.caption("One day says little about a model: see its average error below.")
    if metric == "rain_prob":
        return
    rows = explore.comparison_rows(view, metric, ahead)
    if not rows["value"].notna().any():
        return
    st.html(ui.chart_legend(colors, set(rows["kind"]), rows["fallback"].any()))
    with st.container(border=True, key=f"card_compare_{metric}"):
        st.html(ui.chart_title(view, metric))
        st.altair_chart(charts.comparison_chart(rows, metric, (view.now, view.now + pd.Timedelta(hours=ahead)), colors),
                        width="stretch", theme=None, key=f"compare_{metric}")


def _categories(view, metric, ahead):
    """AQI and UV: the categories the forecast reaches with their advice, and the whole scale."""
    if not fmt.levels(metric):
        return
    found = explore.level_hours(view, metric, ahead)
    if found:
        st.html(ui.section("What this means for you", f"Forecast hours in each category, next {ahead} hours"))
        st.html(ui.level_list(metric, found, sum(count for _, count, _ in found)))
    with st.expander(f"All {'US AQI' if metric == 'aqi' else 'UV index'} categories"):
        st.dataframe(pd.DataFrame([{"From": start, "Category": name, "Advice": advice}
                                   for start, name, advice in fmt.levels(metric)]), hide_index=True, width="stretch")


def _one_hour(view):
    hours = explore.hour_options(view)
    st.html(ui.section("One hour in detail", "All metrics at the same hour of the forecast"))
    when = st.select_slider("Hour (Pakistan time)", hours, value=hours[0], format_func=fmt.hour, key=f"hour_{view.now}")
    st.html(ui.hour_cards(explore.one_hour(view, when)))
