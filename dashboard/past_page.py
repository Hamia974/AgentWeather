"""The Past forecasts page: forecast rows stored in the Forecast Ledger, clearly marked as historical.

Every run is described by three separate times: its input data hours (origin_time), when it was actually computed and
saved (created_at), and its target hours (origin + 24 h). A run computed more than 3 hours after its input data is a
"retrospective historical forecast reconstruction", never an operational forecast of that time.

It is separate from the live forecast. The live pages still hide a forecast made from data older than 3 hours; this
page never calls the models, never changes a value and never calls a past forecast current. It shows only rows that
are in the ledger (history.check_ledger) and says which hours or metrics are missing.

`load` returns the ledger table or raises data.SourceUnavailable; app.py passes a cached Hopsworks read.
"""
import pandas as pd
import streamlit as st

from dashboard import charts, history, monitor
from dashboard import components as ui
from dashboard import formatting as fmt
from dashboard.data import SourceUnavailable
from src.forecast.forecast import HORIZON_HOURS

CHART_ORDER = ["aqi", "temp", "humidity", "precip", "rain_prob", "uv_index", "wind_speed", "wind_dir"]


def render(view, colors, load):
    st.html(ui.section("Past forecasts", "Forecast rows stored in the Forecast Ledger, with their input, computation and "
                                         "target times"))
    st.html(ui.note("This page is separate from the live forecast. The live pages show a forecast only when the data is "
                    "less than 3 hours old, and hide it otherwise. Here you can look at forecast values exactly as they are "
                    "stored in the ledger. Each run shows when its input data is from, when it was actually computed and "
                    "saved, and which hours it forecasts. None of it is a forecast of the weather now."))
    frame = _ledger(view, load)
    if frame is None:
        return
    checked = history.check_ledger(frame)
    if checked.missing_columns:
        st.html(ui.notice("error", "The saved forecasts cannot be read",
                          "The Forecast Ledger is missing the columns " + ", ".join(checked.missing_columns) + "."))
        return
    found = history.runs(checked.rows)
    if not found:
        st.html(ui.notice("warning", "No saved forecast to show",
                          "The Forecast Ledger holds no forecast that passed the checks, so there is nothing to show. "
                          "No forecast is made up to fill the page."))
        if checked.rejected:
            st.caption(history.rejected_text(checked))
        return

    run = found[0]
    if len(found) > 1:
        labels = {r.run_id: history.run_label(r) for r in found}
        chosen = st.selectbox("Saved forecast run", list(labels), format_func=labels.get, key="past_run",
                              help="Each run is one execution of the forecast job, with its computation time. The fullest "
                                   "run is selected first.")
        run = next(r for r in found if r.run_id == chosen)

    st.html(ui.notice("error", *history.warning_parts(run)))
    _summary(run)
    if not run.complete:
        st.html(ui.notice("warning", f"Incomplete: {run.covered} of {HORIZON_HOURS} hours", history.missing_text(run)))
    st.html(ui.note(history.how_made(run)))

    table = history.run_table(checked.rows, run.run_id)
    shown, numbers = st.tabs(["Charts", "Table"])
    with shown:
        _charts(table, run, colors)
    with numbers:
        st.dataframe(history.hour_table(table), hide_index=True, width="stretch", height=460)
        if run.fallback:
            st.caption("* Fallback value: the same as the day before, not from a model.")
        st.caption("– This value is not in the Forecast Ledger. It was not filled in.")

    origin = monitor.lime_origin()
    if origin is not None and (table["origin_time"] == origin).any():
        st.html(ui.note(f"An explanation (LIME) of the value computed from the input data hour {fmt.clock(origin)} is on "
                        "the Monitoring page, under Models."))
    if checked.rejected:
        st.caption(history.rejected_text(checked))
    st.caption("Source: the Forecast Ledger (Hopsworks feature group forecast_ledger, version 1), read only. Times are "
               "Pakistan time. Nothing on this page describes the weather now.")


def _ledger(view, load):
    """The ledger table, or None after showing why there is none. Live mode reads it at once; the other modes do
    not use the network unless the visitor asks."""
    if view.mode != "live" and not st.session_state.get("past_wanted"):
        st.html(ui.notice("info", "The saved forecasts are kept in Hopsworks",
                          "Choose Live (Hopsworks) in the sidebar, or read them now. Reading is read only and takes up "
                          "to a minute the first time."))
        if st.button("Read the saved forecasts (read only)", key="past_read"):
            st.session_state["past_wanted"] = True
            st.rerun()
        return None
    try:
        return load()
    except SourceUnavailable as error:
        st.html(ui.notice("warning", "The saved forecasts cannot be read now",
                          f"{error}. Nothing else on the dashboard is affected; try again later."))
        return None


def _summary(run):
    later = (f"{fmt.duration(run.delay_hours)} after the newest input hour: a reconstruction" if run.retro
             else "When its input data was new")
    cards = [
        ("Input data hours", fmt.hour(run.last_origin) if run.origins == 1 else
         f"{fmt.hour(run.first_origin)} to {fmt.hour(run.last_origin)}", f"{run.origins} hours of stored data"),
        ("Computed and saved", fmt.clock(run.created), later),
        ("Target hours", f"{fmt.hour(run.first_target)} to {fmt.hour(run.last_target)}",
         f"{len(run.full_hours)} target hours with all eight outputs"),
        ("Hours covered", f"{run.covered} of {HORIZON_HOURS}", f"The {HORIZON_HOURS} hours after the newest input hour"),
        ("Made by", history.made_by(run), "As stored with each value"),
    ]
    st.html('<div class="aw-strip five">' + "".join(ui.card(a, b, "", c) for a, b, c in cards) + "</div>")


def _charts(table, run, colors):
    window = (run.last_origin, run.last_origin + pd.Timedelta(hours=HORIZON_HOURS))
    rows = {m: history.chart_rows(table, m) for m in CHART_ORDER}
    st.html(ui.chart_legend(colors, {"Forecast"}, any(r["fallback"].any() for r in rows.values())))
    for left in range(0, len(CHART_ORDER), 2):
        for column, metric in zip(st.columns(2), CHART_ORDER[left:left + 2]):
            with column, st.container(border=True, key=f"card_past_{metric}", height="stretch"):
                st.html(ui.plain_chart_title(fmt.heading(metric).replace(" (°)", ""),
                                             "Retrospective reconstruction" if run.retro else "Historical forecast"))
                if rows[metric]["value"].notna().any():
                    st.altair_chart(charts.hourly_chart(rows[metric], metric, window[0], window, colors), width="stretch",
                                    theme=None, key=f"past_{metric}")
                else:
                    st.caption("This run has no value for this output.")
