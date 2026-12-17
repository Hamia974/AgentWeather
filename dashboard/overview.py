"""The Overview page: what it is like now, how good the data is, and the next 24 hours."""
import pandas as pd
import streamlit as st

from dashboard import components as ui
from dashboard import formatting as fmt
from dashboard.charts import hourly_chart
from dashboard.data import chart_rows, hourly_table

CHART_ORDER = ["aqi", "temp", "humidity", "precip", "rain_prob", "uv_index", "wind_speed", "wind_dir"]


def render(view, colors):
    st.html(ui.section(*ui.conditions_title(view)))
    st.html(ui.current_conditions(view))
    st.html(ui.data_status(view))

    st.html(ui.section(*ui.hours_title(view)))
    charts, table = st.tabs(["Charts", "Table"])
    with charts:
        _charts(view, colors)
    with table:
        hours = hourly_table(view)
        if hours.empty:
            st.info("There are no hourly values to show.")
        else:
            st.dataframe(hours, hide_index=True, width="stretch", height=460)
            if hours.apply(lambda c: c.str.endswith("*")).any().any():
                st.caption("* Fallback value: the same as the day before, not from a model.")
    with st.expander("Models and data checks"):
        _about(view)
    st.caption(ui.source_note(view))


def _charts(view, colors):
    rows = {metric: chart_rows(view, metric) for metric in CHART_ORDER}
    st.html(ui.chart_legend(colors, {k for r in rows.values() for k in r["kind"]},
                            any(r["fallback"].any() for r in rows.values())))
    for left in range(0, len(CHART_ORDER), 2):
        for column, metric in zip(st.columns(2), CHART_ORDER[left:left + 2]):
            with column, st.container(border=True, key=f"card_{metric}", height="stretch"):
                st.html(ui.chart_title(view, metric))
                if rows[metric]["value"].notna().any():
                    st.altair_chart(hourly_chart(rows[metric], metric, view.now, view.period(), colors), width="stretch",
                                    theme=None, key=f"chart_{metric}")
                    if metric == "precip" and not rows[metric]["value"].any():
                        st.caption("No rain in any of these hours.")
                else:
                    st.caption("There is no forecast, and this value cannot be observed." if metric == "rain_prob"
                               else "No values for these hours.")


def _about(view):
    table = []
    for metric, f in view.result.metrics.items():
        model = view.result.models.get(metric, {})
        state = {"ok": "In use", "fallback": "Fallback", "unavailable": "No forecast"}[f.status]
        table.append({"Metric": fmt.METRICS[metric][0], "Newest forecast": fmt.with_unit(metric, f.value),
                      "Made by": fmt.model_name(f), "Status": state + (f": {fmt.REASONS.get(f.reason, f.reason)}" if f.reason else ""),
                      "Trained": model.get("trained_at") or fmt.NO_VALUE})
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    if view.result.target_time is not None:
        st.caption(f"The newest forecast was made from the data of {fmt.clock(view.result.origin_time)} "
                   f"for {fmt.clock(view.result.target_time)} (Pakistan time).")
    if view.result.issues:
        st.markdown("**Data checks**")
        for issue in view.result.issues:
            which = fmt.join_words(dict.fromkeys(fmt.METRICS[m][0] for m in fmt.METRICS if any(
                c == m or c.startswith(f"{m}_") for c in issue["columns"])))
            st.markdown(f"- {fmt.ISSUES.get(issue['code'], issue['code'])}" + (f" ({which})." if which else "."))
