"""One hourly Altair chart per metric: the last 24 observed hours, a 'now' line, the next 24 hours.

hourly_chart(rows, metric, now, window, colors) takes the table made by data.chart_rows.
It does no calculation on the forecast; it only decides how the metric is drawn:
  columns for rain (an amount per hour), dots for wind direction (359° and 1° are neighbours, so a
  connecting line would jump), lines for everything else.
"""
import altair as alt
import pandas as pd

from dashboard.formatting import METRICS, clock, local

HEIGHT = 190
HOVER_WIDTH = 14
FIXED_DOMAIN = {"humidity": [0, 100], "rain_prob": [0, 100], "wind_dir": [0, 360]}
# The smallest top of the axis, so that 0.1 mm of rain or a calm hour does not fill the whole chart.
ZERO_BASED = {"precip": 2.0, "uv_index": 4.0, "wind_speed": 4.0}


def y_domain(metric, values):
    """Axis limits: fixed for percentages and degrees, from 0 for amounts, close to the data otherwise."""
    if metric in FIXED_DOMAIN:
        return FIXED_DOMAIN[metric]
    values = pd.Series(values, dtype=float).dropna()
    if metric in ZERO_BASED:
        top = float(values.max()) if len(values) else 0.0
        return [0, max(ZERO_BASED[metric], top * 1.1)]
    if values.empty:
        return [0, 1]
    low, high = float(values.min()), float(values.max())
    margin = max((high - low) * 0.12, 1.0)
    floor = 0.0 if metric == "aqi" else -100.0
    return [max(low - margin, floor), high + margin]


def wall_clock(times):
    """Pakistan wall-clock time, labelled as UTC. The chart axis runs in UTC, so every visitor sees
    Lahore time, whatever the time zone of their browser."""
    return pd.to_datetime(times, utc=True).dt.tz_convert("Asia/Karachi").dt.tz_localize(None).dt.tz_localize("UTC")


def _utc_label(ts):
    return f"{local(ts):%Y-%m-%dT%H:%M:%S}Z"


def hourly_chart(rows, metric, now, window, colors):
    """window: (start, end) of the time axis, the same for every chart so that they line up."""
    title, unit, _ = METRICS[metric]
    data = rows.dropna(subset=["value"]).copy()
    data["hour"] = [clock(t) for t in data["time"]]
    data["source"] = [f"{k} (fallback: same as the day before)" if f else k for k, f in zip(data["kind"], data["fallback"])]
    data["at"] = wall_clock(data["time"])
    data = data[["at", "value", "kind", "fallback", "text", "hour", "source"]]

    x = alt.X("at:T", title=None, scale=alt.Scale(type="utc", domain=[_utc_label(t) for t in window]),
              axis=alt.Axis(format="%H:%M", tickCount=8, labelOverlap=True, grid=False))
    axis = alt.Axis(tickCount=4)
    if metric == "wind_dir":
        axis = alt.Axis(values=[0, 90, 180, 270, 360],
                        labelExpr="{0:'N',90:'E',180:'S',270:'W',360:'N'}[datum.value]")
    y = alt.Y("value:Q", title=None, scale=alt.Scale(domain=y_domain(metric, data["value"]), nice=False), axis=axis)
    color = alt.Color("kind:N", legend=None, scale=alt.Scale(domain=["Observed", "Forecast"],
                                                             range=[colors["observed"], colors["forecast"]]))
    base = alt.Chart(data)
    layers = []
    if metric == "precip":
        layers.append(base.mark_bar(size=6, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(x=x, y=y, color=color))
    elif metric == "wind_dir":
        layers.append(base.mark_circle(size=55, opacity=1).encode(x=x, y=y, color=color))
    else:
        layers.append(base.mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round").encode(x=x, y=y, color=color))
        # an hour between two missing hours has no line to either side: the dot keeps it visible
        layers.append(base.mark_circle(size=12, opacity=1).encode(x=x, y=y, color=color))
    if data["fallback"].any():
        layers.append(base.transform_filter("datum.fallback").mark_circle(
            size=64, opacity=1, stroke=colors["surface"], strokeWidth=2, color=colors["fallback"]).encode(x=x, y=y))

    if window[0] < now < window[1]:  # old data has no forecast to separate
        line = alt.Chart(pd.DataFrame({"at": wall_clock(pd.Series([now])), "label": ["Forecast from here"]}))
        layers.append(line.mark_rule(color=colors["muted"], strokeDash=[6, 4], strokeWidth=1.5).encode(x=x))
        layers.append(line.mark_text(align="left", dx=5, dy=-12, baseline="top", color=colors["muted"], fontSize=11).encode(
            x=x, y=alt.value(0), text="label:N"))

    # the pointer snaps to the nearest hour: a thin visible line, and a wide invisible one that carries the
    # readout (nobody can hold a pointer on a 1-pixel line). Its text is the same as in the cards and table.
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["at"], empty=False, clear="pointerout")
    layers.append(base.mark_rule(color=colors["axis"]).encode(
        x=x, opacity=alt.condition(nearest, alt.value(1), alt.value(0))))
    layers.append(base.mark_rule(strokeWidth=HOVER_WIDTH, opacity=0).encode(
        x=x, tooltip=[alt.Tooltip("text:N", title=title), alt.Tooltip("hour:N", title="Pakistan time"),
                      alt.Tooltip("source:N", title="Type")]).add_params(nearest))

    described = f"{title}{f' in {unit}' if unit else ''}: the last 24 observed hours and the next 24 forecast hours"
    return (alt.layer(*layers).properties(height=HEIGHT, width="container", description=described)
            .configure(background=colors["surface"], font="system-ui, -apple-system, 'Segoe UI', sans-serif")
            .configure_view(stroke=None)
            .configure_axis(labelColor=colors["muted"], gridColor=colors["grid"], domainColor=colors["axis"],
                            tickColor=colors["axis"], labelFontSize=11, domain=False, ticks=False, labelPadding=6))
