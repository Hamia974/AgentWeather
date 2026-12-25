"""The Altair charts. They do no calculation on the forecast; they only decide how a metric is drawn.

hourly_chart      observed hours, a line where the forecast starts, forecast hours (rows: data.chart_rows)
comparison_chart  the forecast on top of the day before, and in a replay of what was observed afterwards
                  (rows: explore.comparison_rows)
Every metric has one way of drawing:
  columns for rain (an amount per hour), dots for wind direction (359° and 1° are neighbours, so a
  connecting line would jump), lines for everything else.
"""
import altair as alt
import pandas as pd

from dashboard.formatting import METRICS, clock, levels, local

HEIGHT = 190
TALL = 300                # the one large chart of the Forecast page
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


def _x(window):
    """The shared time axis. Longer than two days: the weekday is written next to the hour."""
    long = window[1] - window[0] > pd.Timedelta(hours=48)
    return alt.X("at:T", title=None, scale=alt.Scale(type="utc", domain=[_utc_label(t) for t in window]),
                 axis=alt.Axis(format="%a %H:%M" if long else "%H:%M", tickCount=8, labelOverlap=True, grid=False))


def _y(metric, values):
    axis = alt.Axis(tickCount=4)
    if metric == "wind_dir":
        axis = alt.Axis(values=[0, 90, 180, 270, 360],
                        labelExpr="{0:'N',90:'E',180:'S',270:'W',360:'N'}[datum.value]")
    return alt.Y("value:Q", title=None, scale=alt.Scale(domain=y_domain(metric, values), nice=False), axis=axis)


def _prepare(rows):
    data = rows.dropna(subset=["value"]).copy()
    data["hour"] = [clock(t) for t in data["time"]]
    data["source"] = [f"{k} (fallback: same as the day before)" if f else k for k, f in zip(data["kind"], data["fallback"])]
    data["at"] = wall_clock(data["time"])
    return data[["at", "value", "kind", "fallback", "text", "hour", "source"]]


def _marks(base, metric, x, y, color):
    if metric == "wind_dir":
        return [base.mark_circle(size=55, opacity=1).encode(x=x, y=y, color=color)]
    return [base.mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round").encode(x=x, y=y, color=color),
            # an hour between two missing hours has no line to either side: the dot keeps it visible
            base.mark_circle(size=12, opacity=1).encode(x=x, y=y, color=color)]


def _fallback_dots(base, x, y, colors):
    return base.transform_filter("datum.fallback").mark_circle(
        size=64, opacity=1, stroke=colors["surface"], strokeWidth=2, color=colors["fallback"]).encode(x=x, y=y)


def _level_lines(metric, values, x, y, colors):
    """Dashed lines where the official AQI or UV category changes, only inside the visible range."""
    low, high = y_domain(metric, values)
    lines = pd.DataFrame([{"value": start, "label": f"{name} from {start}"} for start, name, _ in levels(metric)
                          if low < start < high])
    if lines.empty:
        return []
    base = alt.Chart(lines)
    return [base.mark_rule(color=colors["muted"], strokeDash=[6, 4], strokeWidth=1.5, opacity=0.6).encode(y=y),
            base.mark_text(align="left", dx=4, dy=-6, color=colors["muted"], fontSize=11).encode(
                x=alt.value(0), y=y, text="label:N")]


def _hover(base, x, tooltip, colors):
    """The pointer snaps to the nearest hour: a thin visible line, and a wide invisible one that carries the
    readout (nobody can hold a pointer on a 1-pixel line). Its text is the same as in the cards and table."""
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["at"], empty=False, clear="pointerout")
    return [base.mark_rule(color=colors["axis"]).encode(x=x, opacity=alt.condition(nearest, alt.value(1), alt.value(0))),
            base.mark_rule(strokeWidth=HOVER_WIDTH, opacity=0).encode(x=x, tooltip=tooltip).add_params(nearest)]


def _finish(layers, height, description, colors):
    return (alt.layer(*layers).properties(height=height, width="container", description=description)
            .configure(background=colors["surface"], font="system-ui, -apple-system, 'Segoe UI', sans-serif")
            .configure_view(stroke=None)
            .configure_axis(labelColor=colors["muted"], gridColor=colors["grid"], domainColor=colors["axis"],
                            tickColor=colors["axis"], labelFontSize=11, domain=False, ticks=False, labelPadding=6))


def hourly_chart(rows, metric, now, window, colors, height=HEIGHT, show_levels=False):
    """window: (start, end) of the time axis, the same for every chart so that they line up.
    show_levels: also draw where the AQI or UV category changes."""
    title, unit, _ = METRICS[metric]
    data = _prepare(rows)
    x, y, base = _x(window), _y(metric, data["value"]), alt.Chart(data)
    color = alt.Color("kind:N", legend=None, scale=alt.Scale(domain=["Observed", "Forecast"],
                                                             range=[colors["observed"], colors["forecast"]]))
    if metric == "precip":
        layers = [base.mark_bar(size=6, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(x=x, y=y, color=color)]
    else:
        layers = _marks(base, metric, x, y, color)
    if show_levels:
        layers += _level_lines(metric, data["value"], x, y, colors)
    if data["fallback"].any():
        layers.append(_fallback_dots(base, x, y, colors))

    if window[0] < now < window[1]:  # old data has no forecast to separate
        line = alt.Chart(pd.DataFrame({"at": wall_clock(pd.Series([now])), "label": ["Forecast from here"]}))
        layers.append(line.mark_rule(color=colors["muted"], strokeDash=[6, 4], strokeWidth=1.5).encode(x=x))
        layers.append(line.mark_text(align="left", dx=5, dy=-12, baseline="top", color=colors["muted"], fontSize=11).encode(
            x=x, y=alt.value(0), text="label:N"))

    layers += _hover(base, x, [alt.Tooltip("text:N", title=title), alt.Tooltip("hour:N", title="Pakistan time"),
                               alt.Tooltip("source:N", title="Type")], colors)
    return _finish(layers, height, f"{title}{f' in {unit}' if unit else ''}: observed hours, then forecast hours", colors)


COMPARED = {"Observed the day before": "observed", "Forecast": "forecast", "Observed afterwards": "afterwards"}


def comparison_chart(rows, metric, window, colors, height=TALL):
    """The same hours of the day on top of each other. One readout lists every line at that hour."""
    title = METRICS[metric][0]
    data = _prepare(rows)
    data["kind"] = rows.dropna(subset=["value"])["kind"].to_numpy()
    kinds = [k for k in COMPARED if k in set(data["kind"])]
    x, y, base = _x(window), _y(metric, data["value"]), alt.Chart(data)
    color = alt.Color("kind:N", legend=None, scale=alt.Scale(domain=kinds, range=[colors[COMPARED[k]] for k in kinds]))
    layers = _marks(base, metric, x, y, color)
    if data["fallback"].any():
        layers.append(_fallback_dots(base, x, y, colors))
    wide = data.pivot(index=["at", "hour"], columns="kind", values="text").reset_index()
    layers += _hover(alt.Chart(wide), x, [alt.Tooltip("hour:N", title="Pakistan time"),
                                          *[alt.Tooltip(f"{k}:N", title=k) for k in kinds]], colors)
    return _finish(layers, height, f"{title}: the forecast compared with {' and '.join(k.lower() for k in kinds if k != 'Forecast')}",
                   colors)


def bar_chart(rows, colors, unit="%", description="", decimals=0, limit=None):
    """Horizontal bars, largest first, one colour (a magnitude, not a category). rows: label, value.
    Each bar has its value written at its end and in the readout; the table twin is on the page.
    limit: (value, text) draws a dashed line, for example where drift starts."""
    rows = rows.dropna(subset=["value"]).assign(text=lambda r: [f"{v:.{decimals}f}{unit}" for v in r["value"]])
    if not len(rows):
        rows = pd.DataFrame({"label": [], "value": [], "text": []})
    order = list(rows.sort_values("value", ascending=False)["label"])
    y = alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=260, labelColor=colors["ink"], labelFontSize=12))
    top = max(float(rows["value"].max()) if len(rows) else 0, limit[0] if limit else 0, 0) * 1.18 or 1
    low = min(float(rows["value"].min()) if len(rows) else 0, 0) * 1.18
    x = alt.X("value:Q", title=None, scale=alt.Scale(domain=[low, top]), axis=alt.Axis(tickCount=4, format="~g"))
    base = alt.Chart(rows)
    tooltip = [alt.Tooltip("label:N", title="Input" if unit == "%" else "Metric"), alt.Tooltip("text:N", title="Value")]
    bars = base.mark_bar(color=colors["forecast"], cornerRadiusEnd=4, height={"band": 0.55}).encode(x=x, y=y, tooltip=tooltip)
    labels = base.mark_text(align="left", dx=5, color=colors["muted"], fontSize=11).encode(
        x=alt.X("value:Q", scale=alt.Scale(domain=[low, top])), y=y, text="text:N")
    layers = [alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=colors["axis"]).encode(x="z:Q"), bars, labels]
    if limit:
        line = alt.Chart(pd.DataFrame({"z": [limit[0]], "t": [limit[1]]}))
        layers += [line.mark_rule(color=colors["muted"], strokeDash=[4, 3]).encode(x=alt.X("z:Q", scale=alt.Scale(domain=[low, top]))),
                   line.mark_text(align="left", dx=4, dy=-6, baseline="bottom", color=colors["muted"], fontSize=11).encode(
                       x=alt.X("z:Q", scale=alt.Scale(domain=[low, top])), y=alt.value(0), text="t:N")]
    return _finish(layers, 34 * max(len(rows), 1) + 20 + (14 if limit else 0), description, colors)


def effect_chart(rows, colors, description=""):
    """Signed horizontal bars for an explanation (LIME): right = pushed the forecast up, left = down, largest effect on
    top. Direction is shown three ways: side of the zero line, colour (checked for colour blindness), and the signed
    number at the end of each bar. rows: label, value, text."""
    rows = rows.dropna(subset=["value"]).copy()
    if not len(rows):
        rows = pd.DataFrame({"label": [], "value": [], "text": []})
    rows["direction"] = ["Pushed up" if v > 0 else "Pushed down" for v in rows["value"]]
    order = list(rows.assign(size=rows["value"].abs()).sort_values("size", ascending=False)["label"])
    reach = max(float(rows["value"].abs().max()) if len(rows) else 0, 1e-9) * 1.25
    scale = alt.Scale(domain=[-reach, reach])
    y = alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=320, labelColor=colors["ink"], labelFontSize=12))
    x = alt.X("value:Q", title=None, scale=scale, axis=alt.Axis(tickCount=5, format="~r"))
    color = alt.Color("direction:N", legend=None, scale=alt.Scale(domain=["Pushed up", "Pushed down"],
                                                                  range=[colors["raises"], colors["lowers"]]))
    base = alt.Chart(rows)
    tooltip = [alt.Tooltip("label:N", title="Condition"), alt.Tooltip("direction:N", title="Effect"),
               alt.Tooltip("text:N", title="Weight")]
    bars = base.mark_bar(cornerRadiusEnd=4, height={"band": 0.55}).encode(x=x, y=y, color=color, tooltip=tooltip)
    right = base.transform_filter("datum.value > 0").mark_text(align="left", dx=5, color=colors["muted"], fontSize=11)
    left = base.transform_filter("datum.value <= 0").mark_text(align="right", dx=-5, color=colors["muted"], fontSize=11)
    labels = [m.encode(x=alt.X("value:Q", scale=scale), y=y, text="text:N") for m in (right, left)]
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=colors["axis"]).encode(x=alt.X("z:Q", scale=scale))
    return _finish([zero, bars, *labels], 34 * max(len(rows), 1) + 20, description, colors)
