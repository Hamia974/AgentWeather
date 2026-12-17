"""The building blocks of a page. Each function returns HTML; none loads data or forecasts.

Returning text (instead of drawing directly) keeps them testable and reusable for the pages of
Days 26 and 27. Every value that comes from data goes through html.escape.
"""
from html import escape

from dashboard import formatting as fmt
from dashboard.data import HISTORY_HOURS, OBSERVED, forecast_range
from dashboard.theme import AQI_COLORS
from src.forecast.forecast import HORIZON_HOURS
from src.utils.config import CITY

MARKS = {"error": "!", "warning": "!", "info": "i"}


def header(view):
    tone = {"demo": "fallback", "saved": "info", "live": "good"}[view.source]
    if view.mode != "replay" and view.source != "demo" and view.is_stale:
        tone = "error"
    return (f'<div class="aw-head"><div><h1>AgentWeather</h1><p>{escape(CITY)}, Pakistan · weather and air quality, '
            f'with a forecast for the next {HORIZON_HOURS} hours</p></div>'
            f'<span class="aw-badge"><span class="aw-dot" style="background:var(--aw-{tone})"></span>'
            f'{escape(view.badge)}</span></div>')


def notices(view):
    return "".join(
        f'<div class="aw-notice" role="{"alert" if n.level == "error" else "note"}" style="--tone:var(--aw-{n.level})">'
        f'<span class="mark">{MARKS[n.level]}</span><span><b>{escape(n.title)}.</b> {escape(n.text)}</span></div>'
        for n in view.notices)


def section(title, subtitle=""):
    sub = f'<p class="aw-sub">{escape(subtitle)}</p>' if subtitle else ""
    return f'<h2 class="aw-section">{escape(title)}</h2>{sub}'


def conditions_title(view):
    """(title, subtitle). 'Current' is used only for live data that is really recent."""
    if view.newest is None:
        return "Conditions", "Nothing was observed recently"
    when = f"{fmt.clock(view.newest.name)}, Pakistan time"
    if view.source == "demo":
        return "Example conditions", f"Invented values for {when}"
    title = ("Last known conditions" if view.is_stale else
             "Conditions at the chosen time" if view.mode == "replay" else "Current conditions")
    return title, f"Observed {when}"


def hours_title(view):
    """(title, subtitle) of the hourly part: without a usable forecast it does not promise one."""
    hint = "Hourly values in Pakistan time. Move over a chart to read an hour."
    if view.result.usable:
        return f"The next {HORIZON_HOURS} hours", hint
    return "The last observed hours", f"No forecast is shown. {hint}"


def source_note(view):
    if view.source == "demo":
        return "Source: invented demo numbers. No real measurement is shown on this page."
    return ("Observed values come from AQICN and OpenWeather (live hours) and from Open-Meteo and CAMS (UV, and hours "
            "recovered later). These sources measure differently, so values can jump where the source changes.")


def card(label, value, unit="", note="", tag=""):
    tag = f'<span class="aw-tag">{escape(tag)}</span>' if tag else ""
    unit = f"<small>{escape(unit)}</small>" if unit and value != fmt.NO_VALUE else ""
    return (f'<div class="aw-card"><div class="aw-label"><span>{escape(label)}</span>{tag}</div>'
            f'<div class="aw-value">{escape(value)}{unit}</div><div class="aw-note">{escape(note)}</div></div>')


def _observed(view, metric):
    return view.newest[metric] if view.newest is not None else None


def _coming(view, metric):
    """'Next 24 h: 9.0 to 18.3 °C', or why there is none."""
    found = forecast_range(view, metric)
    if found is None:
        return "No forecast available"
    low, high, _ = found
    if fmt.number(metric, low) == fmt.number(metric, high):
        return f"Next {HORIZON_HOURS} h: about {fmt.with_unit(metric, high)}"
    return f"Next {HORIZON_HOURS} h: {fmt.number(metric, low)} to {fmt.with_unit(metric, high)}"


def aqi_marker(value):
    """Position on the six-part scale in percent. Each part is one category, so they are equally wide."""
    limits = [0, 50, 100, 150, 200, 300, 500]
    value = min(max(float(value), 0), 500)
    for i in range(6):
        if value <= limits[i + 1]:
            return (i + (value - limits[i]) / (limits[i + 1] - limits[i])) / 6 * 100
    return 100.0


def aqi_panel(view):
    value = _observed(view, "aqi")
    level = fmt.aqi_level(value)
    parts = "".join(f'<i style="background:{color}" title="{escape(name)}"></i>' for name, color in AQI_COLORS.items())
    marker = f'<b style="left:{aqi_marker(value):.1f}%"></b>' if level else ""
    if level:
        status = (f'<div class="cat"><span class="aw-dot" style="background:{AQI_COLORS[level]}"></span>{escape(level)}</div>'
                  f'<div class="aw-note">{escape(fmt.AQI_ADVICE[level])}</div>')
    else:
        status = '<div class="aw-note">There is no recent air-quality observation.</div>'
    return (f'<div class="aw-card aw-hero"><div><div class="aw-label"><span>Air quality index (US AQI)</span></div>'
            f'<div class="big">{escape(fmt.number("aqi", value))}</div>{status}</div>'
            f'<div><div class="aw-scale">{parts}{marker}</div>'
            f'<div class="aw-ends"><span>0 Good</span><span>Hazardous 500</span></div>'
            f'<div class="aw-note" style="margin-top:.5rem">{escape(_coming(view, "aqi"))}</div></div></div>')


def weather_cards(view):
    """The six weather cards. 'Chance of rain' is the only one that is a forecast: it cannot be observed."""
    def simple(metric, extra=""):
        note = f"{extra}. {_coming(view, metric)}" if extra else _coming(view, metric)
        return card(fmt.METRICS[metric][0], fmt.number(metric, _observed(view, metric)), fmt.METRICS[metric][1], note)

    rain = forecast_range(view, "rain_prob")
    chance = (card("Chance of rain", fmt.number("rain_prob", rain[1]), "%",
                   f"Highest hour in the next {HORIZON_HOURS} h, at {fmt.local(rain[2]):%H:%M}", "Forecast") if rain
              else card("Chance of rain", fmt.NO_VALUE, "", "No forecast available", "Forecast"))
    direction = _observed(view, "wind_dir")
    wind_note = f"From the {fmt.compass(direction)} ({fmt.number('wind_dir', direction)}°)" if fmt.is_number(direction) \
        else "Direction not observed"
    return '<div class="aw-cards">' + "".join([
        simple("temp"), simple("humidity"), simple("wind_speed", wind_note),
        simple("precip"), chance, simple("uv_index", fmt.uv_level(_observed(view, "uv_index")) or ""),
    ]) + "</div>"


def current_conditions(view):
    return f'<div class="aw-now">{aqi_panel(view)}{weather_cards(view)}</div>'


def data_status(view):
    """Four facts about how far the numbers can be trusted."""
    result, models = view.result, view.result.metrics.values()
    used = sum(f.status == "ok" for f in models)
    age = view.observation_age
    seen = "before the time shown" if view.mode == "replay" or view.source == "demo" else "ago"
    missing = [m for m in OBSERVED if not fmt.is_number(_observed(view, m))]
    return '<div class="aw-strip">' + "".join([
        card("Last observation", fmt.clock(view.newest.name) if view.newest is not None else fmt.NO_VALUE, "",
             f"Not observed then: {fmt.titles(missing)}" if missing and view.newest is not None else "Pakistan time"),
        card("Data freshness", "No data" if age is None else "Old" if view.is_stale else "Fresh", "",
             "" if age is None else f"Observed {fmt.duration(age)} {seen}" if age >= 1 / 60
             else "Observed at the chosen time"),
        card("Coverage", f"{view.observed_hours} of {HISTORY_HOURS} h observed", "",
             f"Forecast: {result.future_hours} of the next {HORIZON_HOURS} h"),
        card("Forecast models", f"{used} of {len(models)} {'in use' if result.usable else 'ready'}", "",
             "No forecast is shown" if not result.usable else "All forecasts come from trained models"
             if used == len(models) else "The others use a simple rule or have no value"),
    ]) + "</div>"


def chart_legend(colors, kinds, has_fallback):
    """Only what the charts really contain."""
    items = [(colors[k.lower()], k) for k in ("Observed", "Forecast") if k in kinds]
    html = "".join(f'<span><i class="aw-key" style="background:{c}"></i>{t}</span>' for c, t in items)
    if has_fallback:
        html += f'<span><i class="aw-dot" style="background:{colors["fallback"]}"></i>Fallback hour: same as the day before</span>'
    return f'<div class="aw-legend">{html}</div>'


def chart_title(view, metric):
    title, unit, _ = fmt.METRICS[metric]
    unit = f" ({unit})" if unit and unit != "°" and unit not in title else ""
    made_by = fmt.model_name(view.result.metrics[metric]) if view.result.usable else ""
    return (f'<div class="aw-chart-title"><span>{escape(title + unit)}</span>'
            f'<small>{escape(made_by)}</small></div>')
