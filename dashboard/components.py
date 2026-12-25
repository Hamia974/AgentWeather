"""The building blocks of a page. Each function returns HTML; none loads data or forecasts.

Returning text (instead of drawing directly) keeps them testable and reusable on every page. Every value that comes from data goes through html.escape.
"""
from html import escape

from dashboard import formatting as fmt
from dashboard.charts import COMPARED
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


def notice(level, title, text):
    """One notice box: level error | warning | info. Used for view.notices and by pages with their own messages."""
    return (f'<div class="aw-notice" role="{"alert" if level == "error" else "note"}" style="--tone:var(--aw-{level})">'
            f'<span class="mark">{MARKS[level]}</span><span><b>{escape(title)}.</b> {escape(text)}</span></div>')


def notices(view):
    return "".join(notice(n.level, n.title, n.text) for n in view.notices)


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
    roles = {"Observed": "observed", **COMPARED}
    items = [(colors[role], k) for k, role in roles.items() if k in kinds]
    html = "".join(f'<span><i class="aw-key" style="background:{c}"></i>{t}</span>' for c, t in items)
    if has_fallback:
        html += f'<span><i class="aw-dot" style="background:{colors["fallback"]}"></i>Fallback hour: same as the day before</span>'
    return f'<div class="aw-legend">{html}</div>'


def chart_title(view, metric):
    made_by = fmt.model_name(view.result.metrics[metric]) if view.result.usable else ""
    return (f'<div class="aw-chart-title"><span>{escape(fmt.heading(metric).replace(" (°)", ""))}</span>'
            f'<small>{escape(made_by)}</small></div>')


# ---------- the Forecast page (Day 26) ----------
def status_line(view):
    """Freshness, coverage and forecast time in one line."""
    age, result = view.observation_age, view.result
    seen = "before the time shown" if view.mode == "replay" or view.source == "demo" else "ago"
    facts = ["No observation" if age is None else
             f"Last observation {fmt.clock(view.newest.name)}" + (f" ({fmt.duration(age)} {seen})" if age >= 1 / 60 else ""),
             "Data is old" if view.is_stale else "Data is fresh",
             f"Forecast covers {result.future_hours} of the next {HORIZON_HOURS} hours" if result.usable else "No forecast is shown"]
    tone = "error" if view.is_stale else "good" if result.usable else "warning"
    return (f'<div class="aw-line"><span class="aw-dot" style="background:var(--aw-{tone})"></span>'
            f'<span>{escape(" · ".join(facts))}</span></div>')


def metric_intro(view, metric, facts):
    """Name, meaning, and who makes the forecast."""
    f = view.result.metrics[metric]
    if not view.result.usable:
        badge, tone = "No forecast shown", "warning"
    elif f.status == "ok" and facts["from_model"] == facts["hours"]:
        badge, tone = f"Model forecast: {fmt.model_name(f)}", "forecast"
    elif facts["from_model"]:
        badge, tone = f"Model for {facts['from_model']} of {facts['hours']} hours, fallback for the rest", "fallback"
    else:
        badge, tone = ("Fallback, not a model forecast", "fallback") if facts["hours"] else ("No forecast", "warning")
    return (f'<div class="aw-head"><div><h2 class="aw-section">{escape(fmt.METRICS[metric][0])}</h2>'
            f'<p class="aw-sub">{escape(fmt.DESCRIPTIONS[metric])}</p></div>'
            f'<span class="aw-badge"><span class="aw-dot" style="background:var(--aw-{tone})"></span>{escape(badge)}</span></div>')


def figure_cards(figures):
    return '<div class="aw-strip">' + "".join(card(label, value, "", note) for label, value, note in figures) + "</div>"


def note(text):
    return f'<p class="aw-text">{escape(text)}</p>'


def plain_chart_title(title, small=""):
    """A chart title without a view (past forecasts, explanations)."""
    return (f'<div class="aw-chart-title"><span>{escape(title)}</span>'
            f'<small>{escape(small)}</small></div>')


def effect_legend(colors):
    """The two colours of an explanation chart, always with words: bars also point left or right."""
    return (f'<div class="aw-legend"><span><i class="aw-key" style="background:{colors["raises"]}"></i>'
            f'Pushed the forecast up (bar to the right)</span><span><i class="aw-key" style="background:{colors["lowers"]}">'
            f'</i>Pushed the forecast down (bar to the left)</span></div>')


def level_list(metric, found, total):
    """Which categories the forecast reaches, for how many hours, and what to do."""
    colors = AQI_COLORS if metric == "aqi" else {}
    rows = "".join(
        '<div class="aw-level"><span class="name">'
        + (f'<span class="aw-dot" style="background:{colors[name]}"></span>' if name in colors else "")
        + f'{escape(name)}</span><span class="count">{count} of {total} h</span><span class="aw-note">{escape(advice)}</span></div>'
        for name, count, advice in found)
    return f'<div class="aw-card">{rows}</div>'


def hour_cards(rows):
    """All metrics at one hour. rows: explore.one_hour()."""
    cards = []
    for metric, value, before, fallback in rows:
        text = "Cannot be observed" if metric == "rain_prob" else f"Day before: {fmt.with_unit(metric, before)}"
        level = fmt.level_name(metric, value) if fmt.levels(metric) else None
        shown = fmt.with_unit(metric, value)
        if metric == "wind_dir" and fmt.is_number(value):  # the name of the direction is too long for the large text
            shown, level = f"{fmt.number(metric, value)}°", f"From the {fmt.compass(value)}"
        cards.append(card(fmt.METRICS[metric][0], shown, "", f"{level}. {text}" if level else text,
                          "Fallback" if fallback else ""))
    return f'<div class="aw-cards four">{"".join(cards)}</div>'


def model_panel(metric, forecast, facts):
    """Who makes the forecast and how well the model did in its own validation. No number is calculated for this
    page: they were stored with the model when it was registered."""
    name = str(facts["model_type"]).replace("_", " ").capitalize() if facts["model_type"] else fmt.NO_VALUE
    period = [fmt.day(t) for t in str(facts["train_range"] or "").split(" to ")]
    tested = [fmt.day(t) for t in str(facts["val_range"] or "").split(" to ")]
    error = fmt.amount(metric, facts["mae"])
    better = facts["better_by"]
    cards = [
        card("Model", name + (f" v{facts['version']}" if facts["version"] is not None else ""), "",
             f"Uses {facts['inputs']} input values per hour" if facts["inputs"] else "No model is loaded"),
        card("Trained", fmt.day(facts["trained_at"]), "",
             f"On data from {period[0]} to {period[1]}" if len(period) == 2 else "Training period not recorded"),
        card("Average error", error, "",
             f"24 h ahead, tested on {tested[0]} to {tested[1]}" if len(tested) == 2 and error != fmt.NO_VALUE else "Not recorded"),
        card("Against the simple rule", fmt.NO_VALUE if better is None else f"{abs(better):.0f}% {'smaller' if better >= 0 else 'larger'} error",
             "", "Not recorded" if better is None else "Root mean square error; the rule is “same as the day before”"),
    ]
    reason = ""
    if forecast.status != "ok":
        reason = note(f"The newest forecast does not come from this model, because {fmt.REASONS.get(forecast.reason, 'of a problem')}.")
    return f'{reason}<div class="aw-strip">{"".join(cards)}</div>'


# ---------- the Monitoring page (Day 27) ----------
def chip(state, words=None):
    """A state as a word with a coloured dot. The word carries the meaning; the colour repeats it."""
    from dashboard.monitor import STATES

    word, tone = STATES.get(state, STATES["unknown"])
    return (f'<span class="aw-chip"><span class="aw-dot" style="background:var(--aw-{tone})"></span>'
            f'{escape(words or word)}</span>')


def step_list(steps):
    """The graph's steps in execution order. steps: monitor.steps()."""
    rows = "".join(f'<li><span class="n">{i}</span><span class="what">{escape(title)}</span>{chip(state)}'
                   f'<span class="aw-note">{escape(text)}</span></li>' for i, (_, title, state, text) in enumerate(steps, 1))
    return f'<ol class="aw-steps">{rows}</ol>'


def entry_list(entries):
    """[(time, state, text)] as a list, newest first."""
    rows = "".join(f'<li><span class="when">{escape(fmt.clock(t))}</span>{chip(state)}<span class="aw-note">{escape(text)}</span></li>'
                   for t, state, text in entries)
    return f'<ul class="aw-entries">{rows}</ul>'


def check_list(checks):
    """Retraining checks: [(title, ok, required, detail)]."""
    rows = "".join(
        f'<li>{chip("done" if ok else "failed" if required else "warning", "Passed" if ok else "Not met" if required else "Advisory")}'
        f'<span class="what">{escape(title)}</span><span class="aw-note">{escape(detail)}</span></li>'
        for title, ok, required, detail in checks)
    return f'<ul class="aw-checks">{rows}</ul>'


def alert_cards(frame):
    """Published alerts that are still ahead. frame: monitor.active_alerts()."""
    cards = []
    for _, a in frame.iterrows():
        level = str(a.get("level_name") or "").capitalize()
        rule = str(a.get("rule_id") or "").upper() if a.get("rule_id") == "aqi" else str(a.get("rule_id") or "").capitalize()
        cards.append(card(f"{rule} {level}".strip(), str(a.get("value_text") or fmt.NO_VALUE), "",
                          f"Expected around {fmt.clock(a['target_time'])}. {a.get('general') or ''}",
                          "LLM text" if a.get("text_source") == "llm" else "Template text"))
    return '<div class="aw-cards">' + "".join(cards) + "</div>"


def report_card(report):
    source = "written by the LLM" if report.get("text_source") == "llm" else "written from a template"
    body = "".join(f"<p>{escape(p)}</p>" for p in str(report.get("body") or "").split("\n\n") if p.strip())
    return (f'<div class="aw-card aw-report"><div class="aw-label"><span>{escape(fmt.clock(report["timestamp"]))}, '
            f'{escape(source)}</span></div><h3>{escape(str(report.get("headline") or ""))}</h3>{body}</div>')
