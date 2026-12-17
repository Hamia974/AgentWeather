"""Calculations for the Forecast page (Day 26). Pure functions on a View: no Streamlit, no forecasting.

Two rules keep the comparisons fair:
  * forecast against the day before: a forecast for hour t is made from the observation of t - 24 h, so both
    values of a pair always come from the same source;
  * forecast against what was observed afterwards (replay only): an hour counts only when the AQI source at t and
    at t - 24 h is the same. A station reading and a CAMS estimate can differ by 100 points at the same hour.
"""
import numpy as np
import pandas as pd

from dashboard import formatting as fmt
from dashboard.data import forecast_table
from src.features.targets import RAIN_THRESHOLD_MM
from src.forecast.forecast import HORIZON_HOURS

DAY = pd.Timedelta(hours=HORIZON_HOURS)


def difference(metric, value, reference):
    """value - reference. Wind direction: the shortest way around the compass (-180 to 180)."""
    gap = value - reference
    return (gap + 180) % 360 - 180 if metric == "wind_dir" else gap


def hours(view, metric, ahead=HORIZON_HOURS):
    """The forecast of one metric, one row per hour (index: UTC). Stored units, NaN where there is no value.
    Columns: forecast, fallback, day_before (observed), change, afterwards (observed, replay only), comparable."""
    table = forecast_table(view.result)
    columns = ["forecast", "fallback", "day_before", "change", "afterwards", "comparable"]
    if metric not in table.columns:
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], tz="UTC"))
    table = table[table.index <= view.now + pd.Timedelta(hours=ahead)]
    out = pd.DataFrame({"forecast": table[metric].astype(float), "fallback": table[f"{metric}_fallback"].astype(bool)})
    out["day_before"] = _at(view.observed, metric, out.index - DAY)
    out["change"] = difference(metric, out["forecast"], out["day_before"])
    out["afterwards"] = _at(view.outcome, metric, out.index)
    out["comparable"] = same_source(view, metric, out.index)
    return out


def _at(observed, metric, times):
    return observed[metric].reindex(times).to_numpy(float) if metric in observed.columns else np.nan


def same_source(view, metric, times):
    """Is the source at each hour the same as 24 hours earlier? Only AQI has sources that differ this much."""
    if metric != "aqi" or view.station.empty:
        return np.ones(len(times), dtype=bool)
    then, before = view.station.reindex(times), view.station.reindex(times - DAY)
    return (then.notna().to_numpy() & (then.to_numpy() == before.to_numpy()))


def aqi_sources(view, past):
    """{'station': hours, 'model': hours} among the observed AQI hours of the chart, or {} when unknown."""
    start, _ = view.period(past)
    seen = view.observed.loc[view.observed.index > start, "aqi"].dropna().index
    known = view.station.reindex(seen).dropna().astype(bool) if len(view.station) else view.station
    return {"station": int(known.sum()), "model": int((~known).sum())} if len(known) else {}


def prevailing(degrees):
    """Mean wind direction in degrees. Angles are averaged as arrows: 350° and 10° give north, not south."""
    rad = np.deg2rad(pd.Series(degrees, dtype=float).dropna())
    if rad.empty or np.hypot(np.sin(rad).mean(), np.cos(rad).mean()) < 1e-6:
        return None
    return float(np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360)


def figures(view, metric, ahead=HORIZON_HOURS):
    """The key figures of the chosen period: [(label, value, note)]."""
    table = hours(view, metric, ahead)
    values = table["forecast"].dropna()
    if values.empty:
        return []
    first = ("Next hour" if values.index[0] - view.now <= pd.Timedelta(hours=1) else "First forecast hour",
             fmt.with_unit(metric, values.iloc[0]), fmt.hour(values.index[0]))
    high, low = values.idxmax(), values.idxmin()
    if metric == "wind_dir":
        mean = prevailing(values)
        return [first, ("Mostly from", "Changing" if mean is None else fmt.compass(mean).capitalize(),
                        f"Average direction over {len(values)} hours")]
    if metric == "rain_prob":
        likely = int((values >= 0.5).sum())
        return [first, ("Highest chance", fmt.with_unit(metric, values[high]), fmt.hour(high)),
                ("Hours with rain likely", f"{likely} of {len(values)}", "A chance of 50% or more")]
    if metric == "precip":
        return [first, ("Wettest hour", fmt.with_unit(metric, values[high]), fmt.hour(high)),
                ("Expected in total", f"{values.sum():.1f} mm", f"Sum of {len(values)} hours")]
    return [first, ("Highest", fmt.with_unit(metric, values[high]), fmt.hour(high)),
            ("Lowest", fmt.with_unit(metric, values[low]), fmt.hour(low))]


WORDS = {"aqi": ("higher (more polluted)", "lower (cleaner)"), "temp": ("warmer", "cooler"), "humidity": ("more humid", "drier"),
         "precip": ("wetter", "drier"), "uv_index": ("higher", "lower"), "wind_speed": ("windier", "calmer")}


def change_sentence(view, metric, ahead=HORIZON_HOURS):
    """'On average 1.2 °C warmer than the same hours the day before (24 hours compared).' or why not."""
    if metric == "rain_prob":
        return "Chance of rain cannot be observed, so there is no day before to compare with. See Precipitation."
    table = hours(view, metric, ahead).dropna(subset=["change"])
    if table.empty:
        return "There are no observations of the day before to compare with."
    if table["fallback"].all():
        return "The forecast is a fallback, so it repeats the day before."
    compared = f"({len(table)} hour{'s' if len(table) != 1 else ''} compared)"
    if metric == "wind_dir":
        return f"On average {fmt.amount(metric, table['change'].abs().mean())} away from the direction of the day before {compared}."
    mean = float(table["change"].mean())
    if float(fmt.number(metric, abs(mean))) == 0:
        return f"On average about the same as the day before {compared}."
    return (f"On average {fmt.amount(metric, mean)} {WORDS[metric][0 if mean > 0 else 1]} than the same hours "
            f"the day before {compared}.")


def outcome_sentence(view, metric, ahead=HORIZON_HOURS):
    """Replay: how this one forecast turned out. Real observations only. None when there is nothing to say."""
    if view.mode != "replay" or view.source != "saved" or not view.result.usable:
        return None
    if metric == "rain_prob":
        rain = _at(view.outcome, "precip", hours(view, metric, ahead).index)
        rain = rain[np.isfinite(rain)]
        if not len(rain):
            return "Nothing was observed afterwards yet. Choose an earlier day to see how a forecast turned out."
        return f"Afterwards, it rained in {int((rain > RAIN_THRESHOLD_MM).sum())} of {len(rain)} observed hours."
    table = hours(view, metric, ahead).dropna(subset=["forecast", "afterwards", "day_before"])
    if table.empty:
        return "Nothing was observed afterwards yet. Choose an earlier day to see how a forecast turned out."
    fair = table[table["comparable"]]
    skipped = len(table) - len(fair)
    if fair.empty:
        return "The air-quality source changed in these hours, so the forecast cannot be checked fairly."
    error = difference(metric, fair["forecast"], fair["afterwards"]).abs().mean()
    simple = difference(metric, fair["day_before"], fair["afterwards"]).abs().mean()
    text = (f"How it turned out: on average {fmt.amount(metric, error)} off. Repeating the day before would have been "
            f"{fmt.amount(metric, simple)} off ({len(fair)} hours compared).")
    return text + (f" {skipped} hours are left out because the air-quality source changed." if skipped else "")


def level_hours(view, metric, ahead=HORIZON_HOURS):
    """Hours per category in the period: [(category, hours, advice)] in the order of the scale, only those that occur."""
    values = hours(view, metric, ahead)["forecast"].dropna()
    names = [fmt.level_name(metric, v) for v in values] if fmt.levels(metric) else []
    return [(name, names.count(name), advice) for _, name, advice in fmt.levels(metric) if name in names]


def rain_summary(view, ahead=HORIZON_HOURS):
    """One sentence that joins the chance and the amount."""
    chance = hours(view, "rain_prob", ahead)["forecast"].dropna()
    rain = hours(view, "precip", ahead)["forecast"].dropna()
    if chance.empty:
        return "There is no rain forecast."
    top = chance.idxmax()
    text = (f"Rain is {fmt.rain_word(chance[top])} in any single hour: the highest chance is "
            f"{fmt.with_unit('rain_prob', chance[top])}, at {fmt.hour(top)}.")
    if len(rain):
        text += f" The expected amount is {rain.sum():.1f} mm over {len(rain)} hours."
    return text


def hour_options(view):
    return list(forecast_table(view.result).index)


def one_hour(view, when):
    """All metrics at one forecast hour: [(metric, value, day before, is fallback)]."""
    rows = []
    for metric in fmt.METRICS:
        table = hours(view, metric)
        if when in table.index:
            row = table.loc[when]
            rows.append((metric, row["forecast"], row["day_before"], bool(row["fallback"])))
    return rows


def values_table(view, metric, ahead=HORIZON_HOURS):
    """The hourly numbers of one metric as text."""
    table = hours(view, metric, ahead)
    out = pd.DataFrame({"Hour (Pakistan)": [fmt.clock(t) for t in table.index],
                        "Forecast": [fmt.with_unit(metric, v) for v in table["forecast"]],
                        "Made by": ["Fallback" if f else "Model" for f in table["fallback"]]})
    if metric != "rain_prob":
        out["Observed the day before"] = [fmt.with_unit(metric, v) for v in table["day_before"]]
    if table["afterwards"].notna().any():
        out["Observed afterwards"] = [fmt.with_unit(metric, v) for v in table["afterwards"]]
    for label, _, _ in fmt.levels(metric)[:1]:
        out["Category"] = [fmt.level_name(metric, v) or fmt.NO_VALUE for v in table["forecast"]]
    return out


def comparison_rows(view, metric, ahead=HORIZON_HOURS):
    """Long table for the comparison chart: time, value (display unit), kind, fallback, text."""
    table = hours(view, metric, ahead)
    parts = [pd.DataFrame({"time": table.index, "raw": table[column].to_numpy(float), "kind": kind,
                           "fallback": table["fallback"].to_numpy(bool) & (column == "forecast")})
             for column, kind in (("day_before", "Observed the day before"), ("forecast", "Forecast"),
                                  ("afterwards", "Observed afterwards")) if table[column].notna().any()]
    if not parts:
        return pd.DataFrame(columns=["time", "value", "kind", "fallback", "text"])
    rows = pd.concat(parts, ignore_index=True)
    rows["text"] = [fmt.with_unit(metric, v) for v in rows["raw"]]
    rows["value"] = pd.array([fmt.display_value(metric, v) for v in rows["raw"]], dtype=float)
    return rows.drop(columns="raw")


def model_facts(view, metric, ahead=HORIZON_HOURS):
    """What is known about the model of one metric. Errors come from the model file; None when it has none."""
    status = view.result.models.get(metric, {})
    scores, table = status.get("evaluation") or {}, hours(view, metric, ahead)
    rmse, naive = scores.get("rmse"), scores.get("naive_rmse")
    given = table["forecast"].notna()
    return {
        "from_model": int((given & ~table["fallback"].astype(bool)).sum()), "hours": int(given.sum()),
        "trained_at": status.get("trained_at"), "train_range": scores.get("train_range"), "val_range": scores.get("val_range"),
        "mae": scores.get("mae"), "better_by": (1 - rmse / naive) * 100 if rmse is not None and naive else None,
        "model_type": status.get("model_type"), "version": status.get("version"), "inputs": status.get("n_features"),
    }
