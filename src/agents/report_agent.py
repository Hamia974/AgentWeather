"""Weather Report Agent: one short news-style report from the forecast and the alerts.

The LLM writes the report from a list of facts. The report is rejected (and a deterministic
template is used instead) if it is not valid JSON, has a wrong length, contains numbers that
are not in the facts, or forgets to mention an active alert. A report is ALWAYS produced.

When it should run: once a day (first run after 06:00 Pakistan time) and after a NEW alert.

Run:  python -m src.agents.report_agent --dry-run --no-llm
      python -m src.agents.report_agent --dry-run
      python -m src.agents.report_agent --trigger auto      (the scheduled mode: saves to Hopsworks)
"""
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.agents.alert_agent import ALWAYS_ALLOWED_NUMBERS, numbers_in
from src.agents.alert_rules import COMPOUND_RULES, LOCAL_TZ, SINGLE_RULES, aqi_category, compass, local_time
from src.agents.llm import call_llm, parse_json
from src.agents.logs import AgentLogger

LABELS = {rule["id"]: rule["label"] for rule in SINGLE_RULES + COMPOUND_RULES}
FAMILY_WORDS = {  # the report must mention each active alert using one of these words
    "aqi": ["air", "aqi", "smog", "pollut"], "heat": ["heat", "hot"], "cold": ["cold", "chill", "freez"],
    "uv": ["uv", "sun"], "wind": ["wind"], "rain": ["rain", "shower"], "fog": ["fog", "visib"],
    "humid_heat": ["humid", "hot"],
}
MIN_WORDS, MAX_WORDS = 60, 260
DAILY_HOUR = 6  # the daily report is written by the first run after 06:00 Pakistan time

SYSTEM_PROMPT = (
    "You are a weather news writer for a news site in Lahore, Pakistan. Write in a neutral, clear, "
    "third-person style. Use ONLY the facts you are given. Quote numbers and times exactly as written; "
    "do not calculate, round or add any number. Reply with JSON only, no other text."
)


# ---------- facts ----------
def summarize_curve(curve):
    """Min, max and time of the extremes for each metric over the next 24 hours."""
    wide = curve.pivot_table(index="target_time", columns="metric", values="forecast_value").sort_index()
    summary = {}
    for metric in ("temp", "humidity", "aqi", "uv_index", "wind_speed", "precip", "rain_prob"):
        if metric in wide and wide[metric].notna().any():
            s = wide[metric].dropna()
            summary[metric] = {"min": float(s.min()), "max": float(s.max()),
                               "max_time": local_time(s.idxmax()), "min_time": local_time(s.idxmin())}
    if "wind_dir" in wide and wide["wind_dir"].notna().any():
        rad = np.deg2rad(wide["wind_dir"].dropna())
        mean_angle = np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360
        summary["wind_dir"] = {"prevailing": compass(mean_angle)}
    return summary


def build_facts(summary, alerts, current, origin, coverage=None):
    s, lines = summary, [f"Issued: {local_time(origin)} Pakistan time."]
    if current and all(pd.notna(current.get(k)) for k in ("temp", "humidity", "aqi", "wind_speed")):
        when = f" (latest data, {local_time(current['observed_at'])} Pakistan time)" if current.get("observed_at") is not None else ""
        lines.append(f"Now{when}: {current['temp']:.1f} °C, humidity {current['humidity']:.0f}%, "
                     f"AQI {current['aqi']:.0f}, wind {current['wind_speed']:.1f} m/s.")
    if coverage is not None and coverage < 24:
        lines.append(f"The forecast covers {coverage} of the next 24 hours (some hours are missing).")
    if "temp" in s:
        lines.append(f"Temperature: {s['temp']['min']:.1f} °C to {s['temp']['max']:.1f} °C "
                     f"(warmest around {s['temp']['max_time']}, coolest around {s['temp']['min_time']}).")
    if "humidity" in s:
        lines.append(f"Humidity: {s['humidity']['min']:.0f}% to {s['humidity']['max']:.0f}%.")
    if "aqi" in s:
        lines.append(f"Air quality: AQI {s['aqi']['min']:.0f} to {s['aqi']['max']:.0f}, peaking around "
                     f"{s['aqi']['max_time']} (peak category: {aqi_category(s['aqi']['max'])}).")
    if "uv_index" in s:
        lines.append(f"UV index: peaks at {s['uv_index']['max']:.1f} around {s['uv_index']['max_time']}.")
    if "wind_speed" in s:
        direction = f", mostly from the {s['wind_dir']['prevailing']}" if "wind_dir" in s else ""
        lines.append(f"Wind: up to {s['wind_speed']['max']:.1f} m/s around {s['wind_speed']['max_time']}{direction}.")
    if "rain_prob" in s:
        rainfall = f"; highest rainfall {s['precip']['max']:.1f} mm/h" if "precip" in s else ""
        lines.append(f"Rain: highest chance {s['rain_prob']['max'] * 100:.0f}% around {s['rain_prob']['max_time']}{rainfall}.")
    for a in sorted(alerts, key=lambda a: -a["level"]):
        lines.append(f"ALERT ({a['level_name']}): {LABELS[a['rule_id']]}: expected {a['value_text']} "
                     f"around {local_time(a['target_time'])} Pakistan time.")
    return lines


def build_prompt(facts):
    return (
        "Write a news-style weather report for Lahore for the next 24 hours from these facts. "
        'Reply as JSON: {"headline": "...", "body": "..."}. '
        "Headline: one line, under 15 words, leading with the most serious alert if there is one. "
        "Body: about 120 to 170 words in three short paragraphs separated by a blank line "
        "(conditions; air quality and UV; wind, rain and advice). If there are alerts, mention each one "
        "and what people should do. No emojis.\n\nFacts:\n" + "\n".join(f"- {line}" for line in facts)
    )


def validate_report(data, facts_text, alerts):
    """Returns (ok, reason)."""
    headline, body = data.get("headline"), data.get("body")
    if not isinstance(headline, str) or not isinstance(body, str) or not headline.strip() or not body.strip():
        return False, "missing headline or body"
    if len(headline) > 140:
        return False, "headline too long"
    words = len(body.split())
    if not MIN_WORDS <= words <= MAX_WORDS:
        return False, f"body has {words} words (allowed {MIN_WORDS}-{MAX_WORDS})"
    extra = numbers_in(headline + " " + body) - numbers_in(facts_text) - ALWAYS_ALLOWED_NUMBERS
    if extra:
        return False, f"numbers not in the facts: {sorted(extra)}"
    text = (headline + " " + body).lower()
    for a in alerts:
        if not any(word in text for word in FAMILY_WORDS[a["family"]]):
            return False, f"the {a['rule_id']} alert is not mentioned"
    return True, ""


# ---------- fallback ----------
def template_report(summary, alerts):
    s = summary
    ranked = sorted(alerts, key=lambda a: -a["level"])
    if ranked:
        top = ranked[0]
        headline = (f"{LABELS[top['rule_id']]} {top['level_name']} for Lahore: {top['value_text']} "
                    f"expected around {local_time(top['target_time'])}")
    else:
        temps = f"{s['temp']['min']:.0f} to {s['temp']['max']:.0f} °C and " if "temp" in s else ""
        rainy = s.get("rain_prob", {}).get("max", 0) >= 0.5
        headline = f"Lahore weather: {temps}{'rain likely' if rainy else 'mostly dry'}"

    first, second, third = [], [], []
    if "temp" in s:
        first.append(f"Temperatures in Lahore are expected to range from {s['temp']['min']:.1f} °C to "
                     f"{s['temp']['max']:.1f} °C over the next 24 hours, warmest around {s['temp']['max_time']}.")
    if "humidity" in s:
        first.append(f"Humidity will vary between {s['humidity']['min']:.0f}% and {s['humidity']['max']:.0f}%.")
    if "aqi" in s:
        second.append(f"Air quality is forecast to peak at AQI {s['aqi']['max']:.0f} ({aqi_category(s['aqi']['max'])}) "
                      f"around {s['aqi']['max_time']}.")
    if "uv_index" in s:
        second.append(f"The UV index is expected to reach {s['uv_index']['max']:.1f} around {s['uv_index']['max_time']}.")
    if "wind_speed" in s:
        direction = f" from the {s['wind_dir']['prevailing']}" if "wind_dir" in s else ""
        third.append(f"Winds of up to {s['wind_speed']['max']:.1f} m/s are expected{direction}.")
    if "rain_prob" in s:
        third.append(f"The highest chance of rain is {s['rain_prob']['max'] * 100:.0f}%.")
    paragraphs = [" ".join(p) for p in (first, second, third) if p]
    if ranked:
        paragraphs.append("Alerts in effect: " + " ".join(a["general"] for a in ranked))
    paragraphs.append("Residents are advised to follow official guidance and check for updates.")
    return headline, "\n\n".join(paragraphs)


# ---------- the agent ----------
def run_report_agent(curve, alerts, current, logger, use_llm=True, trigger="daily", coverage=None):
    origin = curve["origin_time"].max()
    summary = summarize_curve(curve)
    facts = build_facts(summary, alerts, current, origin, coverage)
    headline = body = None
    source = "template"

    if use_llm:
        result = call_llm("report_agent", SYSTEM_PROMPT, build_prompt(facts), logger, max_tokens=2500)
        if not result.ok:
            logger.log_decision("report_agent", "llm_failed_use_template", {"status": result.status, "error": result.error})
        else:
            try:
                data = parse_json(result.text)
                ok, reason = validate_report(data, "\n".join(facts), alerts)
            except Exception as error:
                ok, reason = False, f"invalid JSON: {error}"
            if ok:
                headline = " ".join(data["headline"].split())
                body = "\n\n".join(" ".join(p.split()) for p in data["body"].split("\n\n") if p.strip())
                source = "llm"
            else:
                logger.log_decision("report_agent", "llm_report_rejected_use_template", {"reason": reason})

    if headline is None:
        headline, body = template_report(summary, alerts)

    origin_key = int(origin.timestamp() // 3600)
    report = {
        "report_id": f"{origin_key}_{trigger}", "timestamp": origin, "headline": headline, "body": body,
        "text_source": source, "trigger": trigger, "alert_count": len(alerts),
        "run_id": logger.run_id, "created_at": pd.Timestamp.now(tz="UTC"),
    }
    logger.log_decision("report_agent", "report_written", {"trigger": trigger, "text_source": source, "alerts": len(alerts)})
    return report


def report_needed(now, last_report_time, new_alerts):
    """(should_run, trigger). Runs after a new alert, or once per Pakistan day after 06:00."""
    if new_alerts:
        return True, "new_alert"
    local_now = pd.Timestamp(now).tz_convert(LOCAL_TZ)
    if local_now.hour < DAILY_HOUR:
        return False, ""
    if last_report_time is None:
        return True, "daily"
    return pd.Timestamp(last_report_time).tz_convert(LOCAL_TZ).date() < local_now.date(), "daily"


def read_last_report_time():
    try:
        from src.agents.storage import read_fg

        df = read_fg("weather_reports")
        return df["timestamp"].max() if len(df) else None
    except Exception as error:
        print(f"[WARNING] Could not read earlier reports ({error}). Assuming none.")
        return None


def save_report(report):
    from src.agents.storage import write_fg

    write_fg("weather_reports", pd.DataFrame([report]), ["report_id"], "News-style weather reports")


def main(local=False, offline=False, dry_run=False, no_llm=False, trigger="manual"):
    from src.agents.alert_agent import read_previous_levels, run_alert_agent
    from src.agents.alert_agent import curve_usable
    from src.forecast.forecast import current_conditions, future_curve, load_champions
    from src.training.data import load_features_any, prepare_features
    from src.training.registry import get_registry

    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%d%H%M")
    features = prepare_features(load_features_any(offline))
    newest = features.index.max()
    logger = AgentLogger(run_id)

    curve, status = future_curve(features, load_champions(get_registry(local)), now=now, run_id=run_id)
    if not curve_usable(status, logger, "report_agent"):  # stale data or too few future hours
        logger.flush(upload=not dry_run)
        return

    previous = None if dry_run else read_previous_levels(newest)
    alerts = run_alert_agent(curve, logger, use_llm=not no_llm, previous_levels=previous)

    if trigger == "auto":
        should_run, trigger = report_needed(now, read_last_report_time(), alerts["new_alerts"])
        if not should_run:
            print("[OK] No report needed now (already written today, no new alert).")
            logger.log_decision("report_agent", "no_report_needed", {})
            logger.flush(upload=not dry_run)
            return
    current = current_conditions(features, now)  # None if no recent non-imputed observation
    report = run_report_agent(curve, alerts["alerts"], current, logger, use_llm=not no_llm,
                              trigger=trigger, coverage=status["future_hours"])

    print(f"\n[{report['text_source'].upper()} | trigger: {report['trigger']}]\n\n{report['headline']}\n\n{report['body']}\n")
    if not dry_run:
        save_report(report)
    print(f"[OK] Logged: {logger.flush(upload=not dry_run)}" + (" (dry run: not uploaded)" if dry_run else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--trigger", default="manual", choices=["manual", "daily", "new_alert", "auto"])
    args = parser.parse_args()
    main(args.local, args.offline, args.dry_run, args.no_llm, args.trigger)