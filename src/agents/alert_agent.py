"""Alert Agent: fixed rules decide the hazards; the LLM only helps with the wording.

For every triggered hazard it produces messages for the general public, sensitive groups
and outdoor workers. If the LLM fails or its text is rejected, deterministic templates
are used, so an alert is ALWAYS produced. Every decision and LLM call is logged.

Run:  python -m src.agents.alert_agent --dry-run            (print only)
      python -m src.agents.alert_agent --dry-run --no-llm   (templates only)
      python -m src.agents.alert_agent                      (save alerts and logs to Hopsworks)
"""
import argparse
import json
import re
from datetime import datetime, timezone

import pandas as pd

from src.agents.alert_rules import evaluate_rules, render_template
from src.agents.llm import call_llm, parse_json
from src.agents.logs import AgentLogger

AUDIENCES = ("general", "sensitive", "workers")
MAX_CHARS = 400
ALWAYS_ALLOWED_NUMBERS = {24.0}
KNOWN_TERMS = re.compile(r"KN95|N95|PM2\.5|PM10", re.IGNORECASE)

SYSTEM_PROMPT = (
    "You write short public-safety weather alerts for Lahore, Pakistan. Use plain, calm English. "
    "Use ONLY the facts you are given. Do not add any number, place, time or medical claim that is "
    "not in the facts. Reply with JSON only, no other text."
)


def numbers_in(text):
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", KNOWN_TERMS.sub(" ", text))}


def build_prompt(hazards):
    facts = [{"rule_id": h["rule_id"], "level": h["level_name"], "fact": h["fact"]} for h in hazards]
    return (
        "For each hazard below write three messages: "
        '"general" (general public), "sensitive" (children, older adults, pregnant women, people with heart '
        'or lung conditions) and "workers" (outdoor workers). Each message is 1 or 2 short sentences '
        "(maximum 35 words) with practical advice. Mention the expected value and time in the general message. "
        'Reply as JSON: {"alerts": [{"rule_id": "...", "general": "...", "sensitive": "...", "workers": "..."}]}\n\n'
        "Hazards:\n" + json.dumps(facts, indent=1)
    )


def validate_entry(entry, hazard):
    """Returns (ok, reason). Rejects missing text, very long text and invented numbers."""
    allowed = numbers_in(hazard["fact"]) | ALWAYS_ALLOWED_NUMBERS
    for audience in AUDIENCES:
        text = entry.get(audience)
        if not isinstance(text, str) or not text.strip():
            return False, f"missing '{audience}' message"
        if len(text) > MAX_CHARS:
            return False, f"'{audience}' message too long"
        extra = numbers_in(text) - allowed
        if extra:
            return False, f"'{audience}' message contains numbers not in the facts: {sorted(extra)}"
    return True, ""


def write_with_llm(hazards, logger):
    """Returns {rule_id: {audience: text}} for the hazards where the LLM text passed validation."""
    result = call_llm("alert_agent", SYSTEM_PROMPT, build_prompt(hazards), logger)
    if not result.ok:
        logger.log_decision("alert_agent", "llm_failed_use_templates", {"status": result.status, "error": result.error})
        return {}
    try:
        items = parse_json(result.text)["alerts"]
        assert isinstance(items, list)
    except Exception as error:
        logger.log_decision("alert_agent", "llm_invalid_json_use_templates", {"error": str(error)})
        return {}

    by_rule = {h["rule_id"]: h for h in hazards}
    accepted = {}
    for entry in items:
        hazard = by_rule.get(entry.get("rule_id")) if isinstance(entry, dict) else None
        if hazard is None:
            continue
        ok, reason = validate_entry(entry, hazard)
        if ok:
            accepted[hazard["rule_id"]] = {a: " ".join(entry[a].split()) for a in AUDIENCES}
        else:
            logger.log_decision("alert_agent", "llm_text_rejected_use_template", {"rule_id": hazard["rule_id"], "reason": reason})
    return accepted


def run_alert_agent(curve, logger, use_llm=True, previous_levels=None):
    """curve: forecast rows for the next 24 hours. previous_levels: {rule_id: level} from the
    previous run (None = unknown, every alert counts as new)."""
    origin = curve["origin_time"].max()
    hazards = evaluate_rules(curve)
    if not hazards:
        logger.log_decision("alert_agent", "no_hazards", {"origin_time": str(origin)})
        return {"alerts": [], "new_alerts": [], "used_llm": False}

    llm_texts = write_with_llm(hazards, logger) if use_llm else {}
    created = pd.Timestamp.now(tz="UTC")
    origin_key = int(origin.timestamp() // 3600)
    alerts = []
    for h in hazards:
        texts, source = (llm_texts[h["rule_id"]], "llm") if h["rule_id"] in llm_texts else (render_template(h), "template")
        alerts.append({
            "alert_id": f"{origin_key}_{h['rule_id']}", "timestamp": origin, "target_time": h["when"],
            "rule_id": h["rule_id"], "family": h["family"], "metric": h["metric"],
            "level": h["level"], "level_name": h["level_name"], "value": h["value"],
            "value_text": h["value_text"], "threshold_text": h["threshold_text"],
            "general": texts["general"], "sensitive": texts["sensitive"], "workers": texts["workers"],
            "text_source": source, "run_id": logger.run_id, "created_at": created,
        })

    new = [a for a in alerts if previous_levels is None or previous_levels.get(a["rule_id"], 0) < a["level"]]
    logger.log_decision("alert_agent", "alerts_written", {
        "origin_time": str(origin),
        "alerts": [{"rule": a["rule_id"], "level": a["level_name"], "text_source": a["text_source"]} for a in alerts],
        "new_alerts": [a["rule_id"] for a in new],
    })
    return {"alerts": alerts, "new_alerts": new, "used_llm": bool(llm_texts)}


def curve_usable(status, logger, agent):
    """Log and print why an agent must not publish (stale data or too few future hours).
    Returns True when the curve from forecast.future_curve can be used."""
    details = {k: str(v) for k, v in status.items()}
    if status["ok"]:
        logger.log_decision(agent, "forecast_curve_ok", details)
        print(f"[INFO] Forecast curve covers {status['future_hours']} of the next 24 hours "
              f"(newest data {status['age_hours']:.1f} h old).")
        return True
    logger.log_decision(agent, f"skipped_{status['reason']}", details)
    if status["reason"] == "stale_data":
        print(f"[WARNING] Newest data is {status['age_hours']:.1f} hours old (limit {status['max_age_hours']} h). "
              f"Nothing published. Is the hourly ingestion running? (run fill_gaps + run_pipeline)")
    else:
        print(f"[WARNING] Forecast covers only {status['future_hours']} of the next 24 hours "
              f"(need {status['min_future_hours']}). Nothing published. Run fill_gaps to repair missing hours.")
    return False


def read_previous_levels(origin):
    """{rule_id: level} of the most recent earlier run, or None if it cannot be read."""
    try:
        from src.agents.storage import read_fg

        df = read_fg("alerts")
        earlier = df[(df["timestamp"] < origin) & (df["timestamp"] >= origin - pd.Timedelta(hours=3))]
        if earlier.empty:
            return {}
        latest = earlier[earlier["timestamp"] == earlier["timestamp"].max()]
        return dict(zip(latest["rule_id"], latest["level"]))
    except Exception as error:
        print(f"[WARNING] Could not read previous alerts ({error}). All alerts count as new.")
        return None


def save_alerts(alerts):
    from src.agents.storage import write_fg

    write_fg("alerts", pd.DataFrame(alerts), ["alert_id"], "Hazard alerts with messages for three audiences")


def main(local=False, offline=False, dry_run=False, no_llm=False):
    from src.forecast.forecast import future_curve, load_champions
    from src.training.data import load_features_any, prepare_features
    from src.training.registry import get_registry

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
    features = prepare_features(load_features_any(offline))
    newest = features.index.max()
    logger = AgentLogger(run_id)

    curve, status = future_curve(features, load_champions(get_registry(local)), run_id=run_id)
    if not curve_usable(status, logger, "alert_agent"):
        logger.flush(upload=not dry_run)
        return

    previous = None if dry_run else read_previous_levels(newest)
    outcome = run_alert_agent(curve, logger, use_llm=not no_llm, previous_levels=previous)

    print(f"\n{len(outcome['alerts'])} alert(s) for the next 24 hours after {newest}:")
    for a in outcome["alerts"]:
        flag = " [NEW]" if a in outcome["new_alerts"] else ""
        print(f"\n- {a['rule_id'].upper()} ({a['level_name']}){flag}, source: {a['text_source']}")
        for audience in AUDIENCES:
            print(f"    {audience}: {a[audience]}")

    if not dry_run and outcome["alerts"]:
        save_alerts(outcome["alerts"])
    counts = logger.flush(upload=not dry_run)
    print(f"\n[OK] Logged: {counts}" + (" (dry run: not uploaded)" if dry_run else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()
    main(args.local, args.offline, args.dry_run, args.no_llm)