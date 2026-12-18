"""Demo data for the dashboard: an invented, repeatable table. It is NOT weather data.

Used only when the demo mode is chosen, or when there is neither Hopsworks nor saved data (for
example in a fresh clone). The moment is a fixed date in the past, so a demo screen can never look
like today's weather. Nothing here is saved or uploaded.
"""
import numpy as np
import pandas as pd

from src.features.engineer import add_features

DEMO_NOW = pd.Timestamp("2025-01-15T09:30", tz="UTC")
DEMO_HOURS = 96


def demo_features(hours=DEMO_HOURS, now=DEMO_NOW):
    """Rows shaped like weather_features, made from daily cycles and a fixed random seed,
    passed through the project's own feature code."""
    rng = np.random.default_rng(7)
    index = pd.date_range(end=now.floor("h"), periods=hours, freq="h", name="timestamp")
    warm = np.cos(2 * np.pi * (index.hour - 9) / 24)      # warmest at 14:00 in Pakistan
    wet = (np.arange(hours) >= hours - 9) & (np.arange(hours) < hours - 5)
    raw = pd.DataFrame({
        "temp": 14 + 6 * warm + rng.normal(0, 0.4, hours),
        "humidity": np.clip(68 - 20 * warm + rng.normal(0, 2, hours), 0, 100),
        "wind_speed": np.clip(2 + 0.8 * warm + rng.normal(0, 0.3, hours), 0, None),
        "wind_dir": (300 + 30 * warm + rng.normal(0, 8, hours)) % 360,
        "precip": np.where(wet, 0.8, 0.0),
        "uv_index": np.clip(4 * warm, 0, None),
        "aqi": 170 - 25 * warm + rng.normal(0, 4, hours),
    }, index=index)
    for column in list(raw.columns):
        raw[f"{column}_imputed"] = False
    return add_features(raw)


def demo_records(now=DEMO_NOW):
    """Invented monitoring records, shaped like the real logs, for the demo mode. Not a record of any real run.
    They show every state the Monitoring page knows: completed, skipped, failed, test runs, drift with and without
    enough data, a retraining run that only checked, and a failed collection stage."""
    import json

    from dashboard.records import Records, normalize

    def at(hours):
        return now - pd.Timedelta(hours=hours)

    decisions, n = [], 0

    def decide(hours, run, agent, decision, info):
        nonlocal n
        n += 1
        decisions.append({"decision_id": f"demo{n}", "timestamp": at(hours), "run_id": run, "agent": agent,
                          "decision": decision, "details": json.dumps(info)})

    drift_ok = {"retrain": False, "drift_events": 0, "reason": "no drift in 9 assessed check(s); 8 not assessed (not enough data)",
                "live_hours": 160, "forecasts": {"resolved": 6}}
    alerts = {"alerts": [{"rule": "aqi", "level": "warning", "text_source": "llm"}], "new_alerts": ["aqi"]}
    decide(0.6, "demo-04", "forecast_ledger", "ledger_written", {"written": 8, "to_write": 8})
    decide(0.6, "demo-04", "alert_agent", "alerts_written", alerts)
    decide(0.6, "demo-04", "report_agent", "report_written", {"trigger": "new_alert", "text_source": "llm", "alerts": 1})
    drift_new = {**drift_ok, "drift_events": 1, "reason": "alert-only data drift in aqi"}
    decide(0.55, "demo-04", "drift_agent", "drift_check_finished", drift_new)
    decide(0.55, "demo-04", "graph", "run_finished", {
        "steps": ["load_data:96 rows", "forecast:ok", "record_forecast:written (8 written, 8 new)", "alert:1 alerts, 1 new",
                  "plan_report:new_alert", "report:llm", "drift:" + drift_new["reason"]],
        "errors": [], "alerts": 1, "report": True, "curve": "ok", "dry_run": False})
    decide(1.6, "demo-03", "drift_agent", "node_failed", {})
    decide(1.6, "demo-03", "graph", "node_failed", {"node": "drift", "error": "TimeoutError: the Forecast Ledger did not answer"})
    decide(1.6, "demo-03", "alert_agent", "alerts_written", alerts)
    decide(1.6, "demo-03", "report_agent", "no_report_needed", {})
    decide(1.6, "demo-03", "graph", "run_finished", {
        "steps": ["load_data:96 rows", "forecast:ok", "record_forecast:written (8 written, 0 new)", "alert:1 alerts, 0 new",
                  "plan_report:not needed", "drift:failed"],
        "errors": [{"node": "drift", "error": "TimeoutError: the Forecast Ledger did not answer"}],
        "alerts": 1, "report": False, "curve": "ok", "dry_run": False})
    decide(2.6, "demo-02", "alert_agent", "llm_text_rejected_use_template", {"reason": "the text contains a number that is not in the facts"})
    decide(2.6, "demo-02", "alert_agent", "alerts_written", {"alerts": [{"rule": "aqi", "level": "warning", "text_source": "template"}]})
    decide(2.6, "demo-02", "graph", "run_finished", {
        "steps": ["load_data:96 rows", "forecast:ok", "record_forecast:dry_run (0 written, 8 new)", "alert:1 alerts, 1 new",
                  "plan_report:not needed"], "errors": [], "alerts": 1, "report": False, "curve": "ok", "dry_run": True})
    decide(5.6, "demo-01", "graph", "skipped_stale_data", {"age_hours": 4.5})
    decide(5.6, "demo-01", "drift_agent", "drift_check_finished", drift_ok)
    decide(5.6, "demo-01", "graph", "run_finished", {
        "steps": ["load_data:96 rows", "forecast:stale_data", "record_forecast:nothing_valid (0 written, 0 new)",
                  "drift:" + drift_ok["reason"]], "errors": [], "alerts": 0, "report": False, "curve": "stale_data",
        "dry_run": False})

    calls = [{"call_id": f"democall{i}", "timestamp": at(h), "run_id": run, "agent": agent, "model": "example-model",
              "latency_ms": ms, "status": status, "attempt": 1}
             for i, (h, run, agent, ms, status) in enumerate([
                 (0.6, "demo-04", "alert_agent", 2100, "success"), (0.6, "demo-04", "report_agent", 3400, "success"),
                 (1.6, "demo-03", "alert_agent", 1900, "success"), (2.6, "demo-02", "alert_agent", 30000, "timeout"),
                 (2.6, "demo-02", "alert_agent", 2500, "success")])]
    failures = [{"call_id": "democall3", "timestamp": at(2.6), "run_id": "demo-02", "agent": "alert_agent",
                 "model": "example-model", "status": "timeout", "error": "The LLM did not answer within 30 seconds", "attempt": 1}]

    drift = []
    checks = [("data", "temp", "temp", 0.04, 0.25, 160, "ok"), ("data", "humidity", "humidity", 0.14, 0.25, 160, "warning"),
              ("data", "wind_speed", "wind_speed", 0.07, 0.25, 160, "ok"), ("data", "precip", "precip", 0.02, 0.25, 160, "ok"),
              ("data", "uv_index", "uv_index", 0.09, 0.25, 160, "ok"), ("data", "aqi", "aqi", 0.31, 0.25, 160, "drift"),
              ("model", "temp", "", None, 1.5, 6, "insufficient_data"), ("model", "aqi", "", None, 1.5, 6, "insufficient_data")]
    for i, (kind, metric, feature, score, threshold, samples, status) in enumerate(checks):
        drift.append({"event_id": f"demodrift{i}", "timestamp": at(0.55), "run_id": "demo-04", "metric": metric,
                      "feature_name": feature, "drift_type": kind, "score": score, "threshold": threshold,
                      "n_samples": samples, "status": status, "action": "alert_team" if status == "drift" else "none",
                      "details": ("only 6 resolved forecasts from 6 origin hours (need 24 from 12)" if status == "insufficient_data"
                                  else "invented example")})
    retrain = [{"run_id": "demo-retrain", "timestamp": at(20), "started_at": str(at(20)), "trigger": "manual", "mode": "plan",
                "eligible": False, "trained": False, "status": "not_eligible", "checks": [
                    {"name": "manual_trigger", "ok": True, "required": False, "detail": "started by the project owner"},
                    {"name": "cooldown", "ok": True, "required": True, "detail": "last training run: none"},
                    {"name": "training_data", "ok": True, "required": True, "detail": "invented example"},
                    {"name": "new_live_data", "ok": False, "required": False, "detail": "40 genuine live hours (need 168)"},
                    {"name": "champions", "ok": False, "required": True, "detail": "invented example: a model file is missing"}],
                "decisions": [], "error": None}]
    alert_rows = [{"alert_id": "demo_aqi", "timestamp": at(0.6), "target_time": now + pd.Timedelta(hours=7), "rule_id": "aqi",
                   "level_name": "warning", "value_text": "AQI 190", "threshold_text": "AQI 151",
                   "general": "Example text: air quality is expected to be unhealthy this evening. Limit long outdoor effort.",
                   "text_source": "llm", "run_id": "demo-04"}]
    reports = [{"report_id": "demo_report", "timestamp": at(0.6), "headline": "Example report: unhealthy air expected this evening",
                "body": "This is an invented example of a weather report. It shows where the newest report appears.",
                "text_source": "llm", "trigger": "new_alert", "run_id": "demo-04"}]
    hourly = [{"run_id": "demo-hourly", "mode": "collect", "status": "failed", "started_at": str(at(0.7)),
               "finished_at": str(at(0.5)), "stages": [
                   {"name": "preflight", "status": "ok", "attempts": 1, "detail": "invented example"},
                   {"name": "fill_gaps", "status": "ok", "attempts": 1, "detail": ""},
                   {"name": "collect", "status": "failed", "attempts": 3, "detail": "OpenWeather did not answer after 3 attempts (invented example)"},
                   {"name": "agents", "status": "ok", "attempts": 1, "detail": ""},
                   {"name": "retrain_plan", "status": "not_needed", "attempts": 0, "detail": "the drift step did not request retraining"}]}]
    frames = {"decisions": decisions, "calls": calls, "failures": failures, "drift": drift, "retrain": retrain,
              "alerts": alert_rows, "reports": reports}
    records = Records(origin="demo", hourly=hourly, found=set(frames) | {"hourly"})
    records.frames = {kind: normalize(kind, pd.DataFrame(rows)) for kind, rows in frames.items()}
    return records
