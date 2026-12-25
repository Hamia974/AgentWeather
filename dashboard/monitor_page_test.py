"""Day 27 offline checks for the Monitoring page: reading the records, what they mean in plain words, and the real page
run by Streamlit's test tool. No Hopsworks (the key is emptied first), no network, no real logs: every record here is
written to a temporary folder or invented in the test.
Run: python -m dashboard.monitor_page_test
"""
import html as markup
import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from dashboard import charts, data, demo, monitor, records, theme
from dashboard import components as ui
from dashboard.records import Records, normalize
from dashboard.test_doubles import ENGINE, quiet, view_of
from src.agents.drift_agent import MIN_LIVE_HOURS, MIN_RESOLVED
from src.utils import config

config.HOPSWORKS_API_KEY = ""          # the page is also run in live mode: it must never log in from a test
NOW = pd.Timestamp("2026-12-13T14:00", tz="UTC")
COLORS = theme.palette("light")


def at(hours):
    return (NOW - pd.Timedelta(hours=hours)).isoformat()


def decision(hours, run, agent, name, info=None):
    return {"decision_id": f"{run}-{agent}-{name}", "timestamp": at(hours), "run_id": run, "agent": agent,
            "decision": name, "details": json.dumps(info or {})}


def make(**frames):
    found = Records(origin="local", found=set(frames))
    found.frames = {kind: normalize(kind, pd.DataFrame(rows)) for kind, rows in frames.items()}
    return found


SHORT = {"retrain": False, "drift_events": 0, "reason": "no drift", "live_hours": 1, "forecasts": {"resolved": 0}}
GOOD = {"retrain": False, "drift_events": 0, "reason": "no drift", "live_hours": 150, "forecasts": {"resolved": 40}}

# 1. reading the saved logs: damaged lines, missing files, hourly summaries, nothing from after the chosen time
with tempfile.TemporaryDirectory() as folder:
    logs = Path(folder) / "logs"
    assert "no logs folder" in records.read_local(logs).problems[0] and not records.read_local(logs).found
    (logs / "hourly" / "run1").mkdir(parents=True)
    (logs / "hourly" / "run2").mkdir()
    rows = [decision(3, "r1", "graph", "run_finished", {"steps": ["load_data:5 rows"], "curve": "ok"}),
            decision(1, "r2", "alert_agent", "alerts_written", {"alerts": [{"rule": "aqi", "level": "warning"}]})]
    (logs / "agent_decision_log.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n\n{broken line\n" + json.dumps(rows[0]) + "\n", encoding="utf-8")
    (logs / "hourly" / "run1" / "summary.json").write_text(json.dumps(
        {"run_id": "run1", "mode": "dry-run", "status": "ok", "started_at": at(2), "stages": []}), encoding="utf-8")
    (logs / "hourly" / "run2" / "summary.json").write_text("{not json", encoding="utf-8")
    found = records.read_local(logs)
    assert len(found.get("decisions")) == 2                                   # the repeated id is kept once
    assert any("1 damaged line" in p for p in found.problems) and any("run2" in p for p in found.problems)
    assert found.found == {"decisions", "hourly"} and len(found.hourly) == 1
    assert found.get("drift").empty and list(found.get("drift").columns)[:2] == ["event_id", "timestamp"]
    assert found.newest() == pd.Timestamp(at(1))
    early = records.until(found, NOW - pd.Timedelta(hours=2.5))
    assert len(early.get("decisions")) == 1 and early.hourly == []         # a replay never shows later records
    records.LOG_DIR, saved = logs, records.LOG_DIR                            # read_local() uses LOG_DIR at call time
    try:
        assert len(records.read_local().get("decisions")) == 2
    finally:
        records.LOG_DIR = saved
print("[ok] saved records")

# 2. sources: demo, saved, live with and without Hopsworks; a broken source never stops the page
local = make(decisions=[decision(2, "a", "graph", "run_finished", {"curve": "ok"})])
remote = make(decisions=[decision(2, "a", "graph", "run_finished", {"curve": "ok"}),
                         decision(1, "b", "graph", "run_finished", {"curve": "ok", "dry_run": False})],
              alerts=[{"alert_id": "x", "timestamp": at(1), "target_time": at(-5), "rule_id": "aqi"}])
merged = records.merge(local, remote)
assert merged.origin == "local+hopsworks" and len(merged.get("decisions")) == 2 and "alerts" in merged.found


def unavailable():
    raise data.SourceUnavailable("Hopsworks could not be reached")


def broken():
    raise OSError("disk")


live, saved_view, demo_view = view_of(mode="live", now=NOW), view_of(as_of=NOW), view_of(mode="demo")
assert records.for_view(demo_view).origin == "demo" and len(records.for_view(demo_view).get("decisions"))
got = records.for_view(live, local=lambda: local, remote=unavailable)
assert got.origin == "local" and "could not be read" in got.problems[0] and len(got.get("decisions")) == 1
assert records.for_view(live, local=lambda: local, remote=lambda: remote).origin == "local+hopsworks"
got = records.for_view(saved_view, local=broken, remote=lambda: remote)
assert got.problems == ["The saved records on this computer cannot be read."] and got.get("decisions").empty
assert records.for_view(saved_view, local=lambda: local, remote=lambda: 1 / 0).origin == "local"   # never live here
assert local.problems == []                                                    # the caller's records are not changed
try:
    records.read_hopsworks_safely()
    raise AssertionError("must not log in without a key")
except data.SourceUnavailable as error:
    assert "no Hopsworks API key" in str(error)
row = normalize("retrain", pd.DataFrame([{"run_id": "h", "started_at": at(5), "status": "registered", "mode": "register",
                                          "details": json.dumps({"checks": [], "decisions": [
                                              {"metric": "temp", "action": "registered", "new_version": 2}]})}]))
assert row["timestamp"][0] == pd.Timestamp(at(5)) and row["decisions"][0][0]["new_version"] == 2
print("[ok] sources")

# 3. drift: not enough data is never "no drift"
assert monitor.drift_outcome(SHORT)[0] == "not_assessed"
assert "no drift" not in monitor.drift_outcome(SHORT)[1].lower() and f"(need {MIN_LIVE_HOURS})" in monitor.drift_outcome(SHORT)[1]
assert "1 live hour " in monitor.drift_outcome(SHORT)[1] and f"0 forecasts with a known outcome (need {MIN_RESOLVED})" in monitor.drift_outcome(SHORT)[1]
assert monitor.drift_outcome({**SHORT, "live_hours": None, "forecasts": {}})[0] == "not_assessed"
assert monitor.drift_outcome({**GOOD, "forecasts": {"resolved": 3}})[0] == "partly"
assert monitor.drift_outcome(GOOD) == ("ok", "No drift found. Data drift: assessed on 150 live hours. Model drift: assessed on 40 forecasts.")
assert monitor.drift_outcome({**SHORT, "drift_events": 2})[0] == "drift"
old = monitor.drift_outcome({"retrain": True, "drift_events": 5, "reason": "data drift"})
assert old[0] == "drift" and "requested" in old[1] and "before 12 Dec 2026" in old[1]
assert monitor.drift_outcome({"drift_events": 0, "reason": "no drift"})[0] == "unknown"    # an old record without counts
assert monitor.drift_outcome({}) == ("unknown", "Not recorded.")


def drift_row(i, kind, status, score=None, n=0, metric="temp"):
    return {"event_id": f"e{i}", "timestamp": at(1), "run_id": "d1", "metric": metric, "feature_name": metric if kind == "data" else "",
            "drift_type": kind, "score": score, "threshold": 0.25 if kind == "data" else 1.5, "n_samples": n,
            "status": status, "action": "none", "details": "only 1 live, observed hours" if status == "insufficient_data" else ""}


short_rows = make(drift=[drift_row(1, "data", "insufficient_data", n=1), drift_row(2, "model", "insufficient_data")])
rows = monitor.latest_drift(short_rows)
assert monitor.drift_verdict(rows) == ("not_assessed", "Not assessed: none of the 2 checks had enough data.")
assert monitor.drift_verdict(rows.iloc[0:0])[0] == "unknown"
mixed = monitor.latest_drift(make(drift=[drift_row(1, "data", "ok", 0.05, 150), drift_row(2, "data", "insufficient_data", n=9,
                                                                                            metric="humidity")]))
assert monitor.drift_verdict(mixed)[0] == "partly" and "1 could not be assessed" in monitor.drift_verdict(mixed)[1]
assert monitor.drift_verdict(monitor.latest_drift(make(drift=[drift_row(1, "data", "drift", 0.4, 150)])))[0] == "drift"
scores = monitor.drift_scores(mixed, "data")                                    # the check without data is not drawn as 0
assert list(scores["label"]) == ["Temperature"] and list(scores["value"]) == [0.05]
assert monitor.drift_scores(rows, "data").empty and monitor.drift_scores(rows, "model").empty
spec = str(charts.bar_chart(scores, COLORS, unit="", decimals=2, limit=(0.25, "Drift from 0.25")).to_dict())
assert "Drift from 0.25" in spec and "0.05" in spec
table = monitor.drift_rows(rows, "data")
assert table["Result"][0] == "Not enough data" and table["Score"][0] == "–" and "1 live hour (need 72 live hours)" == table["Data used"][0]
assert "Sun 6 Dec 2026" in table["Window"][0] and monitor.drift_rows(rows, "model")["Result"][0] == "Not enough data"
wind = monitor.drift_rows(monitor.latest_drift(make(drift=[{**drift_row(1, "data", "ok", 0.1, 100, "wind_dir"),
                                                              "feature_name": "wind_dir_sin"}])), "data")
assert wind["Check"][0] == "Wind direction (east–west part)"
newer = make(drift=[drift_row(1, "data", "ok", 0.1, 100)],
             decisions=[decision(0.5, "z", "drift_agent", "drift_check_finished", SHORT),
                        decision(2, "y", "drift_agent", "drift_check_finished", GOOD)])
later = monitor.later_checks(newer, monitor.latest_drift(newer)["timestamp"].max())
assert [state for _, state, _ in later] == ["not_assessed"]
print("[ok] drift")

# 4. runs: completed, skipped, failed, test, unfinished, and single agents
runs_records = make(decisions=[
    decision(5, "g1", "graph", "skipped_stale_data", {"age_hours": "6.2"}),
    decision(5, "g1", "forecast_ledger", "ledger_nothing_valid", {"rejected": {"stale_origin": 8}}),
    decision(5, "g1", "drift_agent", "drift_check_finished", SHORT),
    decision(5, "g1", "graph", "run_finished", {"steps": ["load_data:17745 rows", "forecast:stale_data",
                                                          "record_forecast:nothing_valid (0 written, 0 new)", "drift:x"],
                                                "errors": [], "curve": "stale_data"}),
    decision(4, "g2", "forecast_ledger", "ledger_dry_run", {"to_write": 8}),
    decision(4, "g2", "alert_agent", "alerts_written", {"alerts": [{"rule": "aqi", "level": "warning", "text_source": "template"},
                                                                   {"rule": "fog", "level": "advisory", "text_source": "llm"}]}),
    decision(4, "g2", "report_agent", "report_written", {"text_source": "template"}),
    decision(4, "g2", "graph", "run_finished", {"steps": ["load_data:10 rows", "forecast:ok", "record_forecast:dry_run (0 written, 8 new)",
                                                          "alert:2 alerts, 2 new", "plan_report:manual", "report:template"],
                                                "errors": [], "alerts": 2, "report": True, "curve": "ok"}),
    decision(3, "g3", "graph", "node_failed", {"node": "alert", "error": "ValueError: <bad>"}),
    decision(3, "g3", "graph", "run_finished", {"steps": ["load_data:10 rows", "forecast:ok", "record_forecast:written (8 written, 8 new)",
                                                          "alert:failed"], "errors": [{"node": "alert", "error": "ValueError: <bad>"}],
                                                "curve": "ok", "dry_run": False}),
    decision(2, "g4", "graph", "forecast_curve_ok", {}),
    decision(1, "a1", "alert_agent", "skipped_stale_data", {}),
    decision(0.5, "r1", "report_agent", "no_report_needed", {}),
    decision(0.4, "d1", "drift_agent", "drift_check_finished", GOOD),
    decision(0.3, "d2", "drift_agent", "drift_check_finished", SHORT),
])
table = monitor.runs(runs_records).set_index("run_id")
assert list(table.index) == ["d2", "d1", "r1", "a1", "g4", "g3", "g2", "g1"]             # newest first
assert table.loc["g1", "state"] == "skipped" and "too old" in table.loc["g1", "summary"] and "Not assessed" in table.loc["g1", "summary"]
assert table.loc["g2", "state"] == "done" and table.loc["g2", "test"] is True
assert table.loc["g3", "state"] == "failed" and table.loc["g3", "test"] is False and "Alert Agent" in table.loc["g3", "summary"]
assert table.loc["g4", "state"] == "unknown" and table.loc["g1", "test"] is None
assert table.loc["a1", "state"] == "skipped" and table.loc["r1", "summary"] == "No report was needed."
assert table.loc["d1", "state"] == "done" and table.loc["d2", "state"] == "not_assessed"
assert monitor.runs(make(decisions=[])).empty
print("[ok] runs")

# 5. the steps of a run, in execution order, with the reason a step did not run
steps = monitor.steps(runs_records, "g1")
assert [s[0] for s in steps] == list(monitor.NODES)
states = {s[0]: (s[2], s[3]) for s in steps}
assert states["load_data"] == ("done", "17,745 hourly rows read.") and states["forecast"][0] == "skipped"
assert "6 hours old; limit 3 h" in states["forecast"][1]
assert states["record_forecast"] == ("skipped", "Nothing recorded: 8 forecasts rejected because the data was too old.")
assert all(states[n] == ("not_run", "Skipped because the newest data was too old.") for n in ("alert", "plan_report", "report"))
assert states["drift"][0] == "not_assessed" and states["finish"] == ("done", "Saved; whether uploaded is not recorded.")
states = {s[0]: (s[2], s[3]) for s in monitor.steps(runs_records, "g2")}
assert states["record_forecast"] == ("test", "Test run: 8 forecasts would have been written; none were.")
assert states["report"] == ("done", "A report was written from a template.") and states["drift"] == ("not_run", "Turned off for this run.")
assert states["finish"][1] == "Kept on this computer only (test run)."
states = {s[0]: (s[2], s[3]) for s in monitor.steps(runs_records, "g3")}
assert states["alert"] == ("failed", "Error: ValueError: <bad>") and states["record_forecast"][1] == "8 forecasts written to the Forecast Ledger."
assert states["plan_report"] == ("not_run", "Skipped because the Alert Agent failed.") and states["finish"][1] == "Saved."
assert monitor.steps(runs_records, "g4") == [] and monitor.steps(runs_records, "nope") == []
html = ui.step_list(monitor.steps(runs_records, "g3"))
assert "&lt;bad&gt;" in html and "<bad>" not in html and html.count("<li>") == 8
print("[ok] steps")

# 6. agents and the LLM
llm_records = make(
    decisions=[decision(3, "x", "alert_agent", "llm_failed_use_templates", {"status": "timeout"}),
               decision(3, "x", "alert_agent", "alerts_written", {"alerts": [{"rule": "aqi", "level": "severe", "text_source": "template"}]}),
               decision(2, "y", "alert_agent", "llm_text_rejected_use_template", {"reason": "invented number 99"}),
               decision(1, "z", "report_agent", "report_written", {"text_source": "llm"})],
    calls=[{"call_id": "c1", "timestamp": at(3), "run_id": "x", "agent": "alert_agent", "latency_ms": 30000, "status": "timeout"},
           {"call_id": "c2", "timestamp": at(1), "run_id": "z", "agent": "report_agent", "latency_ms": 2000, "status": "success"}],
    failures=[{"call_id": "c1", "timestamp": at(3), "run_id": "x", "agent": "alert_agent", "status": "timeout", "error": "read timed out"}])
summary = monitor.llm_summary(llm_records)
assert (summary["calls"], summary["success"], summary["failed"], summary["from_llm"], summary["from_template"]) == (2, 1, 1, 1, 1)
assert summary["median_seconds"] == 16.0
assert monitor.llm_by_agent(llm_records).set_index("Agent").loc["Alert Agent", "Failed"] == 1
assert monitor.failures(llm_records)[0][1:] == ("Alert Agent", "timeout", "read timed out")
history = monitor.agent_history(llm_records, "alert_agent")
assert [h[1] for h in history] == ["template", "done", "template"] and "invented number 99" in history[0][2]
assert "timeout" in history[2][2] and monitor.agent_history(llm_records, "report_agent")[0][2] == "Report written by the LLM."
none = monitor.llm_summary(make())
assert none["calls"] == 0 and none["median_seconds"] is None and none["last_call"] is None
assert monitor.llm_by_agent(make()).empty and monitor.failures(make()) == []
print("[ok] agents and the LLM")

# 7. alerts and reports: only published, only still ahead, only recent
alerts = make(alerts=[{"alert_id": "a", "timestamp": at(2), "target_time": at(-3), "rule_id": "aqi", "level_name": "warning"},
                      {"alert_id": "b", "timestamp": at(2), "target_time": at(1), "rule_id": "fog"},       # already past
                      {"alert_id": "c", "timestamp": at(30), "target_time": at(-3), "rule_id": "heat"}],    # forecast too old
              reports=[{"report_id": "r1", "timestamp": at(5), "headline": "old"}, {"report_id": "r2", "timestamp": at(1), "headline": "new"}])
assert list(monitor.active_alerts(alerts, NOW)["alert_id"]) == ["a"]
assert monitor.latest_report(alerts)["headline"] == "new" and monitor.latest_report(make()) is None
assert monitor.active_alerts(make(), NOW).empty
card = ui.alert_cards(monitor.active_alerts(make(alerts=[{"alert_id": "a", "timestamp": at(1), "target_time": at(-3), "rule_id": "aqi",
                                                          "level_name": "warning", "value_text": "<b>AQI 190</b>"}]), NOW))
assert "&lt;b&gt;AQI 190" in card and "Template text" in card
print("[ok] alerts and reports")

# 8. retraining: a request, a run, training and registration are counted apart
retrain = make(
    drift=[{**drift_row(1, "data", "drift", 0.4, 150), "action": "retrain_requested"}],
    decisions=[decision(10, "q", "drift_agent", "drift_check_finished", {"retrain": True, "drift_events": 3})],
    retrain=[{"run_id": "p", "timestamp": at(8), "trigger": "drift", "mode": "plan", "status": "not_eligible", "trained": False,
              "checks": [{"name": "enabled", "ok": False, "required": True, "detail": "RETRAIN_ENABLED is not true"},
                         {"name": "new_live_data", "ok": False, "required": False, "detail": "2 hours (need 168)"}], "decisions": []},
             {"run_id": "t", "timestamp": at(6), "trigger": "manual", "mode": "register", "status": "registered", "trained": True,
              "checks": [], "decisions": [{"metric": "temp", "action": "registered", "new_version": 2},
                                          {"metric": "aqi", "action": "kept"}]}])
assert len(monitor.retrain_requests(retrain)) == 2
assert monitor.retrain_ladder(retrain) == {"requests": 2, "runs": 2, "trained": 1, "registered": 1}
newest, oldest = monitor.retrain_runs(retrain)
assert newest["result"] == "New model registered" and newest["registered"] == ["Temperature v2"] and newest["trigger"] == "Project owner"
assert oldest["result"] == "Not eligible" and "Nothing was trained" in oldest["text"] and oldest["mode"] == "Checks only"
assert oldest["checks"][0] == ("Automatic retraining switched on", False, True, "RETRAIN_ENABLED is not true")
html = ui.check_list(oldest["checks"])
assert "Not met" in html and "Advisory" in html
assert monitor.retrain_ladder(make()) == {"requests": 0, "runs": 0, "trained": 0, "registered": 0}
odd = monitor.retrain_runs(make(retrain=[{"run_id": "o", "timestamp": at(1), "status": "something_new"}]))[0]
assert odd["result"] == "Not recorded" and odd["trigger"] == "Not recorded" and odd["checks"] == []
print("[ok] retraining")

# 9. models: errors only from the model file, the recent error only when assessed
view = view_of(engine=ENGINE)
table = monitor.model_table(view, rows)
assert list(table["Metric"]) == [m[0] for m in monitor.fmt.METRICS.values()]
assert set(table["Tested error (RMSE)"]) == {"Not recorded"} and set(table["Better than the rule"]) == {"–"}   # the test models store none
assert table.set_index("Metric").loc["Air quality index", "Recent error"] == "No check saved"
assert table.set_index("Metric").loc["Temperature", "Recent error"] == f"Not enough data (0 of {MIN_RESOLVED} forecasts)"
assessed = monitor.latest_drift(make(drift=[drift_row(1, "model", "ok", 1.12, 30)]))
assert monitor.model_table(view, assessed).set_index("Metric").loc["Temperature", "Recent error"] == "1.12 × the tested error (No drift)"
assert monitor.improvement_rows(view).empty
spec = charts.bar_chart(pd.DataFrame({"label": ["A", "B"], "value": [27.0, -4.0]}), COLORS).to_dict()
assert spec["layer"][1]["mark"]["color"] == COLORS["forecast"] and spec["layer"][1]["encoding"]["y"]["sort"] == ["A", "B"]
assert charts.bar_chart(pd.DataFrame({"label": [], "value": []}), COLORS).to_dict()["height"] == 54
print("[ok] models")

# 10. explanations: plain names, shares, and which model they describe
assert monitor.feature_label("aqi_roll_3h") == "Air quality index, average of the last 3 h"
assert monitor.feature_label("temp_lag_24h") == "Temperature, 24 h earlier" and monitor.feature_label("uv_index") == "UV index now"
assert monitor.feature_label("wind_dir_sin") == "Wind direction (east–west)" and monitor.feature_label("odd_name") == "odd_name"
with tempfile.TemporaryDirectory() as folder:
    assert monitor.shap_top("aqi", folder=folder).empty and monitor.explained_versions(folder) == {}
    assert "not recorded" in monitor.explanation_note(view, "aqi", folder)
    pd.DataFrame({"metric": ["wind_dir"] * 4 + ["aqi"], "estimator": ["wind_dir_sin", "wind_dir_sin", "wind_dir_cos", "wind_dir_cos", "aqi"],
                  "feature": ["temp", "aqi", "temp", "aqi", "aqi"], "mean_abs_shap": [3.0, 1.0, 1.0, 5.0, 2.0]}
                 ).to_csv(Path(folder) / "shap_importance.csv", index=False)
    (Path(folder) / "explain_summary.md").write_text("## wind_dir: ridge (registry version 1)\n", encoding="utf-8")
    top = monitor.shap_top("wind_dir", folder=folder)
    assert list(top["feature"]) == ["aqi", "temp"] and list(top["share"]) == [60.0, 40.0]   # sin and cos added
    assert monitor.shap_top("temp", folder=folder).empty and monitor.explained_versions(folder) == {"wind_dir": ("ridge", 1)}
    assert "version 2, so this may be out of date" in monitor.explanation_note(view, "wind_dir", folder)   # the test models are v2
print("[ok] explanations")

# 11. the hourly runner, freshness, and the demo
hourly = Records(hourly=[{"run_id": "h", "mode": "collect", "status": "failed", "started_at": at(1), "stages": [
    {"name": "collect", "status": "failed", "attempts": 3, "detail": "timed out"},
    {"name": "retrain_plan", "status": "not_needed", "detail": ""}]}])
last = monitor.latest_hourly(hourly)
assert last["state"] == "failed" and last["mode"] == "Collect data" and last["errors"] == [("Collect new data", "timed out")]
assert last["stages"][1][1] == "not_run" and monitor.latest_hourly(Records()) is None
assert monitor.freshness(Records(), NOW) == (None, None, True)
assert monitor.freshness(hourly, NOW)[2] is False and monitor.freshness(hourly, NOW + pd.Timedelta(hours=5))[2] is True
fake = demo.demo_records()
assert fake.origin == "demo" and {"failed", "done", "skipped"} <= set(monitor.runs(fake)["state"])
assert all(str(r).startswith("demo") for r in monitor.runs(fake)["run_id"]) and monitor.latest_hourly(fake)["errors"]
assert "Not recorded" in ui.chip("nonsense") and "&lt;x&gt;" in ui.entry_list([(NOW, "done", "<x>")])
print("[ok] hourly runs, freshness and the demo")

# 12. the real page in all three modes, with every tab, without real logs
from streamlit.testing.v1 import AppTest  # noqa: E402


def page(mode, log_dir):
    os.environ["AGENTWEATHER_DASHBOARD_MODE"] = mode
    records.LOG_DIR, records.HOURLY_DIR = log_dir, log_dir / "hourly"
    app = quiet(AppTest.from_file(str(Path("dashboard/app.py").resolve()), default_timeout=180).run)
    quiet(app.button_group(key="page").set_value("Monitoring").run)
    assert not app.exception, [e.value for e in app.exception]
    shown = [str(h.proto.body) for h in app.get("html")] + [c.value for c in app.caption]
    return app, markup.unescape("".join(shown))


saved_dirs = records.LOG_DIR, records.HOURLY_DIR
try:
    with tempfile.TemporaryDirectory() as folder:
        empty_logs = Path(folder) / "nothing"
        app, text = page("demo", empty_logs)
        assert "Invented example records" in text and "Steps of one run" in text and "Failed" in text
        assert all(t in text for t in ("Active alerts", "Language model", "Latest saved drift check", "Models in use",
                                       "From a request to a new model", "Latest hourly run", "Collect new data failed"))
        has_scores = Path("models/registry_upload").exists()                  # a fresh clone has no model files
        # SHAP + improvement (when the model files exist) + data drift scores + LIME (one chart for AQI)
        assert "Example report" in text and len(app.get("vega_lite_chart")) == 1 + has_scores + 1 + 1
        assert has_scores or "do not record their tested errors" in text
        assert "Why one past forecast came out as it did (LIME)" in text and "Historical, not current" in text
        quiet(app.button_group(key="explain_metric").set_value("wind_dir").run)
        assert not app.exception and len(app.get("vega_lite_chart")) == 1 + has_scores + 1 + 2   # two wind parts
        app, text = page("live", empty_logs)                                   # no key: no Hopsworks, falls back
        assert "Invented example records" in text or "no logs folder" in text
        app, text = page("replay", empty_logs)
        if data.CACHE_PATH.exists():
            assert "no logs folder" in text and "None recorded" in text and "No records of" in text
        logs = Path(folder) / "logs"
        logs.mkdir()
        (logs / "agent_decision_log.jsonl").write_text(json.dumps(decision(1, "g", "graph", "run_finished", {
            "steps": ["load_data:1 rows"], "curve": "stale_data"})) + "\n", encoding="utf-8")
        if data.CACHE_PATH.exists():
            app, text = page("replay", logs)
            assert "Records saved on this computer" in text
finally:
    records.LOG_DIR, records.HOURLY_DIR = saved_dirs
print("[ok] the page")

print("All monitoring page checks passed.")
