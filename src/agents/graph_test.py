"""Checks for the LangGraph orchestration (Day 18): routing, skipping on stale data or low coverage,
report triggers, failure handling, single log flush, dry-run safety.
Offline: every read and write goes through fake Services; no API, LLM or Hopsworks calls."""
import pandas as pd

from src.agents import graph as g
from src.agents.logs import AgentLogger
from src.training.champions import METRICS

NOW = pd.Timestamp("2026-12-12 07:00", tz="UTC")          # 12:00 Pakistan time
NORMAL = {"aqi": 80, "temp": 20, "precip": 0.0, "rain_prob": 0.1, "humidity": 50,
          "uv_index": 2, "wind_speed": 3, "wind_dir": 90}


def make_curve(now=NOW, hours=24, **overrides):
    rows = []
    for metric, value in {**NORMAL, **overrides}.items():
        for h in range(1, hours + 1):
            rows.append({"origin_time": now, "target_time": now + pd.Timedelta(hours=h), "metric": metric,
                         "forecast_value": float(value), "model_type": "ridge"})
    return pd.DataFrame(rows)


def make_status(ok=True, reason="ok", future_hours=24, age_hours=0.5):
    return {"ok": ok, "reason": reason, "now": NOW, "newest": NOW, "age_hours": age_hours,
            "future_hours": future_hours, "max_age_hours": 3, "min_future_hours": 18}


FEATURES = pd.DataFrame({"temp": [20.0, 21.0]}, index=pd.date_range(NOW - pd.Timedelta(hours=1), periods=2, freq="h"))


class FakeLogger(AgentLogger):
    """Records flushes instead of writing files or uploading."""
    def __init__(self, run_id="test"):
        super().__init__(run_id)
        self.flushes = []

    def flush(self, upload=True):
        self.flushes.append({"upload": upload, "decisions": [d["decision"] for d in self.decisions]})
        return {"agent_decision_log": len(self.decisions)}


def ledger_rows(features, champions, run_id, values=None):
    """What forecast.make_forecast(n_origins=1) returns: 8 rows from the newest feature hour."""
    origin = features.index.max()
    values = values or {}
    return pd.DataFrame([{
        "origin_time": origin, "target_time": origin + pd.Timedelta(hours=24), "horizon_hours": 24,
        "metric": m, "forecast_value": float(values.get(m, NORMAL[m])),
        "model_type": "naive_fallback" if m == "uv_index" else "ridge", "model_version": 0 if m == "uv_index" else 1,
        "run_id": run_id, "created_at": NOW} for m in METRICS])


def fake_services(curve=None, status=None, calls=None, existing=frozenset(), **overrides):
    calls = calls if calls is not None else {}
    record = lambda name: (lambda *args: calls.setdefault(name, []).append(args))
    services = g.Services(
        load_features=lambda offline: FEATURES,
        load_champions=lambda: {m: None for m in METRICS},
        future_curve=lambda features, champions, now, run_id: (make_curve() if curve is None else curve,
                                                               make_status() if status is None else status),
        current_conditions=lambda features, now: {"observed_at": NOW, "temp": 20.0, "aqi": 80.0},
        read_previous_levels=lambda newest: {},
        save_alerts=record("save_alerts"),
        read_last_report_time=lambda: None,
        save_report=record("save_report"),
        run_drift=lambda features, champions, now, logger, offline, dry_run: (
            calls.setdefault("run_drift", []).append(dry_run)
            or {"rows": [], "outcome": {"retrain": False, "reason": "no drift", "n_drift": 0},
                "forecast_counts": {}, "live_hours": 0}),
        ledger_forecast=ledger_rows,
        read_ledger_keys=lambda origins: calls.setdefault("read_ledger_keys", []).append(origins) or set(existing),
        write_ledger=record("write_ledger"),
    )
    for name, fn in overrides.items():
        setattr(services, name, fn)
    return services, calls


def nodes(final):
    return [s.split(":")[0] for s in final["steps"]]


def run(services, **kwargs):
    logger = FakeLogger()
    kwargs.setdefault("now", NOW)
    kwargs.setdefault("use_llm", False)
    return g.run_graph(services, logger=logger, **kwargs), logger


# 1. fresh curve with a hazard, manual report, live mode (fake writes): every step runs in order
services, calls = fake_services(curve=make_curve(aqi=250))
final, logger = run(services, dry_run=False, trigger="manual")
assert nodes(final) == ["load_data", "forecast", "record_forecast", "alert", "plan_report", "report", "drift", "finish"], final["steps"]
assert final["errors"] == [] and len(final["alerts"]) == 1 and final["alerts"][0]["rule_id"] == "aqi"
assert len(calls["save_alerts"]) == 1 and len(calls["save_report"]) == 1 and calls["run_drift"] == [False]
assert len(calls["write_ledger"]) == 1 and len(calls["write_ledger"][0][0]) == 8 and final["ledger"]["status"] == "written"
assert final["ledger"]["champion"] == 7 and final["ledger"]["naive_fallback"] == 1 and final["ledger"]["written"] == 8
assert final["report"]["trigger"] == "manual" and final["report"]["alert_count"] == 1
assert len(logger.flushes) == 1 and logger.flushes[0]["upload"] is True          # one flush per run
decisions = logger.flushes[0]["decisions"]
assert decisions[0] == "forecast_curve_ok" and decisions[1] == "ledger_written" and "alerts_written" in decisions and decisions[-1] == "run_finished"
print("[ok] full path: forecast -> alert -> report -> drift -> finish")

# 2. dry run: same path, nothing saved, logs not uploaded, drift told it is a dry run
services, calls = fake_services(curve=make_curve(aqi=250))
final, logger = run(services, dry_run=True, trigger="manual")
assert "save_alerts" not in calls and "save_report" not in calls and calls["run_drift"] == [True]
assert "write_ledger" not in calls and final["ledger"]["status"] == "dry_run" and len(calls["read_ledger_keys"]) == 1
assert logger.flushes[0]["upload"] is False and final["report"] is not None
print("[ok] dry run writes nothing")

# 3. stale data: alert and report are skipped, drift still runs, the skip is logged
OLD = FEATURES.set_axis(FEATURES.index - pd.Timedelta(hours=10))
services, calls = fake_services(curve=make_curve().iloc[0:0], status=make_status(False, "stale_data", 0, age_hours=10),
                                load_features=lambda offline: OLD)
final, logger = run(services, dry_run=False, trigger="manual")
assert nodes(final) == ["load_data", "forecast", "record_forecast", "drift", "finish"] and final["steps"][1] == "forecast:stale_data"
assert "alerts" not in final and "report" not in final
assert "save_alerts" not in calls and "save_report" not in calls and calls["run_drift"] == [False]
assert "skipped_stale_data" in logger.flushes[0]["decisions"]
assert final["ledger"]["status"] == "nothing_valid" and final["ledger"]["rejected"] == {"stale_origin": 8}
assert "write_ledger" not in calls and "read_ledger_keys" not in calls          # stale origin: no read, no write
print("[ok] stale data skips alert and report")

# 4. low coverage: same skip, with its own reason
services, calls = fake_services(curve=make_curve(hours=10), status=make_status(False, "low_coverage", 10))
final, logger = run(services, trigger="manual")
assert nodes(final) == ["load_data", "forecast", "record_forecast", "drift", "finish"] and final["steps"][1] == "forecast:low_coverage"
assert "skipped_low_coverage" in logger.flushes[0]["decisions"]
# ... and without drift the run goes straight to finish
final, _ = run(services, trigger="manual", run_drift=False)
assert nodes(final) == ["load_data", "forecast", "record_forecast", "finish"]
print("[ok] low coverage skips alert and report")

# 5. auto trigger: no hazards before 06:00 Pakistan time -> no report; hazards -> "new_alert" report
early = pd.Timestamp("2026-12-12 00:00", tz="UTC")       # 05:00 Pakistan time
services, calls = fake_services(curve=make_curve(now=early))
final, logger = run(services, now=early, trigger="auto")
assert nodes(final) == ["load_data", "forecast", "record_forecast", "alert", "plan_report", "drift", "finish"]
assert final["steps"][4] == "plan_report:not needed" and final.get("report") is None
assert "no_report_needed" in logger.flushes[0]["decisions"]
services, calls = fake_services(curve=make_curve(now=early, aqi=250))
final, _ = run(services, now=early, trigger="auto")
assert final["report_trigger"] == "new_alert" and final["report"]["trigger"] == "new_alert"
# after 06:00 with no report yet today -> daily report
services, calls = fake_services()
final, _ = run(services, trigger="auto")
assert final["report_trigger"] == "daily"
# live mode reads the last report time: a report already written today -> no report
services, calls = fake_services(read_last_report_time=lambda: NOW - pd.Timedelta(hours=1))
final, _ = run(services, dry_run=False, trigger="auto")
assert final["report_trigger"] == "" and "save_report" not in calls
print("[ok] report triggers")

# 6. a failing alert step: error recorded and logged, no report without its hazards, drift still runs
def broken(*args):
    raise ConnectionError("service unreachable")


services, calls = fake_services(curve=make_curve(aqi=250), read_previous_levels=broken)
final, logger = run(services, dry_run=False, trigger="manual")
assert nodes(final) == ["load_data", "forecast", "record_forecast", "alert", "drift", "finish"] and final["steps"][3] == "alert:failed"
assert final["errors"] == [{"node": "alert", "error": "ConnectionError: service unreachable"}]
assert "save_report" not in calls and "node_failed" in logger.flushes[0]["decisions"]
print("[ok] alert failure is contained")

# 7. a failing load goes straight to finish; a failing drift step still finishes and flushes once
services, calls = fake_services(load_features=broken)
final, logger = run(services)
assert nodes(final) == ["load_data", "finish"] and final["errors"][0]["node"] == "load_data" and len(logger.flushes) == 1
services, calls = fake_services(run_drift=broken)
final, logger = run(services, trigger="manual")
assert nodes(final) == ["load_data", "forecast", "record_forecast", "alert", "plan_report", "report", "drift", "finish"]
assert final["errors"][0]["node"] == "drift" and final["drift"] is None and len(logger.flushes) == 1
# a failing forecast step is treated as "not usable": no alert, no report
services, calls = fake_services(future_curve=broken)
final, _ = run(services, trigger="manual")
assert nodes(final) == ["load_data", "forecast", "record_forecast", "drift", "finish"] and final["curve_status"]["reason"] == "forecast_failed"
print("[ok] load, forecast and drift failures are contained")

# 8. integration with the REAL forecast.future_curve: features 10 h old -> stale -> skipped
from src.forecast.forecast import future_curve

idx = pd.date_range(NOW - pd.Timedelta(hours=60), NOW - pd.Timedelta(hours=10), freq="h", tz="UTC")
stale = pd.DataFrame({m: 1.0 for m in NORMAL}, index=idx)
services, calls = fake_services(load_features=lambda offline: stale,
                                future_curve=lambda f, c, now, run_id: future_curve(f, c, now=now, run_id=run_id))
final, logger = run(services, dry_run=False, trigger="manual")
assert final["curve_status"]["reason"] == "stale_data" and abs(final["curve_status"]["age_hours"] - 10) < 1e-9
assert nodes(final) == ["load_data", "forecast", "record_forecast", "drift", "finish"] and "save_alerts" not in calls
assert final["ledger"]["status"] == "nothing_valid" and "write_ledger" not in calls
print("[ok] real future_curve: stale data is skipped")

# 9. the routing functions on their own
assert g.route_after_forecast({"curve_status": {"ok": True}}) == "alert"
assert g.route_after_forecast({"curve_status": {"ok": False}}) == "drift"
assert g.route_after_forecast({}) == "drift"
assert g.route_after_forecast({"curve_status": {"ok": False}, "run_drift": False}) == "finish"
assert g.route_after_alert({"alerts": []}) == "plan_report" and g.route_after_alert({"alerts": None}) == "drift"
assert g.route_after_plan({"report_trigger": "daily"}) == "report" and g.route_after_plan({"report_trigger": ""}) == "drift"
assert g.route_after_load({"features": None}) == "finish"
print("[ok] routing functions")

# 10. the diagram has every node; the standalone agents are still there
diagram = g.mermaid()
for name in ("load_data", "forecast", "record_forecast", "alert", "plan_report", "report", "drift", "finish"):
    assert name in diagram, name
from src.agents import alert_agent, drift_agent, report_agent

assert callable(alert_agent.main) and callable(report_agent.main) and callable(drift_agent.main)
assert callable(drift_agent.run_drift_checks)
print("[ok] diagram and standalone agents")

# 11. Forecast Ledger node (Day 19): duplicates, failures, offline, invalid rows, disabled
key = lambda metric: (int(NOW.timestamp() // 3600), metric)
# some keys already in the ledger -> only the new ones are written
services, calls = fake_services(existing={key("aqi"), key("temp"), key("precip")})
final, logger = run(services, dry_run=False, trigger="manual")
written = calls["write_ledger"][0][0]
assert sorted(written["metric"]) == sorted(set(METRICS) - {"aqi", "temp", "precip"}) and final["ledger"]["already_in_ledger"] == 3
# every key already there (e.g. run_forecast or an earlier graph run this hour) -> nothing written
services, calls = fake_services(existing={key(m) for m in METRICS})
final, logger = run(services, dry_run=False, trigger="manual")
assert "write_ledger" not in calls and final["ledger"]["status"] == "duplicate" and "ledger_duplicate" in logger.flushes[0]["decisions"]
# the existing keys cannot be read -> nothing written, error recorded, alerts and report still run
services, calls = fake_services(read_ledger_keys=broken)
final, logger = run(services, dry_run=False, trigger="manual")
assert "write_ledger" not in calls and final["ledger"]["status"] == "failed"
assert final["errors"][0]["node"] == "record_forecast" and "save_report" in calls
assert nodes(final) == ["load_data", "forecast", "record_forecast", "alert", "plan_report", "report", "drift", "finish"]
# the insert itself fails -> error recorded, the run continues
services, calls = fake_services(write_ledger=broken)
final, logger = run(services, dry_run=False, trigger="manual")
assert final["errors"][0]["node"] == "record_forecast" and final["ledger"]["status"] == "failed" and "save_report" in calls
# offline: the ledger cannot be checked -> never written; a dry run still reports what it would do
services, calls = fake_services()
final, _ = run(services, dry_run=False, offline=True, trigger="manual")
assert final["ledger"]["status"] == "not_checked" and "write_ledger" not in calls and "read_ledger_keys" not in calls
final, _ = run(services, dry_run=True, offline=True, trigger="manual")
assert final["ledger"]["status"] == "dry_run" and final["ledger"]["duplicates_checked"] is False
# an invalid value is rejected; the other 7 rows are written
services, calls = fake_services(ledger_forecast=lambda f, c, r: ledger_rows(f, c, r, values={"humidity": float("nan")}))
final, _ = run(services, dry_run=False, trigger="manual")
assert final["ledger"]["rejected"] == {"invalid_value": 1} and final["ledger"]["missing_metrics"] == ["humidity"]
assert len(calls["write_ledger"][0][0]) == 7
# disabled
services, calls = fake_services()
final, _ = run(services, dry_run=False, trigger="manual", record_ledger=False)
assert final["ledger"]["status"] == "disabled" and "write_ledger" not in calls and "read_ledger_keys" not in calls
print("[ok] forecast ledger node")

# 12. the command line (Day 23): a failed node gives exit code 1, and --dry-run reaches the graph
real_run_graph, seen = g.run_graph, []


def fake_run_graph(services, **kwargs):
    seen.append(kwargs)
    return {"steps": ["load_data:ok"], "errors": errors}


g.run_graph, g.Services.default = fake_run_graph, classmethod(lambda cls, local=False, incremental=False: None)
errors = []
assert g.main(dry_run=True, no_llm=True) == 0 and seen[-1]["dry_run"] is True and seen[-1]["use_llm"] is False
errors = [{"node": "drift", "error": "ConnectionError: down"}]
assert g.main(dry_run=True) == 1
g.run_graph = real_run_graph
print("[ok] command line exit codes")

print("All graph checks passed.")

