"""LangGraph orchestration of the AgentWeather agents (Day 18).

One hourly run of the graph:

    START -> load_data -> forecast -> record_forecast --(curve usable)--> alert -> plan_report --(report needed)--> report -> drift -> finish -> END
                 |                            |                                         |                                    ^
                 |                            +--(stale data / low coverage)------------+------------(no report)-------------+
                 +--(no data)------------------------------------------------------------------------------------------> finish

* record_forecast (Day 19) writes the newest origin's 24 h forecast to the Forecast Ledger, the same
  rows run_forecast writes (forecast.make_forecast, n_origins=1), but only after
  ledger.plan_ledger_write has validated them and removed every (origin, metric) key that is already
  in the ledger. If the existing keys cannot be read, nothing is written.

* The nodes WRAP the existing agent functions; they do not reimplement them:
  forecast.future_curve, alert_agent.curve_usable / run_alert_agent, report_agent.report_needed /
  run_report_agent, drift_agent.run_drift_checks.
* Routing: when the forecast curve is stale (newest data > 3 h old) or covers fewer than 18 future
  hours, the Alert and Report steps are SKIPPED and nothing is published. The Drift step still
  runs, because monitoring does not depend on a usable forecast.
* Failures: a node that raises does not stop the run. The error is added to state["errors"], logged
  as a "node_failed" decision, and the graph continues on a safe path (a failed alert step skips
  the report; a failed load goes straight to finish).
* One AgentLogger per run, flushed once in `finish` (one Hopsworks insert per log table).
* All I/O goes through a `Services` object, so tests can run the whole graph offline with fakes.

The standalone agents (python -m src.agents.alert_agent / report_agent / drift_agent) still work.

Run:  python -m src.agents.graph --dry-run --no-llm          (reads Hopsworks, writes nothing)
      python -m src.agents.graph --offline --dry-run --no-llm (local cache only)
      python -m src.agents.graph                             (publishes alerts, report, drift log: needs approval)
"""
import argparse
from dataclasses import dataclass
from typing import Callable

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.agents.alert_agent import curve_usable, run_alert_agent
from src.agents.logs import AgentLogger
from src.agents.report_agent import report_needed, run_report_agent
from src.agents.state import AgentState

AGENT = "graph"


# ---------- I/O dependencies (replaced by fakes in graph_test) ----------
@dataclass
class Services:
    load_features: Callable          # (offline) -> prepared features frame
    load_champions: Callable         # () -> {metric: champion}
    future_curve: Callable           # (features, champions, now, run_id) -> (curve, status)
    current_conditions: Callable     # (features, now) -> dict or None
    read_previous_levels: Callable   # (newest_time) -> {rule_id: level} or None
    save_alerts: Callable            # (alerts) -> None
    read_last_report_time: Callable  # () -> timestamp or None
    save_report: Callable            # (report) -> None
    run_drift: Callable              # (features, champions, now, logger, offline, dry_run) -> dict
    ledger_forecast: Callable = None  # (features, champions, run_id) -> forecast rows of the newest origin
    read_ledger_keys: Callable = None  # (origin_times) -> {(origin_key, metric)} already in the ledger
    write_ledger: Callable = None      # (rows) -> None, waits for the Hopsworks insert job

    @classmethod
    def default(cls, local=False, incremental=False):
        from src.agents import alert_agent, drift_agent, report_agent
        from src.forecast import forecast, ledger
        from src.training.data import load_features_any, prepare_features
        from src.training.registry import get_registry

        return cls(
            load_features=lambda offline: prepare_features(load_features_any(offline, incremental=incremental)),
            load_champions=lambda: forecast.load_champions(get_registry(local)),
            future_curve=lambda features, champions, now, run_id: forecast.future_curve(
                features, champions, now=now, run_id=run_id),
            current_conditions=forecast.current_conditions,
            read_previous_levels=alert_agent.read_previous_levels,
            save_alerts=alert_agent.save_alerts,
            read_last_report_time=report_agent.read_last_report_time,
            save_report=report_agent.save_report,
            run_drift=lambda features, champions, now, logger, offline, dry_run: drift_agent.run_drift_checks(
                features, champions, now, logger, offline=offline, dry_run=dry_run),
            ledger_forecast=lambda features, champions, run_id: forecast.make_forecast(
                features, champions, n_origins=1, run_id=run_id),
            read_ledger_keys=ledger.existing_ledger_keys,
            write_ledger=lambda rows: ledger.write_ledger(rows, wait=True),
        )


# ---------- failure handling ----------
def guarded(name, on_error=None):
    """Wraps a node: an exception becomes an entry in state['errors'] plus a logged decision,
    and the node returns `on_error` (safe default values) so routing can continue."""
    def wrap(node):
        def run(state):
            try:
                return node(state)
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                print(f"[ERROR] Graph node '{name}' failed: {message}")
                state["logger"].log_decision(AGENT, "node_failed", {"node": name, "error": message[:2000]})
                return {**(on_error or {}), "errors": [{"node": name, "error": message}], "steps": [f"{name}:failed"]}
        run.__name__ = name
        return run
    return wrap


# ---------- routing (pure functions of the state) ----------
def route_after_load(state):
    return "forecast" if state.get("features") is not None else "finish"


def _monitoring_or_finish(state):
    return "drift" if state.get("run_drift", True) else "finish"


def route_after_forecast(state):
    """Alert and Report run only on a usable curve (fresh data, enough future hours)."""
    status = state.get("curve_status") or {}
    return "alert" if status.get("ok") else _monitoring_or_finish(state)


def route_after_alert(state):
    """A failed alert step (alerts is None) must not produce a report without its hazards."""
    return "plan_report" if state.get("alerts") is not None else _monitoring_or_finish(state)


def route_after_plan(state):
    return "report" if state.get("report_trigger") else _monitoring_or_finish(state)


# ---------- graph ----------
def build_graph(services):
    """Compiles the StateGraph. `services` supplies every read and write."""

    @guarded("load_data", on_error={"features": None})
    def load_data(state):
        features = services.load_features(state.get("offline", False))
        if features is None or len(features) == 0:
            raise ValueError("no feature rows loaded")
        return {"features": features, "champions": services.load_champions(),
                "steps": [f"load_data:{len(features)} rows"]}

    @guarded("forecast", on_error={"curve": None, "curve_status": {"ok": False, "reason": "forecast_failed"}})
    def forecast(state):
        curve, status = services.future_curve(state["features"], state["champions"], state["now"], state["run_id"])
        usable = curve_usable(status, state["logger"], AGENT)  # logs forecast_curve_ok / skipped_<reason>
        return {"curve": curve, "curve_status": status,
                "steps": [f"forecast:{'ok' if usable else status.get('reason')}"]}

    @guarded("record_forecast", on_error={"ledger": {"status": "failed", "to_write": 0}})
    def record_forecast(state):
        from src.forecast.ledger import plan_ledger_write, validate_ledger_rows

        if not state.get("record_ledger", True):
            return {"ledger": {"status": "disabled"}, "steps": ["record_forecast:disabled"]}
        logger, dry_run = state["logger"], state.get("dry_run", True)
        rows = services.ledger_forecast(state["features"], state["champions"], state["run_id"])
        valid, _ = validate_ledger_rows(rows, state["now"])
        checked = True
        if valid.empty:
            existing = set()                         # nothing could be written anyway: no read needed
        elif state.get("offline", False):
            existing, checked = (set() if dry_run else None), False   # offline cannot check: never write
        else:
            existing = services.read_ledger_keys(sorted(set(valid["origin_time"])))
        to_write, report = plan_ledger_write(rows, state["now"], existing)
        report["duplicates_checked"] = checked
        if dry_run and report["status"] == "ok":
            report["status"] = "dry_run"
        elif report["status"] == "ok":
            services.write_ledger(to_write)
            report["status"] = "written"
        report["written"] = len(to_write) if report["status"] == "written" else 0
        logger.log_decision("forecast_ledger", f"ledger_{report['status']}", report)
        return {"ledger": report, "steps": [f"record_forecast:{report['status']} "
                                            f"({report['written']} written, {report['to_write']} new)"]}

    @guarded("alert", on_error={"alerts": None, "new_alerts": []})
    def alert(state):
        dry_run = state.get("dry_run", True)
        previous = None if dry_run else services.read_previous_levels(state["features"].index.max())
        outcome = run_alert_agent(state["curve"], state["logger"], use_llm=state.get("use_llm", True),
                                  previous_levels=previous)
        if not dry_run and outcome["alerts"]:
            services.save_alerts(outcome["alerts"])
        return {"alerts": outcome["alerts"], "new_alerts": outcome["new_alerts"],
                "steps": [f"alert:{len(outcome['alerts'])} alerts, {len(outcome['new_alerts'])} new"]}

    @guarded("plan_report", on_error={"report_trigger": ""})
    def plan_report(state):
        trigger = state.get("trigger", "auto")
        if trigger == "auto":
            last = None if state.get("dry_run", True) else services.read_last_report_time()
            needed, trigger = report_needed(state["now"], last, state.get("new_alerts") or [])
            if not needed:
                state["logger"].log_decision("report_agent", "no_report_needed", {})
                return {"report_trigger": "", "steps": ["plan_report:not needed"]}
        return {"report_trigger": trigger, "steps": [f"plan_report:{trigger}"]}

    @guarded("report", on_error={"report": None})
    def report(state):
        current = services.current_conditions(state["features"], state["now"])
        result = run_report_agent(state["curve"], state.get("alerts") or [], current, state["logger"],
                                  use_llm=state.get("use_llm", True), trigger=state["report_trigger"],
                                  coverage=state["curve_status"].get("future_hours"))
        if not state.get("dry_run", True):
            services.save_report(result)
        return {"report": result, "steps": [f"report:{result['text_source']}"]}

    @guarded("drift", on_error={"drift": None})
    def drift(state):
        result = services.run_drift(state["features"], state["champions"], state["now"], state["logger"],
                                    state.get("offline", False), state.get("dry_run", True))
        outcome = result["outcome"]
        return {"drift": {k: v for k, v in result.items() if k != "rows"},
                "steps": [f"drift:{'retrain requested' if outcome['retrain'] else outcome['reason']}"]}

    def finish(state):
        logger = state["logger"]
        logger.log_decision(AGENT, "run_finished", {
            "steps": state.get("steps", []), "errors": state.get("errors", []),
            "alerts": len(state.get("alerts") or []), "report": bool(state.get("report")),
            "curve": (state.get("curve_status") or {}).get("reason", "not built"),
            "dry_run": state.get("dry_run", True),   # Day 27: lets the dashboard tell a test run from a real one
        })
        counts = logger.flush(upload=not state.get("dry_run", True))
        return {"steps": [f"finish:logged {counts}"]}

    graph = StateGraph(AgentState)
    for name, node in [("load_data", load_data), ("forecast", forecast), ("record_forecast", record_forecast), ("alert", alert),
                       ("plan_report", plan_report), ("report", report), ("drift", drift), ("finish", finish)]:
        graph.add_node(name, node)
    graph.add_edge(START, "load_data")
    graph.add_conditional_edges("load_data", route_after_load, {"forecast": "forecast", "finish": "finish"})
    graph.add_edge("forecast", "record_forecast")
    graph.add_conditional_edges("record_forecast", route_after_forecast, {"alert": "alert", "drift": "drift", "finish": "finish"})
    graph.add_conditional_edges("alert", route_after_alert, {"plan_report": "plan_report", "drift": "drift", "finish": "finish"})
    graph.add_conditional_edges("plan_report", route_after_plan, {"report": "report", "drift": "drift", "finish": "finish"})
    graph.add_conditional_edges("report", _monitoring_or_finish, {"drift": "drift", "finish": "finish"})
    graph.add_edge("drift", "finish")
    graph.add_edge("finish", END)
    return graph.compile()


def run_graph(services=None, now=None, dry_run=True, use_llm=True, offline=False, trigger="auto",
              run_drift=True, logger=None, record_ledger=True):
    """Runs the graph once and returns the final state. dry_run defaults to True on purpose."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    run_id = now.strftime("%Y%m%d%H%M")
    state = {"run_id": run_id, "now": now, "dry_run": dry_run, "use_llm": use_llm, "offline": offline,
             "trigger": trigger, "run_drift": run_drift, "record_ledger": record_ledger,
             "logger": logger or AgentLogger(run_id),
             "steps": [], "errors": []}
    return build_graph(services or Services.default()).invoke(state)


def mermaid():
    """The graph diagram as Mermaid text (for the docs). Needs no data or credentials."""
    return build_graph(Services(*([None] * 9))).get_graph().draw_mermaid()


def main(local=False, offline=False, dry_run=False, no_llm=False, trigger="auto", no_drift=False, no_ledger=False,
         incremental=False):
    """Returns the exit code: 1 when any node failed (Day 22: the hourly workflow must see failures)."""
    final = run_graph(Services.default(local, incremental), dry_run=dry_run, use_llm=not no_llm, offline=offline,
                      trigger=trigger, run_drift=not no_drift, record_ledger=not no_ledger)
    print("\nGraph run:", " -> ".join(final.get("steps", [])))
    for error in final.get("errors", []):
        print(f"[ERROR] {error['node']}: {error['error']}")
    if final.get("report"):
        r = final["report"]
        print(f"\n[{r['text_source'].upper()} | trigger: {r['trigger']}]\n\n{r['headline']}\n\n{r['body']}\n")
    if dry_run:
        print("(dry run: nothing was written to Hopsworks)")
    return 1 if final.get("errors") else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--no-drift", action="store_true")
    parser.add_argument("--no-ledger", action="store_true", help="do not write the Forecast Ledger")
    parser.add_argument("--trigger", default="auto", choices=["manual", "daily", "new_alert", "auto"])
    parser.add_argument("--mermaid", action="store_true", help="print the graph diagram and exit")
    parser.add_argument("--incremental", action="store_true",
                        help="read only recent feature rows and merge them into data/features_cache.csv (Day 22)")
    args = parser.parse_args()
    if args.mermaid:
        print(mermaid())
    else:
        raise SystemExit(main(args.local, args.offline, args.dry_run, args.no_llm, args.trigger, args.no_drift,
                              args.no_ledger, args.incremental))
